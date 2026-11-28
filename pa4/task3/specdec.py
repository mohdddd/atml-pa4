"""Exact speculative sampling (Leviathan et al., 2023), the target-only reference sampler, a batched sampler for
banks / rollout pools / standalone accuracy, and a toy Markov language model used for the exact chi-square check.

Every sampler goes through the same `Runner` interface, so the toy model and the real Hugging Face models share the
code path that is validated:

    runner.feed(tokens, keep)  ->  probabilities (float32, [keep, V]) after each of the last `keep` fed tokens
    runner.crop(n)             ->  keep the cache for the first n committed tokens only
    runner.length              ->  number of tokens whose KV is in the cache
    runner.n_forward           ->  forward passes so far

Randomness. All uniforms come from a host-side numpy PCG64 generator per sequence (seeded), and categorical samples
are drawn by inverse CDF on the device (float64 cumulative sum, u scaled by the total mass). The output therefore
depends only on the seed and the model probabilities, not on CUDA RNG state or on how many kernels ran.

Cache invariant (both models). At the start of every round the committed sequence is prompt + emitted tokens, and a
runner holds KV for a prefix committed[:L] with L <= len(committed) - 1. A round with proposal length g:
  draft : feed committed[Ld:] -> q_1, sample d_1; feed d_1 -> q_2, ...; d_g is sampled but not fed  (g passes)
  target: feed committed[Lt:] + [d_1..d_g] in ONE pass, keep the last g + 1 rows -> p_1 .. p_{g+1}
  accept: d_i accepted iff u_i < p_i(d_i) / q_i(d_i) (probability min(1, p/q)), sequentially up to the first
          rejection k; on rejection y ~ normalise([p_k - q_k]_+); if all g accepted, bonus y ~ p_{g+1}
  emit  : d_1..d_k, y (truncated after the first EOS)
  crop  : target -> len(old) + k ; draft -> len(old) + min(k, g - 1)   (KV of rejected / unfed tokens dropped)
Proposal length g = min(gamma, remaining_budget - 1), so a round never emits more tokens than the budget; a round with
g = 0 is a plain target step ("one-token round"). Proposals after a draft EOS are computed but never emitted (the
draft loop does not synchronise with the host); an accepted EOS ends generation.
The deliberately wrong variant (residual="target") replaces the positive residual with p (negative control).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch


# ============================================================================= sampling primitives
def inv_cdf_sample(probs: torch.Tensor, u: float) -> int:
    """Sample index from an (unnormalised, non-negative) 1-D weight vector with uniform u in [0, 1)."""
    c = torch.cumsum(probs.to(torch.float64), 0)
    tot = c[-1]
    idx = torch.searchsorted(c, (u * tot).reshape(1), right=True)
    return int(min(idx.item(), probs.numel() - 1))


def inv_cdf_sample_batch(probs: torch.Tensor, u: np.ndarray) -> list[int]:
    """Row-wise inverse-CDF sampling for a [B, V] weight matrix with one uniform per row."""
    c = torch.cumsum(probs.to(torch.float64), 1)
    tot = c[:, -1:]
    uu = torch.as_tensor(u, dtype=torch.float64, device=probs.device).reshape(-1, 1) * tot
    idx = torch.searchsorted(c, uu, right=True).clamp_(max=probs.shape[1] - 1)
    return idx.reshape(-1).tolist()


def probs_from_logits(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Temperature-adjusted softmax in float32 (top-p = 1, top-k off, no repetition penalty)."""
    return torch.softmax(logits.float() / temperature, dim=-1)


# ============================================================================= runners
class Timers:
    """Synchronised wall-clock accumulators (seconds)."""

    def __init__(self, device: torch.device | None = None, enabled: bool = True):
        self.dev = device
        self.enabled = enabled
        self.t: dict[str, float] = {}

    def sync(self):
        if self.dev is not None and self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)

    def now(self) -> float:
        if self.enabled:
            self.sync()
        return time.perf_counter()

    def add(self, k: str, v: float):
        self.t[k] = self.t.get(k, 0.0) + v


class HFRunner:
    """KV-cached wrapper around a Hugging Face causal LM (batch 1). Positions are absolute: cache_position =
    position_ids = arange(L, L + k) for k fed tokens, so cropping and re-feeding reproduces a fresh forward."""

    def __init__(self, model, device: torch.device, temperature: float = 1.0):
        from transformers.cache_utils import DynamicCache

        self._Cache = DynamicCache
        self.model = model
        self.dev = device
        self.T = temperature
        self.reset()

    def reset(self):
        self.cache = self._Cache()
        self.length = 0
        self.n_forward = 0
        self.n_tokens_fed = 0

    @torch.inference_mode()
    def feed(self, tokens, keep: int = 1) -> torch.Tensor:
        if isinstance(tokens, torch.Tensor):
            ids = tokens.reshape(1, -1).to(self.dev)
        else:
            ids = torch.tensor([list(tokens)], device=self.dev)
        k = ids.shape[1]
        pos = torch.arange(self.length, self.length + k, device=self.dev)
        out = self.model(input_ids=ids, past_key_values=self.cache, use_cache=True, cache_position=pos,
                         position_ids=pos.unsqueeze(0), logits_to_keep=max(keep, 1))
        self.cache = out.past_key_values
        self.length += k
        self.n_forward += 1
        self.n_tokens_fed += k
        return probs_from_logits(out.logits[0, -keep:], self.T) if keep > 0 else None

    def crop(self, n: int):
        if n < self.length:
            self.cache.crop(n)
            self.length = n
        assert self.cache.get_seq_length() == self.length, (self.cache.get_seq_length(), self.length)


class MarkovLM:
    """Toy multi-step Markov LM: token 0..S-1 symbols, token S = BOS (never emitted).
    probs after the t-th fed token (t = 0 is BOS) = trans[t][x_t] (position-dependent transition matrices), so the
    joint law of x_1..x_n is init * trans[1][x_1, x_2] * ... ; trans[0][BOS] = init."""

    def __init__(self, init, trans, device="cpu"):
        S = len(init)
        self.S = S
        self.V = S + 1
        tabs = []
        t0 = np.zeros((self.V, self.V))
        t0[S, :S] = init
        tabs.append(t0)
        for m in trans:
            t = np.zeros((self.V, self.V))
            t[:S, :S] = m
            tabs.append(t)
        self.tabs = torch.tensor(np.stack(tabs), dtype=torch.float64, device=device)  # exact toy probabilities
        self.dev = torch.device(device)

    def joint(self, n: int) -> dict:
        """Exact probability of every length-n sequence (dict tuple -> prob)."""
        import itertools

        out = {}
        tabs = self.tabs.double().cpu().numpy()
        for seq in itertools.product(range(self.S), repeat=n):
            p, prev = 1.0, self.S
            for t, x in enumerate(seq):
                p *= tabs[t][prev, x]
                prev = x
            out[seq] = p
        return out


class ToyRunner:
    """Runner over a MarkovLM (the 'cache' is the list of fed tokens)."""

    def __init__(self, lm: MarkovLM):
        self.lm = lm
        self.dev = lm.dev
        self.reset()

    def reset(self):
        self.toks: list[int] = []
        self.length = 0
        self.n_forward = 0
        self.n_tokens_fed = 0

    def feed(self, tokens, keep: int = 1):
        tokens = [int(t) for t in (tokens.tolist() if isinstance(tokens, torch.Tensor) else tokens)]
        start = self.length
        self.toks += tokens
        self.length += len(tokens)
        self.n_forward += 1
        self.n_tokens_fed += len(tokens)
        if keep <= 0:
            return None
        rows = []
        T = self.lm.tabs.shape[0]
        for j in range(len(tokens) - keep, len(tokens)):
            t = start + j  # absolute position of the fed token (BOS = 0)
            rows.append(self.lm.tabs[min(t, T - 1), tokens[j]])
        return torch.stack(rows)

    def crop(self, n: int):
        if n < self.length:
            self.toks = self.toks[:n]
            self.length = n


# ============================================================================= results
@dataclass
class GenResult:
    tokens: list = field(default_factory=list)       # emitted tokens (EOS included if emitted)
    finish: str = ""                                  # "eos" | "length"
    rounds: list = field(default_factory=list)        # per round: dict(g, examined, accepted, emitted, kind)
    timings: dict = field(default_factory=dict)       # seconds per part (+ prefill, total)
    draft_forward: int = 0
    target_forward: int = 0
    residual_fallback: int = 0                        # positive residual had zero mass (fell back to p)

    def summary(self) -> dict:
        prop = sum(r["g"] for r in self.rounds)
        exa = sum(r["examined"] for r in self.rounds)
        acc = sum(r["accepted"] for r in self.rounds)
        ver = sum(1 for r in self.rounds if r["g"] > 0)
        n = len(self.tokens)
        return {"n_tokens": n, "finish": self.finish, "rounds": len(self.rounds), "proposed": prop, "examined": exa,
                "accepted": acc, "acc_per_examined": acc / exa if exa else None,
                "acc_per_proposed": acc / prop if prop else None,
                "mean_accepted_per_verification": (sum(r["accepted"] for r in self.rounds if r["g"] > 0) / ver) if ver else None,
                "target_forward": self.target_forward, "target_passes_per_token": self.target_forward / n if n else None,
                "draft_forward": self.draft_forward, "bonus_rounds": sum(1 for r in self.rounds if r["kind"] == "bonus"),
                "residual_rounds": sum(1 for r in self.rounds if r["kind"] == "residual"),
                "residual_fallback": self.residual_fallback}


# ============================================================================= samplers
def target_only(target, prompt: list[int], max_new: int, rng: np.random.Generator, eos: set | frozenset = frozenset(),
                timers: Timers | None = None, ignore_eos: bool = False) -> GenResult:
    """Ordinary autoregressive sampling from the target (the reference for every speculative condition).
    Prefill = prompt[:-1]; every decode step feeds the last committed token (same structure as a speculative round)."""
    tm = timers or Timers(None, enabled=False)
    res = GenResult()
    target.reset()
    t0 = tm.now()
    if len(prompt) > 1:
        target.feed(prompt[:-1], keep=0)
    t1 = tm.now()
    res.timings["prefill"] = t1 - t0
    last = prompt[-1]
    res.finish = "length"
    while len(res.tokens) < max_new:
        a = tm.now()
        p = target.feed([last], keep=1)[0]
        b = tm.now()
        y = inv_cdf_sample(p, rng.random())
        c = tm.now()
        tm.add("target_step", b - a)
        tm.add("sampling", c - b)
        res.tokens.append(y)
        res.rounds.append({"g": 0, "examined": 0, "accepted": 0, "emitted": 1, "kind": "target"})
        last = y
        if y in eos and not ignore_eos:
            res.finish = "eos"
            break
    res.timings.update(tm.t)
    res.timings["total"] = tm.now() - t0
    res.target_forward = target.n_forward - (1 if len(prompt) > 1 else 0)
    return res


def speculative(target, draft, prompt: list[int], max_new: int, gamma: int, rng: np.random.Generator,
                eos: set | frozenset = frozenset(), timers: Timers | None = None, residual: str = "positive",
                ignore_eos: bool = False, check_invariants: bool = False) -> GenResult:
    """Exact speculative sampling (see module docstring). target / draft: Runner objects sharing a vocabulary."""
    tm = timers or Timers(None, enabled=False)
    res = GenResult()
    target.reset()
    draft.reset()
    t0 = tm.now()
    if len(prompt) > 1:
        target.feed(prompt[:-1], keep=0)
        draft.feed(prompt[:-1], keep=0)
    t1 = tm.now()
    res.timings["prefill"] = t1 - t0
    tf0, df0 = target.n_forward, draft.n_forward
    committed = list(prompt)
    out: list[int] = []
    res.finish = "length"
    done = False
    while not done and len(out) < max_new:
        R = max_new - len(out)
        g = min(gamma, R - 1)
        a = tm.now()
        # ---- draft proposal: g passes, tokens stay on the device until the acceptance step
        qs, ds = [], []
        if g > 0:
            nxt = committed[draft.length:]
            for i in range(g):
                q = draft.feed(nxt, keep=1)[0]
                d = torch.searchsorted(torch.cumsum(q.double(), 0), torch.tensor([rng.random()], dtype=torch.float64, device=q.device) * q.double().sum(), right=True).clamp_(max=q.numel() - 1)
                qs.append(q)
                ds.append(d)
                nxt = d
        b = tm.now()
        # ---- target verification: one pass over the uncommitted suffix + all proposals
        feed = committed[target.length:]
        if g > 0:
            feed_t = torch.cat([torch.tensor(feed, device=ds[0].device), torch.cat(ds)])
            P = target.feed(feed_t, keep=g + 1)
        else:
            P = target.feed(feed, keep=1)
        c = tm.now()
        # ---- acceptance / residual / bonus sampling
        if g > 0:
            dvec = torch.cat(ds)
            Q = torch.stack(qs)
            pd = P[:g].gather(1, dvec[:, None])[:, 0].double()
            qd = Q.gather(1, dvec[:, None])[:, 0].double()
            u = torch.as_tensor(rng.random(g), dtype=torch.float64, device=pd.device)
            acc = (u * qd < pd)                                    # u < p/q  <=>  accept with prob min(1, p/q)
            info = torch.cat([acc.to(torch.int64), dvec]).tolist()  # one host sync per round
            accm, dl = info[:g], info[g:]
            k = g
            for i in range(g):
                if not accm[i]:
                    k = i
                    break
            e = next((i for i in range(k) if dl[i] in eos), None) if not ignore_eos else None
            if e is not None:                                       # an accepted EOS ends generation
                new = dl[:e + 1]
                rd = {"g": g, "examined": e + 1, "accepted": e + 1, "emitted": e + 1, "kind": "eos_accepted"}
                k_used = e          # EOS is the last committed token; its KV is not needed
                done = True
                res.finish = "eos"
            else:
                if k < g:
                    w = (P[k] - Q[k]).clamp_(min=0) if residual == "positive" else P[k]
                    if float(w.sum()) <= 0:                         # p == q numerically: residual undefined
                        w = P[k]
                        res.residual_fallback += 1
                    y = inv_cdf_sample(w, rng.random())
                    kind, exa = "residual", k + 1
                else:
                    y = inv_cdf_sample(P[g], rng.random())
                    kind, exa = "bonus", g
                new = dl[:k] + [y]
                k_used = k
                rd = {"g": g, "examined": exa, "accepted": k, "emitted": len(new), "kind": kind}
                if y in eos and not ignore_eos:
                    done = True
                    res.finish = "eos"
        else:
            y = inv_cdf_sample(P[0], rng.random())
            new = [y]
            k_used = 0
            rd = {"g": 0, "examined": 0, "accepted": 0, "emitted": 1, "kind": "target"}
            if y in eos and not ignore_eos:
                done = True
                res.finish = "eos"
        d_ = tm.now()
        # ---- cache rollback / advance
        n_old = len(committed)
        target.crop(n_old + k_used)
        if g > 0:
            draft.crop(n_old + min(k_used, g - 1))
        committed += new
        out += new
        e_ = tm.now()
        tm.add("draft_proposal", b - a)
        tm.add("target_verification", c - b)
        tm.add("acceptance_sampling", d_ - c)
        tm.add("cache_rollback", e_ - d_)
        res.rounds.append(rd)
        if check_invariants:
            assert target.length <= len(committed) - 1 and draft.length <= len(committed) - 1
            assert target.length == n_old + k_used
    res.tokens = out[:max_new]
    res.timings.update(tm.t)
    res.timings["total"] = tm.now() - t0
    res.target_forward = target.n_forward - tf0
    res.draft_forward = draft.n_forward - df0
    return res


# ============================================================================= batched sampler (no speculation)
@torch.inference_mode()
def batch_sample(model, prompts: list[list[int]], seeds: list[int], max_new: int | list[int], eos: set, pad_id: int,
                 device: torch.device, temperature: float = 1.0) -> list[dict]:
    """Ancestral sampling for a batch of prompts (left padding, explicit attention mask and position ids).
    Row i uses numpy PCG64(seeds[i]) uniforms and inverse-CDF sampling, so a row's draws do not depend on the other
    rows' random numbers (its probabilities can still differ in the last FP16 bits with batch composition).
    Returns per row: tokens (EOS included if emitted), finish 'eos' | 'length'."""
    from transformers.cache_utils import DynamicCache

    B = len(prompts)
    caps = [max_new] * B if isinstance(max_new, int) else list(max_new)
    L = max(len(p) for p in prompts)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    mask = torch.zeros((B, L), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, L - len(p):] = torch.tensor(p)
        mask[i, L - len(p):] = 1
    ids, mask = ids.to(device), mask.to(device)
    pos = (mask.cumsum(1) - 1).clamp_(min=0)
    rngs = [np.random.Generator(np.random.PCG64(s)) for s in seeds]
    cache = DynamicCache()
    out = model(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True,
                logits_to_keep=1)
    cache = out.past_key_values
    probs = probs_from_logits(out.logits[:, -1], temperature)
    toks = [[] for _ in range(B)]
    finish = ["length"] * B
    active = [caps[i] > 0 for i in range(B)]
    nextpos = pos[:, -1] + 1
    for step in range(max(caps)):
        u = np.array([rngs[i].random() if active[i] else 0.0 for i in range(B)])
        y = inv_cdf_sample_batch(probs, u)
        for i in range(B):
            if active[i]:
                toks[i].append(y[i])
                if y[i] in eos:
                    active[i], finish[i] = False, "eos"
                elif len(toks[i]) >= caps[i]:
                    active[i] = False
        if not any(active):
            break
        feed = torch.tensor([[y[i] if active[i] else pad_id] for i in range(B)], device=device)
        mask = torch.cat([mask, torch.ones((B, 1), dtype=mask.dtype, device=device)], 1)
        out = model(input_ids=feed, attention_mask=mask, position_ids=nextpos[:, None], past_key_values=cache,
                    use_cache=True)
        cache = out.past_key_values
        nextpos = nextpos + 1
        probs = probs_from_logits(out.logits[:, -1], temperature)
    return [{"tokens": toks[i], "finish": finish[i]} for i in range(B)]
