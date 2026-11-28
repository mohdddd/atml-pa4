"""Step 1 validation of the exact speculative sampler.

(1) Toy check (CPU, exact): a 3-symbol, position-dependent (multi-step) Markov target and a different draft. The exact
    joint law of length-3 sequences (27 cells) is computed by enumeration; 100,000 fixed-seed sequences are sampled with
    the same `specdec.speculative` code used for the real models (gamma 1, 2, 4), with the target-only sampler, and with
    the deliberately wrong sampler (positive residual replaced by p, gamma 1 and 2). Pearson chi-square goodness of fit
    (df = 26, all expected counts >= 10). Pass: correct samplers not rejected at p < 0.01, wrong sampler rejected.
(2) Mechanics on the toy (cheap, deterministic): one-token rounds, fully accepted rounds with bonus tokens (draft ==
    target), EOS through acceptance / residual / bonus, budget truncation.
(3) Real-model checks (run by the pipeline on the GPU before any timing): split-prefill equivalence and cache
    rollback / position consistency for target and draft.

    python -m pa4.task3.sampler_tests toy [--n 100000] [--out results/task3/sampler]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from pa4.common.runlog import write_json
from pa4.task3 import specdec as sd

# position-dependent transition matrices: step 1 (BOS -> x1), step 2 (x1 -> x2), step 3 (x2 -> x3)
TARGET = dict(init=[0.5, 0.3, 0.2],
              trans=[[[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.3, 0.3, 0.4]],
                     [[0.2, 0.2, 0.6], [0.5, 0.25, 0.25], [0.1, 0.6, 0.3]]])
DRAFT = dict(init=[0.2, 0.3, 0.5],
             trans=[[[0.3, 0.3, 0.4], [0.5, 0.2, 0.3], [0.3, 0.5, 0.2]],
                    [[0.45, 0.35, 0.2], [0.2, 0.2, 0.6], [0.3, 0.3, 0.4]]])
BOS = 3


def toy_models():
    return sd.MarkovLM(**TARGET), sd.MarkovLM(**DRAFT)


def sample_counts(kind: str, n: int, seed: int, gamma: int = 2) -> tuple[np.ndarray, dict]:
    """kind: 'target_only' | 'spec' | 'wrong'. Returns counts over the 27 sequences (index = 9 x1 + 3 x2 + x3)."""
    tl, dl = toy_models()
    T, D = sd.ToyRunner(tl), sd.ToyRunner(dl)
    rng = np.random.Generator(np.random.PCG64(seed))
    counts = np.zeros(27, dtype=np.int64)
    stats = {"rounds": 0, "proposed": 0, "examined": 0, "accepted": 0, "bonus": 0, "residual": 0, "one_token": 0}
    for _ in range(n):
        if kind == "target_only":
            r = sd.target_only(T, [BOS], 3, rng)
        else:
            r = sd.speculative(T, D, [BOS], 3, gamma, rng, residual="positive" if kind == "spec" else "target")
            s = r.summary()
            stats["rounds"] += s["rounds"]
            stats["proposed"] += s["proposed"]
            stats["examined"] += s["examined"]
            stats["accepted"] += s["accepted"]
            stats["bonus"] += s["bonus_rounds"]
            stats["residual"] += s["residual_rounds"]
            stats["one_token"] += sum(1 for x in r.rounds if x["g"] == 0)
        x = r.tokens
        assert len(x) == 3 and all(0 <= t < 3 for t in x), x
        counts[9 * x[0] + 3 * x[1] + x[2]] += 1
    return counts, stats


def chi2(counts: np.ndarray, probs: np.ndarray) -> dict:
    from scipy import stats

    n = counts.sum()
    exp = probs * n
    chi = float(((counts - exp) ** 2 / exp).sum())
    df = len(probs) - 1
    return {"chi2": chi, "df": df, "p_value": float(stats.chi2.sf(chi, df)), "min_expected": float(exp.min()), "n": int(n)}


def toy(n: int = 100_000, out: Path | None = None, seed: int = 6304) -> dict:
    tl, dl = toy_models()
    seqs = sorted(tl.joint(3))
    pj = np.array([tl.joint(3)[s] for s in seqs])
    qj = np.array([dl.joint(3)[s] for s in seqs])
    assert abs(pj.sum() - 1) < 1e-12 and [9 * a + 3 * b + c for a, b, c in seqs] == list(range(27))
    runs = [("target_only", 1), ("spec", 1), ("spec", 2), ("spec", 4), ("wrong", 1), ("wrong", 2)]
    res = {"n_sequences": n, "seed_base": seed, "target": TARGET, "draft": DRAFT, "alpha_level": 0.01, "runs": {}}
    table = {"sequence": ["".join(map(str, s)) for s in seqs], "p_target": pj.tolist(), "q_draft": qj.tolist(),
             "expected_count": (pj * n).tolist()}
    for i, (kind, g) in enumerate(runs):
        t0 = time.time()
        c, st = sample_counts(kind, n, seed + 1000 * i, g)
        name = kind if kind == "target_only" else f"{kind}_gamma{g}"
        r = chi2(c, pj)
        r.update(stats=st, seconds=time.time() - t0, seed=seed + 1000 * i)
        r["rejected_at_0.01"] = r["p_value"] < 0.01
        r["max_abs_freq_error"] = float(np.abs(c / n - pj).max())
        res["runs"][name] = r
        table[f"count_{name}"] = c.tolist()
        table[f"freq_{name}"] = (c / n).tolist()
        print(f"{name:16s} chi2={r['chi2']:9.2f} p={r['p_value']:.3g} rejected={r['rejected_at_0.01']} ({r['seconds']:.0f}s)", flush=True)
    res["pass"] = (all(not res["runs"][k]["rejected_at_0.01"] for k in res["runs"] if not k.startswith("wrong"))
                   and all(res["runs"][k]["rejected_at_0.01"] for k in res["runs"] if k.startswith("wrong"))
                   and min(r["min_expected"] for r in res["runs"].values()) >= 10)
    # exact one-step marginal of the wrong sampler at step 1 (shows it differs from p): min(p,q) + TV * p
    p1, q1 = np.array(TARGET["init"]), np.array(DRAFT["init"])
    res["wrong_one_step_law"] = (np.minimum(p1, q1) + 0.5 * np.abs(p1 - q1).sum() * p1).tolist()
    res["mechanics"] = mechanics()
    res["pass"] = res["pass"] and all(v["pass"] for v in res["mechanics"].values())
    if out is not None:
        import pandas as pd

        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "toy_chi2.json", res)
        pd.DataFrame(table).to_csv(out / "toy_joint_table.csv", index=False)
    return res


# ============================================================================= mechanics on the toy
def mechanics() -> dict:
    tl, dl = toy_models()
    out = {}
    # (a) one-token rounds: budget 1 -> g = 0, plain target step, no draft pass
    r = sd.speculative(sd.ToyRunner(tl), sd.ToyRunner(dl), [BOS], 1, 4, np.random.Generator(np.random.PCG64(1)), check_invariants=True)
    out["one_token_round"] = {"pass": len(r.tokens) == 1 and r.rounds[0]["g"] == 0 and r.draft_forward == 0 and r.target_forward == 1,
                              "rounds": r.rounds}
    # (b) draft == target: every proposal accepted, bonus token every round, budget respected exactly
    ok, info = True, []
    for budget, g in [(3, 2), (3, 4), (2, 1), (3, 1)]:
        r = sd.speculative(sd.ToyRunner(tl), sd.ToyRunner(tl), [BOS], budget, g, np.random.Generator(np.random.PCG64(2)), check_invariants=True)
        s = r.summary()
        ok &= (len(r.tokens) == budget and s["accepted"] == s["proposed"] and all(x["kind"] in ("bonus", "target") for x in r.rounds))
        info.append({"budget": budget, "gamma": g, "rounds": r.rounds})
    out["full_acceptance_bonus"] = {"pass": bool(ok), "cases": info}
    # (c) variable proposal length: g = min(gamma, remaining - 1) in every round
    ok = True
    for seed in range(200):
        r = sd.speculative(sd.ToyRunner(tl), sd.ToyRunner(dl), [BOS], 3, 4, np.random.Generator(np.random.PCG64(seed)), check_invariants=True)
        emitted = 0
        for x in r.rounds:
            ok &= x["g"] == min(4, 3 - emitted - 1)
            emitted += x["emitted"]
        ok &= emitted == 3 == len(r.tokens)
    out["variable_proposal_length"] = {"pass": bool(ok)}
    # (d) EOS: symbol 2 as EOS -> output ends at the first 2 (whichever path emitted it), never longer than budget
    #     (budget 5 > toy depth: positions beyond 3 reuse the last transition matrix)
    ok, kinds = True, set()
    for g in (1, 2, 3):
        for seed in range(300):
            r = sd.speculative(sd.ToyRunner(tl), sd.ToyRunner(dl), [BOS], 5, g, np.random.Generator(np.random.PCG64(seed)), eos={2}, check_invariants=True)
            t = r.tokens
            if 2 in t:
                ok &= t.index(2) == len(t) - 1 and r.finish == "eos"
                kinds.add(r.rounds[-1]["kind"])
            else:
                ok &= len(t) == 5 and r.finish == "length"
    out["eos"] = {"pass": bool(ok) and {"eos_accepted", "residual", "bonus"} <= kinds, "eos_paths_seen": sorted(kinds)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["toy"])
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from pa4.common.paths import RESULTS

    out = Path(a.out) if a.out else RESULTS / "task3" / "sampler"
    torch.set_num_threads(1)
    r = toy(a.n, out)
    print("PASS" if r["pass"] else "FAIL", {k: v["pass"] for k, v in r["mechanics"].items()})


if __name__ == "__main__":
    main()


# ============================================================================= real-model checks (GPU, before timing)
@torch.inference_mode()
def _full_probs(model, ids: list[int], n: int, dev) -> torch.Tensor:
    x = torch.tensor([ids], device=dev)
    return torch.softmax(model(input_ids=x, logits_to_keep=n).logits[0].float(), -1)


def _cmp(a: torch.Tensor, b: torch.Tensor) -> dict:
    la, lb = a.clamp_min(1e-30).log(), b.clamp_min(1e-30).log()
    top = a.argmax(-1)
    return {"max_tv": float(0.5 * (a - b).abs().sum(-1).max()),
            "max_abs_logp_diff_at_top1": float((la.gather(1, top[:, None]) - lb.gather(1, top[:, None])).abs().max()),
            "argmax_agreement": float((a.argmax(-1) == b.argmax(-1)).float().mean())}


def real_model_checks(cfg, target, draft, tok, prompts: list, dev, n_prompts: int = 3) -> dict:
    """Split-prefill equivalence, cache rollback / position consistency, draft == target full acceptance, invariants."""
    from pa4.task3 import data as D
    from pa4.task3 import models as M

    eos = M.eos_ids(tok, cfg)
    out = {"split_prefill": [], "rollback": [], "self_draft": [], "invariant_runs": []}
    for k, p in enumerate(prompts[:n_prompts]):
        prompt = D.chat_ids(tok, p["text"])
        cont = sd.target_only(sd.HFRunner(target, dev), prompt, 24, np.random.Generator(np.random.PCG64(k)), frozenset()).tokens
        full_ids = prompt + cont
        n = len(cont) + 1  # distributions after prompt[-1] and after each continuation token
        for name, m in (("target", target), ("draft", draft)):
            ref = _full_probs(m, full_ids, n, dev)
            R = sd.HFRunner(m, dev)
            R.feed(prompt[:-1], keep=0)
            seg = full_ids[len(prompt) - 1:]
            got, i, sizes = [], 0, [1, 3, 5, 2, 4, 1, 6, 3]
            while i < len(seg):
                s = sizes[len(got) % len(sizes)]
                chunk = seg[i:i + s]
                got.append(R.feed(chunk, keep=len(chunk)))
                i += len(chunk)
                assert R.cache.get_seq_length() == R.length == len(prompt) - 1 + i
            got = torch.cat(got)
            out["split_prefill"].append({"prompt_id": p["id"], "model": name, "positions": n, **_cmp(ref, got)})
            # rollback: feed 5 tokens, crop to keep 1, feed 3 different tokens -> compare with a fresh forward
            R.reset()
            R.feed(prompt[:-1], keep=0)
            R.feed([prompt[-1]] + cont[:4], keep=5)
            R.crop(len(prompt) + 1)
            alt = cont[10:13]
            got2 = R.feed(alt, keep=3)
            ref2 = _full_probs(m, prompt + cont[:1] + alt, 3, dev)
            out["rollback"].append({"prompt_id": p["id"], "model": name, "cache_len_after": R.cache.get_seq_length(),
                                    "expected_len": len(prompt) + 1 + 3, **_cmp(ref2, got2)})
    # draft == target: proposals accepted with probability min(1, p/q) ~ 1 (p, q differ only by FP16 batch-shape noise)
    for k, p in enumerate(prompts[:2]):
        prompt = D.chat_ids(tok, p["text"])
        r = sd.speculative(sd.HFRunner(target, dev), sd.HFRunner(target, dev), prompt, 48, 4,
                           np.random.Generator(np.random.PCG64(100 + k)), eos, check_invariants=True)
        out["self_draft"].append({"prompt_id": p["id"], **r.summary()})
    for k, p in enumerate(prompts[:2]):
        prompt = D.chat_ids(tok, p["text"])
        for g in (2, 4):
            r = sd.speculative(sd.HFRunner(target, dev), sd.HFRunner(draft, dev), prompt, 64, g,
                               np.random.Generator(np.random.PCG64(200 + k)), eos, check_invariants=True)
            out["invariant_runs"].append({"prompt_id": p["id"], "gamma": g, **r.summary(),
                                          "text": tok.decode(r.tokens, skip_special_tokens=False)})
    tv = max(x["max_tv"] for x in out["split_prefill"] + out["rollback"])
    out["max_tv_split_or_rollback"] = tv
    out["self_draft_acceptance"] = (sum(x["accepted"] for x in out["self_draft"]) / max(1, sum(x["examined"] for x in out["self_draft"])))
    out["pass"] = (tv < 0.02 and all(x["cache_len_after"] == x["expected_len"] for x in out["rollback"])
                   and out["self_draft_acceptance"] > 0.97)
    return out
