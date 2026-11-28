"""Unit tests for the tricky parts of Task 3 (CPU, tiny random models, ~20 s).  python -m pytest tests/test_task3_core.py -q"""
import copy
import random

import numpy as np
import pytest
import torch

from pa4.task3 import costmodel as CM
from pa4.task3 import data as D
from pa4.task3 import sampler_tests as ST
from pa4.task3 import specdec as sd

torch.manual_seed(0)


# ----------------------------------------------------------------------------- tiny HF model (no tokenizer needed)
@pytest.fixture(scope="module")
def tiny():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    def make(layers, hid, seed):
        torch.manual_seed(seed)
        cfg = Qwen2Config(vocab_size=97, hidden_size=hid, intermediate_size=2 * hid, num_hidden_layers=layers,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512, tie_word_embeddings=True)
        m = Qwen2ForCausalLM(cfg).eval()
        with torch.no_grad():
            m.model.embed_tokens.weight.mul_(4.0)
        return m

    return make(2, 64, 0), make(1, 32, 1)


# ----------------------------------------------------------------------------- sampling primitives
def test_inv_cdf_sampling_distribution():
    p = torch.tensor([0.1, 0.0, 0.6, 0.3])
    rng = np.random.Generator(np.random.PCG64(0))
    c = np.bincount([sd.inv_cdf_sample(p, rng.random()) for _ in range(20000)], minlength=4) / 20000
    assert c[1] == 0 and np.abs(c - p.numpy()).max() < 0.015
    P = torch.stack([p, torch.tensor([0.0, 0.0, 0.0, 1.0])])
    assert sd.inv_cdf_sample_batch(P, np.array([0.05, 0.999]))[0] == 0
    assert sd.inv_cdf_sample_batch(P, np.array([0.95, 0.0]))[1] == 3
    # unnormalised weights (positive residual) are scaled by their total
    assert sd.inv_cdf_sample(torch.tensor([0.0, 2.0, 0.0]), 0.5) == 1


# ----------------------------------------------------------------------------- toy chi-square (reduced N)
def test_toy_chi2_correct_and_wrong():
    tl, _ = ST.toy_models()
    seqs = sorted(tl.joint(3))
    pj = np.array([tl.joint(3)[s] for s in seqs])
    assert abs(pj.sum() - 1) < 1e-12 and pj.min() * 20000 >= 10
    c, _ = ST.sample_counts("spec", 20000, 11, 2)
    assert ST.chi2(c, pj)["p_value"] > 0.01
    c, _ = ST.sample_counts("wrong", 20000, 12, 2)
    assert ST.chi2(c, pj)["p_value"] < 1e-6


def test_toy_mechanics():
    m = ST.mechanics()
    assert all(v["pass"] for v in m.values()), {k: v["pass"] for k, v in m.items()}


# ----------------------------------------------------------------------------- real-model runner / cache
def test_split_prefill_and_rollback(tiny):
    t, _ = tiny
    ids = [random.Random(0).randrange(97) for _ in range(30)]
    with torch.no_grad():
        ref = torch.softmax(t(input_ids=torch.tensor([ids])).logits[0].float(), -1)
    R = sd.HFRunner(t, torch.device("cpu"))
    R.feed(ids[:10], keep=0)
    got = torch.cat([R.feed(ids[10:13], keep=3), R.feed(ids[13:14], keep=1), R.feed(ids[14:30], keep=16)])
    assert (got - ref[10:30]).abs().max() < 1e-5
    # rollback: crop and feed different tokens == fresh forward on the new sequence
    R.crop(12)
    alt = [5, 6, 7]
    g2 = R.feed(alt, keep=3)
    with torch.no_grad():
        r2 = torch.softmax(t(input_ids=torch.tensor([ids[:12] + alt])).logits[0, -3:].float(), -1)
    assert (g2 - r2).abs().max() < 1e-5 and R.cache.get_seq_length() == 15 == R.length


def test_speculative_real_model_invariants_and_self_draft(tiny):
    t, d = tiny
    dev = torch.device("cpu")
    for g in (1, 2, 4):
        r = sd.speculative(sd.HFRunner(t, dev), sd.HFRunner(d, dev), [1, 2, 3], 20, g, np.random.Generator(np.random.PCG64(g)),
                           check_invariants=True)
        assert len(r.tokens) == 20 and r.target_forward == len(r.rounds)
        assert r.draft_forward == sum(x["g"] for x in r.rounds)  # one draft pass per proposal
    # draft == target (fp32): every proposal accepted, bonus every full round
    r = sd.speculative(sd.HFRunner(t, dev), sd.HFRunner(t, dev), [1, 2, 3], 21, 4, np.random.Generator(np.random.PCG64(0)), check_invariants=True)
    s = r.summary()
    assert s["accepted"] == s["proposed"] and s["residual_rounds"] == 0 and len(r.tokens) == 21


def test_speculative_matches_target_law_one_step(tiny):
    """First-token law of the speculative sampler on a real (tiny) model == target softmax (chi-square)."""
    from scipy import stats

    t, d = tiny
    dev = torch.device("cpu")
    prompt = [3, 9, 27]
    with torch.no_grad():
        p = torch.softmax(t(input_ids=torch.tensor([prompt])).logits[0, -1].float(), -1).numpy()
    T, Dr = sd.HFRunner(t, dev), sd.HFRunner(d, dev)
    rng = np.random.Generator(np.random.PCG64(5))
    first = [sd.speculative(T, Dr, prompt, 2, 1, rng).tokens[0] for _ in range(3000)]
    top = np.argsort(-p)[:5]
    obs = np.array([sum(f == k for f in first) for k in top] + [sum(f not in top for f in first)])
    exp = np.array([p[k] for k in top] + [1 - p[top].sum()], dtype=np.float64)
    exp = exp / exp.sum() * 3000
    assert stats.chisquare(obs, exp).pvalue > 0.001


def test_batch_sample_padding_matches_single(tiny):
    t, _ = tiny
    dev = torch.device("cpu")
    prompts = [[4, 5, 6, 7, 8, 9], [10, 11], [12, 13, 14]]
    seeds = [1, 2, 3]
    batch = sd.batch_sample(t, prompts, seeds, 12, {0}, 96, dev)
    for p, s, b in zip(prompts, seeds, batch):
        single = sd.batch_sample(t, [p], [s], 12, {0}, 96, dev)[0]
        assert single["tokens"] == b["tokens"]
    # same law as the speculative / target-only runners: target_only with the same seed draws the same tokens
    r = sd.target_only(sd.HFRunner(t, dev), prompts[0], 12, np.random.Generator(np.random.PCG64(1)), {0})
    assert r.tokens == batch[0]["tokens"]


def test_eos_and_budget_real(tiny):
    t, d = tiny
    dev = torch.device("cpu")
    eos = set(range(0, 97, 4))  # a quarter of the vocabulary: EOS within 40 tokens is (almost) certain
    r = sd.speculative(sd.HFRunner(t, dev), sd.HFRunner(d, dev), [1, 2], 40, 4, np.random.Generator(np.random.PCG64(0)), eos, check_invariants=True)
    assert r.finish == "eos" and r.tokens[-1] in eos and all(x not in eos for x in r.tokens[:-1])
    r2 = sd.speculative(sd.HFRunner(t, dev), sd.HFRunner(d, dev), [1, 2], 40, 4, np.random.Generator(np.random.PCG64(0)), eos, ignore_eos=True)
    assert len(r2.tokens) == 40 and r2.finish == "length"


# ----------------------------------------------------------------------------- data rules
def test_bank_positions_match_course_script():
    def script(pid, which, seq_len):  # verbatim logic of setup_data.py --prefix-banks
        rng = random.Random(f"PA4-banks-v1:6304:{pid}:{which}")
        positions = []
        for lo, hi, n in [(1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)]:
            candidates = list(range(lo, min(hi, seq_len) + 1))
            positions.extend(sorted(rng.sample(candidates, min(n, len(candidates)))))
        return positions

    bins = [[1, 16, 8], [17, 32, 8], [33, 64, 16], [65, 192, 16]]
    for pid, w, L in [("GSM8K-0000", "teacher", 192), ("SHORT-familiar-0001", "original_draft", 4), ("GSM8K-0007", "teacher", 70)]:
        assert D.bank_positions(pid, w, L, bins) == script(pid, w, L)
    pos = D.bank_positions("GSM8K-0000", "teacher", 192, bins)
    assert len(pos) == 48 and sum(p <= 64 for p in pos) == 32
    assert D.bank_seed("teacher", 3) == D.bank_seed("exact_spec_original_gamma4", 3) == 6304 + 3 * 10007
    assert D.bank_seed("original_draft", 3) == 6304 + 3 * 10007 + 123


def test_schedule_round_robin_and_quota():
    train = [{"id": f"m{i}", "cat": "math", "i": i} for i in range(5)] + [{"id": f"s{i}", "cat": "short", "i": 5 + i} for i in range(3)]
    s = D.Schedule(train, 6304, {"math": 30, "short": 10})
    used = {"math": 0, "short": 0}
    seen = {"math": [], "short": []}
    while (c := s.next_category(used)) is not None:
        p, k = s.next_prompt(c)
        seen[c].append(p["id"])
        used[c] += 3 if c == "math" else 1
    assert used == {"math": 30, "short": 10}
    assert sorted(seen["math"][:5]) == [f"m{i}" for i in range(5)] and seen["math"][5:10] == seen["math"][:5]  # cyclic reuse
    assert seen["short"][3:6] == seen["short"][:3]
    s2 = D.Schedule(train, 6304, {"math": 30, "short": 10})
    assert [s2.next_prompt("math")[0]["id"] for _ in range(5)] == seen["math"][:5]  # deterministic, shared by methods


def test_update_sizes():
    from pa4.task3 import distill

    cfg = {"distill": {"quota": {"math": 30000, "short": 10000}, "tokens_per_update": 256}}
    U = distill.n_updates(cfg)
    sizes = [distill.update_size(cfg, u) for u in range(U)]
    assert U == 157 and sizes[:156] == [256] * 156 and sizes[-1] == 64 and sum(sizes) == 40000


def test_answer_scoring():
    assert D.extract_math("so 3+4=7 dollars. The answer is \\boxed{1,234}.") == "1234"
    assert D.extract_math("We get 18 eggs, she earns $18.") == "18"
    assert D.extract_math("no number here") is None
    assert D.math_correct("18.0", "18") and not D.math_correct(None, "1")
    s = D.score_short(" February.", "February", 0)
    assert s["exact"] and s["format_compliant"]
    s = D.score_short("The month is February", "February", 0)
    assert not s["exact"] and not s["format_compliant"] and s["contains"]
    assert D.score_short("PK", "PK", 2)["format_compliant"] and not D.score_short("pk", "PK", 2)["exact"]


# ----------------------------------------------------------------------------- loss / merge / metrics
def test_kl_sum_and_zero_at_teacher(tiny):
    from pa4.task3 import distill

    t, d = tiny
    dev = torch.device("cpu")
    prompt, resp = [1, 2, 3, 4], [5, 6, 7, 8, 9]
    lpT = distill.teacher_logp(t, prompt, resp, 5, dev)
    with torch.no_grad():
        ref = torch.log_softmax(t(input_ids=torch.tensor([prompt + resp[:4]])).logits[0, -5:].float(), -1)
    assert (lpT - ref).abs().max() < 1e-5
    assert abs(float(distill.kl_sum(t, prompt, resp, 0, 5, lpT, dev).detach())) < 1e-5  # student == teacher -> 0
    with torch.no_grad():  # noqa
        k_all = float(distill.kl_sum(d, prompt, resp, 0, 5, lpT, dev))
        k_split = float(distill.kl_sum(d, prompt, resp, 0, 2, lpT, dev)) + float(distill.kl_sum(d, prompt, resp, 2, 5, lpT, dev))
    assert k_all > 0 and abs(k_all - k_split) < 1e-4  # split at an update boundary scores the same prefixes


def test_merge_matches_unmerged(tiny, tmp_path):
    from peft import LoraConfig, get_peft_model

    _, d = tiny
    base = copy.deepcopy(d)
    pm = get_peft_model(copy.deepcopy(d), LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    torch.manual_seed(1)
    for n, p in pm.named_parameters():
        if "lora_B" in n:
            p.data.normal_(0, 0.05)
    state = {n: p.detach().clone() for n, p in pm.named_parameters() if "lora_" in n}
    scale = 2.0
    mods = dict(base.named_modules())
    with torch.no_grad():
        for k, A in state.items():
            if ".lora_A." in k:
                path = k.split("base_model.model.", 1)[1].split(".lora_A.")[0]
                W = mods[path].weight
                W.copy_(W + scale * state[k.replace(".lora_A.", ".lora_B.")] @ A)
    x = torch.tensor([[1, 5, 9, 13, 17]])
    with torch.no_grad():
        a, b, o = base(input_ids=x).logits, pm(input_ids=x).logits, d(input_ids=x).logits
    assert (a - b).abs().max() < 1e-4 and (a - o).abs().max() > 1e-3


def test_tv_identity_and_pit():
    from pa4.task3 import dist_eval

    p = torch.softmax(torch.randn(5, 50), -1)
    q = torch.softmax(torch.randn(5, 50), -1)
    tv = 0.5 * (p - q).abs().sum(-1)
    assert torch.allclose(1 - tv, torch.minimum(p, q).sum(-1), atol=1e-6)
    # PIT of tokens sampled from p is uniform
    rng = np.random.Generator(np.random.PCG64(0))
    P = p[0].repeat(4000, 1)
    x = torch.tensor([sd.inv_cdf_sample(p[0], rng.random()) for _ in range(4000)])
    u = dist_eval._pit(P.log(), x, torch.as_tensor(rng.random(4000), dtype=torch.float64))
    from scipy import stats

    assert stats.kstest(u.numpy(), "uniform").pvalue > 0.01


def test_cost_model():
    assert abs(CM.s_hat(1.0, 4, 0.0, 1.0) - 5.0) < 1e-12
    a = CM.break_even_alpha(2, 0.3, 1.1)  # 1 + a + a^2 = 1.7
    assert abs(1 + a + a * a - 1.7) < 1e-8
    assert CM.break_even_alpha(4, 1.0, 1.2) is None  # 5 <= 5.2: no alpha breaks even
    assert CM.break_even_alpha(2, 0.0, 0.5) == 0.0
    r = CM.paired_bootstrap(lambda a, b: float(np.mean(a - b)), [np.ones(50), np.zeros(50)], n=200)
    assert r["estimate"] == 1.0 and r["ci_low"] == r["ci_high"] == 1.0


# ----------------------------------------------------------------------------- end-to-end distillation accounting
def test_train_run_exact_budget_and_splits(tmp_path, monkeypatch):
    """Tiny models: quota math 270 + short 30, 50 tokens per update -> 6 updates of 50, responses split across update
    boundaries, quota-truncated final presentations; off- and on-policy see the same prompt sequences."""
    import subprocess
    import sys

    from pa4.common.paths import DATA_REPO, REPO

    if not (DATA_REPO / "data" / "short_form" / "short_train.jsonl").exists():
        pytest.skip("course data repo not available")
    subprocess.run([sys.executable, str(REPO / "scripts" / "make_tiny_local_t3.py"), str(tmp_path / "m")], check=True, capture_output=True)
    monkeypatch.setenv("PA4_T3_TARGET_DIR", str(tmp_path / "m" / "target"))
    monkeypatch.setenv("PA4_T3_DRAFT_DIR", str(tmp_path / "m" / "draft"))
    monkeypatch.setenv("PA4_T3_TINY", "1")
    from pa4.task3 import config, distill
    from pa4.task3 import models as M

    cfg = config.load()
    cfg["distill"].update(quota={"math": 270, "short": 30}, tokens_per_update=50, caps={"math": 23, "short": 7})
    cfg["subset"]["train_prompts"] = {"math": 6, "short": 4}
    dev = torch.device("cpu")
    tok = M.load_tok(cfg, "target")
    teacher, _ = M.load_model(cfg, "target", dev)
    P = D.load_prompts(cfg)
    seqs = {}
    for method in ("off_policy", "on_policy"):
        out = tmp_path / "train" / method
        res = distill.train_run(cfg, method, 6304, teacher, tok, P["train"], dev, out, tmp_path / "scratch")
        log = [__import__("json").loads(x) for x in (out / "train_log.jsonl").read_text().splitlines()]
        pres = [__import__("json").loads(x) for x in (out / "presentations.jsonl").read_text().splitlines()]
        assert res["updates"] == 6 and [r["tokens"] for r in log] == [50] * 6
        assert sum(r["n_scored"] for r in pres) == 300 and res["scored_tokens"] == {"math": 270, "short": 30}
        assert res["split_presentations"] >= 1 and all(r["n_scored"] <= r["resp_len"] for r in pres)
        assert sum(r["n_scored"] for r in pres if r["cat"] == "math") == 270
        seqs[method] = [(r["cat"], r["source_id"]) for r in pres]
    for cat in ("math", "short"):
        a = [s for c, s in seqs["off_policy"] if c == cat]
        b = [s for c, s in seqs["on_policy"] if c == cat]
        n = min(len(a), len(b))
        assert a[:n] == b[:n]


def test_train_resume_from_recovery_is_identical(tmp_path, monkeypatch):
    """Interrupt after 4 of 6 updates (recovery every 2), rerun -> same adapter and logs as an uninterrupted run."""
    import json
    import subprocess
    import sys

    from pa4.common.paths import DATA_REPO, REPO

    if not (DATA_REPO / "data" / "short_form" / "short_train.jsonl").exists():
        pytest.skip("course data repo not available")
    subprocess.run([sys.executable, str(REPO / "scripts" / "make_tiny_local_t3.py"), str(tmp_path / "m")], check=True, capture_output=True)
    monkeypatch.setenv("PA4_T3_TARGET_DIR", str(tmp_path / "m" / "target"))
    monkeypatch.setenv("PA4_T3_DRAFT_DIR", str(tmp_path / "m" / "draft"))
    monkeypatch.setenv("PA4_T3_TINY", "1")
    from pa4.task3 import config, distill
    from pa4.task3 import models as M

    cfg = config.load()
    cfg["distill"].update(quota={"math": 270, "short": 30}, tokens_per_update=50, caps={"math": 23, "short": 7}, recovery_every_updates=2)
    cfg["subset"]["train_prompts"] = {"math": 6, "short": 4}
    dev = torch.device("cpu")
    tok = M.load_tok(cfg, "target")
    teacher, _ = M.load_model(cfg, "target", dev)
    P = D.load_prompts(cfg)
    a = distill.train_run(cfg, "on_policy", 6305, teacher, tok, P["train"], dev, tmp_path / "a", tmp_path / "sa")
    r = distill.train_run(cfg, "on_policy", 6305, teacher, tok, P["train"], dev, tmp_path / "b", tmp_path / "sb", _stop_after=4)
    assert r["status"] == "preempted"
    b = distill.train_run(cfg, "on_policy", 6305, teacher, tok, P["train"], dev, tmp_path / "b", tmp_path / "sb")
    assert a["updates"] == b["updates"] == 6
    sa, sb = torch.load(tmp_path / "a" / "adapter.pt"), torch.load(tmp_path / "b" / "adapter.pt")
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    la = [json.loads(x)["kl_per_token"] for x in (tmp_path / "a" / "train_log.jsonl").read_text().splitlines()]
    lb = [json.loads(x)["kl_per_token"] for x in (tmp_path / "b" / "train_log.jsonl").read_text().splitlines()]
    assert la == lb
