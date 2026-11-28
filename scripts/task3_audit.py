"""Task 3 audit against the manual, using only the saved result files.

    python scripts/task3_audit.py [results/task3]      -> <root>/summary/audit.json
"""
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/task3")
FIG = Path("figures") / R.name
cfg = yaml.safe_load(open("configs/task3/task3.yaml"))
jl = lambda p: [json.loads(x) for x in open(p) if x.strip()]
js = lambda p: json.load(open(p))
checks = []
RUNS = ["off_s6304", "off_s6305", "on_s6304", "on_s6305"]
DRAFTS = ["original", *RUNS]


def ok(name, cond, detail=""):
    checks.append({"check": name, "pass": bool(cond), "detail": str(detail)[:300]})


def safe(name, fn):
    try:
        fn()
    except Exception as e:
        ok(name, False, f"error: {e!r}")


# ---------------------------------------------------------------- setup / data / formatting
def setup():
    dc = js(R / "checks/data_check.json")
    ok("data: 500 + 300 training prompts, 60 GSM8K + 30 familiar + 30 shifted test prompts", dc["n_train_math"] == 500 and dc["n_train_short"] == 300
       and dc["n_test_math"] == 60 and dc["n_test_familiar"] == 30 and dc["n_test_shifted"] == 30)
    ok("data: no GSM8K test question or final short-form prompt in training", dc["test_prompts_in_training"] == 0)
    ok("data: training templates = familiar templates; shifted templates held out", dc["familiar_equals_training_templates"] and dc["shifted_templates_in_training"] == 0,
       dc["shifted_templates"])
    tc = js(R / "checks/tokenizer_check.json")
    ok("models: token IDs and chat-template outputs agree on the fixed prompt set (920)", tc["pass"] and tc["n_prompts"] == 920, tc["n_prompts"])
    rm = js(R / "checks/real_model_checks.json")
    ok("models: revisions, versions, device, precision, attention backend recorded",
       rm["target"]["revision"] and rm["draft"]["revision"] and rm["dtype"] == "float16" and rm["attn_implementation"] == "sdpa"
       and rm["env"]["packages"]["transformers"] == "4.57.1" and rm["env"]["packages"]["huggingface_hub"] == "0.36.2" and rm["env"]["packages"]["peft"],
       (rm["gpu"], rm["env"]["packages"]["torch"], rm["env"]["packages"]["peft"]))
    ok("step 1: real-model split-prefill equivalence and cache rollback / position consistency before timing", rm["pass"],
       (rm["max_tv_split_or_rollback"], rm["self_draft_acceptance"]))
    pr = Path("results/task3/checks/supplied_prefix_bank_script.json")
    ok("supplied prefix-bank script probed (deviation evidence)", pr.exists() and "returncode" in js(pr), js(pr)["returncode"] if pr.exists() else None)


def sampler():
    t = js(R / "sampler/toy_chi2.json")
    runs = t["runs"]
    ok("step 1: toy 3-symbol multi-step Markov chi-square, 100,000 fixed-seed sequences of length 3", t["n_sequences"] == 100000 and all(r["n"] == 100000 for r in runs.values()))
    ok("step 1: all expected counts >= 10", min(r["min_expected"] for r in runs.values()) >= 10)
    ok("step 1: correct sampler not rejected at p < 0.01", all(not r["rejected_at_0.01"] for k, r in runs.items() if k.startswith("spec")),
       {k: round(r["p_value"], 4) for k, r in runs.items()})
    ok("step 1: wrong sampler (residual -> p) rejected at p < 0.01", all(r["rejected_at_0.01"] for k, r in runs.items() if k.startswith("wrong")))
    jt = pd.read_csv(R / "sampler/toy_joint_table.csv")
    ok("step 1: joint-sequence probabilities shown (27 cells)", len(jt) == 27 and "p_target" in jt)
    m = t["mechanics"]
    ok("step 1: one-token rounds, full acceptance + bonus, variable proposal length, EOS", all(v["pass"] for v in m.values()), list(m))


# ---------------------------------------------------------------- distillation
def distill():
    for run in RUNS:
        d = R / "train" / run
        res = js(d / "resources.json")
        lg = jl(d / "train_log.jsonl")
        pres = jl(d / "presentations.jsonl")
        ok(f"{run}: 30,000 math + 10,000 short scored tokens", res["scored_tokens"] == {"math": 30000, "short": 10000}, res["scored_tokens"])
        ok(f"{run}: one update per 256 scored tokens (156 x 256 + 64)", [r["tokens"] for r in lg] == [256] * 156 + [64], len(lg))
        ok(f"{run}: per-presentation source ID, rollout seed, response IDs, termination, scored tokens",
           all(all(k in p for k in ("source_id", "rollout_seed", "response_ids", "finish", "n_scored")) for p in pres)
           and sum(p["n_scored"] for p in pres) == 40000, len(pres))
        ok(f"{run}: caps 192 / 32 respected", all(p["resp_len"] <= (192 if p["cat"] == "math" else 32) for p in pres))
        ok(f"{run}: LR 3e-4 logged, loss, steps, time, peak memory", all(abs(r["lr"] - 3e-4) < 1e-12 for r in lg) and res["peak_alloc_gb"] is not None
           and all("kl_per_token" in r and "elapsed_s" in r for r in lg))
        ok(f"{run}: skipped / overflowed updates recorded", "skipped_updates" in res and all("skipped" in r for r in lg), res["skipped_updates"])
        ok(f"{run}: quota truncation recorded", "quota_truncated" in pres[0], res["quota_truncated_presentations"])
        ok(f"{run}: costs separated (teacher generation, rollouts, scoring, backward/updates)",
           all(k in res["seconds"] for k in ("teacher_generation", "student_rollout", "teacher_scoring", "student_forward_backward", "optimizer_step")))
        ok(f"{run}: adapter saved", (d / "adapter.pt").exists() and res["adapter_params"] > 0, res["adapter_params"])
        if run.startswith("off"):
            pool = jl(R / "train" / f"pool_{run.split('_')[1]}.jsonl")
            ok(f"{run}: frozen teacher pool from the 800 training prompts, prepared first", len(pool) == 800 and res["pool"]["n_responses"] == 800
               and res["seconds"]["teacher_generation"] > 0)
            ok(f"{run}: pool rows only from training prompts", all(p["source_id"].startswith(("GSM8K-train-", "SHORT-train-")) for p in pool))
            ok(f"{run}: off-policy prefixes come from the pool", all(p["policy"] == "teacher_pool" for p in pres))
        else:
            ok(f"{run}: on-policy rollouts from the current checkpoint", all(p["policy"].startswith("update_") for p in pres)
               and res["seconds"]["student_rollout"] > 0)
    rc = yaml.safe_load(open(R / "train" / RUNS[0] / "config_resolved.yaml"))["distill"]
    ok("distill: LoRA r 8, alpha 16, dropout 0, q/k/v/o; AdamW 3e-4 wd 0.01; clip 1.0", rc["lora"]["r"] == 8 and rc["lora"]["alpha"] == 16
       and rc["lora"]["dropout"] == 0 and rc["lora"]["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
       and rc["optimizer"]["lr"] == 3e-4 and rc["optimizer"]["weight_decay"] == 0.01 and rc["grad_clip"] == 1.0)
    a, b = jl(R / "train/off_s6304/presentations.jsonl"), jl(R / "train/on_s6304/presentations.jsonl")
    for cat in ("math", "short"):
        x, y = [p["source_id"] for p in a if p["cat"] == cat], [p["source_id"] for p in b if p["cat"] == cat]
        n = min(len(x), len(y))
        ok(f"distill: same {cat} prompt schedule for off- and on-policy (seed 6304)", x[:n] == y[:n], n)


def merge():
    for run in RUNS:
        m = js(R / "merge" / f"{run}.json")
        ok(f"{run}: merged into a fresh FP16 backbone, merged-vs-unmerged logit error reported", m["merged_projections"] == 96
           and "max_abs_logit_diff" in m["merged_vs_unmerged"], m["merged_vs_unmerged"]["max_abs_logit_diff"])
        ok(f"{run}: merged checkpoint pushed to the HF Hub (not committed)", any("merged" in h for h in m.get("hub_paths", [])))


# ---------------------------------------------------------------- banks / distributions
def banks():
    names = cfg["banks"]["names"]
    for n in names:
        rows = jl(R / "banks" / f"{n}.jsonl")
        ok(f"bank {n}: 120 prompts, positions by the course rule, seeds recorded", len(rows) == 120 and all(len(r["positions"]) <= 48 for r in rows)
           and all(r["source_length"] <= 192 for r in rows), len(rows))
    sp = jl(R / "banks/exact_spec_original_gamma4.jsonl")
    te = {r["prompt_id"]: r["seed"] for r in jl(R / "banks/teacher.jsonl")}
    ok("bank iii: our exact speculative sampler, gamma 4, seeds matched to the teacher bank", all(r["sampler"] == "speculative" and r["seed"] == te[r["prompt_id"]] for r in sp))
    ok("own-student banks record the producing checkpoint", all(all("merged" in r["producer"] for r in jl(R / "banks" / f"own_{run}.jsonl")) for run in RUNS))
    d = pd.read_parquet(R / "dist/per_prefix.parquet")
    ok("step 5: every draft on every bank (incl. each other's rollouts)", set(d.bank) == set(names) and set(d.draft) == set(DRAFTS))
    same = all(d[(d.bank == b) & (d.draft == dr)][["prompt_id", "position"]].sort_values(["prompt_id", "position"]).values.tolist()
               == d[(d.bank == b) & (d.draft == "original")][["prompt_id", "position"]].sort_values(["prompt_id", "position"]).values.tolist()
               for b in names for dr in DRAFTS)
    ok("step 5: same prefix IDs / positions for every draft", same)
    ok("step 5: forward KL, reverse KL, TV, 1 - TV, greedy agreement", all(c in d for c in ("fkl", "rkl", "tv", "exp_acc", "greedy_agree")))
    ok("step 5: math / familiar / shifted and short / long positions", set(d.domain) == {"math", "familiar", "shifted"} and set(d.bin) == {"1-16", "17-32", "33-64", "65-192"})
    S = R / "summary"
    ok("step 5: seed dispersion, disagreements, target-vs-speculative consistency", (S / "dist_seed_dispersion.csv").exists()
       and (S / "dist_disagreements.csv").exists() and (S / "consistency_target_vs_spec.csv").exists())


# ---------------------------------------------------------------- speculative benchmarks
def bench():
    for rep in (0, 1):
        s2 = jl(R / f"bench/s2_rep{rep}.jsonl")
        ok(f"step 2 rep {rep}: original draft, gamma 2 and 4, 120 prompts", len(s2) == 240 and {r["gamma"] for r in s2} == {2, 4})
        s6 = jl(R / f"bench/s6_rep{rep}.jsonl")
        ok(f"step 6 rep {rep}: 5 drafts x gamma 2/4 x 120 prompts, 64-token cap, EOS-aware", len(s6) == 1200 and {r["draft"] for r in s6} == set(DRAFTS)
           and all(r["max_new"] == 64 and not r["ignore_eos"] for r in s6))
        ok(f"step 6 rep {rep}: one GPU for every paired comparison", len({r["gpu"] for r in s6}) == 1 and len({r["gpu"] for r in s2}) == 1)
        ok(f"step 6 rep {rep}: adjacent target-only per condition, counterbalanced order", all("target_only" in r for r in s6)
           and {r["first"] for r in s6} == {"spec", "target_only"} and len({r["order_index"] for r in s6}) == 10)
        ok(f"step 6 rep {rep}: four-part per-round timers + prefill + host", all(all(f"t_{k}" in r["spec"] for k in
                                                                                    ("draft_proposal", "target_verification", "acceptance_sampling", "cache_rollback", "prefill", "host")) for r in s6))
        f6 = jl(R / f"bench/s6_fixed64_rep{rep}.jsonl")
        ok(f"fixed-64 diagnostic rep {rep}: 24 math prompts, EOS ignored", len({r["prompt_id"] for r in f6}) == 24 and all(r["ignore_eos"] and r["domain"] == "math" for r in f6)
           and all(r["spec"]["n_tokens"] == 64 for r in f6))
    um = jl(R / "bench/s6_unmerged.jsonl")
    ok("unmerged adapter timed separately", {r["draft"] for r in um} == {"off_s6304", "off_s6304_unmerged"})
    mb = jl(R / "bench/s2_micro.jsonl")
    ok("step 2: isolated draft / target decode cost at several prompt lengths, warm setup", len({r["prompt_len"] for r in mb}) >= 3
       and {r["model"] for r in mb} == {"target", "original"} and all("first_call_s" in r for r in mb))
    r0 = jl(R / "bench/s6_rep0.jsonl")[0]
    ok("per prompt: accepted/examined, accepted/proposed, prefix length, target passes, draft passes, memory, EOS",
       all(k in r0["spec"] for k in ("acc_per_examined", "acc_per_proposed", "mean_accepted_per_verification", "target_passes_per_token",
                                     "draft_forward", "peak_alloc_bytes", "finish", "tokens_per_s")))
    S = R / "summary"
    cm = pd.read_csv(S / "cost_model.csv")
    ok("cost model: c, v_gamma, S_hat, measured S, break-even alpha per gamma", all(c in cm for c in ("c", "v_gamma", "S_hat", "S_measured_decode", "break_even_alpha", "break_even_exists")))
    bt = pd.read_csv(S / "bench_bootstrap.csv")
    ok("paired bootstrap 95 % CIs over prompts, >= 2,000 resamples, seeds separately", (bt.resamples >= 2000).all()
       and any("s6304" in c for c in bt.comparison) and any("s6305" in c for c in bt.comparison), len(bt))
    ok("step 7: by workload and output-length bins; expected vs measured acceptance", (S / "bench_by_domain.csv").exists()
       and (S / "bench_by_output_length.csv").exists() and (S / "expected_vs_measured_acceptance.csv").exists())


def task_systems():
    s = jl(R / "standalone/standalone.jsonl")
    ok("step 7: standalone accuracy, 6 models x 2 reps x 120 prompts, caps 512 / 32", len(s) == 6 * 2 * 120
       and all(r["n_tokens"] <= (512 if r["domain"] == "math" else 32) for r in s))
    ok("step 7: math extraction, format compliance, unextractable and truncated recorded", all("unextractable" in r and "truncated" in r for r in s)
       and all("format_compliant" in r for r in s if r["domain"] != "math"))
    S = R / "summary"
    ok("step 7: deployment break-even incl. distillation + merge cost", (S / "amortisation.csv").exists())
    ok("qualitative matched-prompt continuations (fixed rule)", (S / "qualitative.csv").exists())
    figs = ["sampler_toy_joint.png", "distill_curves.png", "dist_expected_acceptance_by_position.png", "dist_bank_by_draft.png",
            "consistency_pit.png", "bench_time_decomposition.png", "bench_measured_vs_projected.png", "expected_vs_measured_acceptance.png"]
    ok("figures present", all((FIG / f).exists() for f in figs), [f for f in figs if not (FIG / f).exists()])
    ok("every job finished", (R / "_status/all.done").exists() and not list((R / "_status").glob("*.failed")))


for name, fn in [("setup", setup), ("sampler", sampler), ("distill", distill), ("merge", merge), ("banks", banks), ("bench", bench), ("task", task_systems)]:
    safe(name, fn)
out = R / "summary" / "audit.json"
out.parent.mkdir(parents=True, exist_ok=True)
json.dump({"n_checks": len(checks), "n_pass": sum(c["pass"] for c in checks), "checks": checks}, open(out, "w"), indent=1)
for c in checks:
    print("PASS" if c["pass"] else "FAIL", c["check"], "" if c["pass"] else c["detail"])
print(f"{sum(c['pass'] for c in checks)}/{len(checks)} checks pass -> {out}")
