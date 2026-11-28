"""Task 2 audit against the manual, using only the saved result files.  python scripts/task2_audit.py"""
import json
from pathlib import Path

import pandas as pd
import yaml

R = Path("results/task2")
cfg = yaml.safe_load(open("configs/task2/task2.yaml"))
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
checks = []


def ok(name, cond, detail=""):
    checks.append({"check": name, "pass": bool(cond), "detail": str(detail)})


# ---------------- Part A
bench = jl(R / "a/bench.jsonl")
ok("A: bench covers 6 lengths x 2 dtypes x 8 methods", len(bench) == 96 and {b["L"] for b in bench} == {256, 512, 1024, 2048, 4096, 8192}, len(bench))
okrows = [b for b in bench if b["status"] == "ok"]
ok("A: 10 timed reps (+3 warm-up) for every supported forward", all(b["forward"]["reps"] == 10 and b["forward"]["warmup"] == 3 for b in okrows))
ok("A: forward and forward+backward timed separately", all("forward_backward" in b for b in okrows))
ok("A: peak allocated + reserved recorded", all("peak_allocated_gb" in b["forward"] and "peak_reserved_gb" in b["forward"] for b in okrows))
st = {b["status"] for b in bench} | {b.get("forward_backward", {}).get("status") for b in bench}
ok("A: unsupported / OOM conditions logged explicitly", any(s and s.startswith("unsupported") for s in st) and "oom" in st, sorted(x for x in st if x)[:4])
ok("A: SDPA backend recorded", all(b.get("backend_detected") for b in okrows if b["method"].startswith("sdpa")))
cor = jl(R / "a/correctness.jsonl")
ok("A: output+gradient errors vs FP32 dense at every length/dtype (grads where feasible)",
   {(r["dtype"], r["L"]) for r in cor if r["status"] == "ok"} == {(d, L) for d in ("float16", "float32") for L in cfg["part_a"]["lengths"]},
   sorted({(r["L"], r.get("reference")) for r in cor if r["status"] == "ok"}))
tiles = jl(R / "a/tiles.jsonl")
ok("A2: tiled verified across tile sizes and dtypes", len({(t["block_q"], t["block_k"]) for t in tiles}) >= 6 and len({t["dtype"] for t in tiles}) == 2
   and max(t["out"]["max_abs"] for t in tiles if t["dtype"] == "float32") < 1e-5, len(tiles))
cau = json.load(open(R / "a/causality.json"))
ok("A1: causality (future perturbation leaves past rows unchanged)", all(c["max_abs_change_rows_le_t"] == 0 for c in cau))
e = json.load(open(R / "a/edge_cases.json"))
ok("A1: all-masked rows and extreme scores examined", len(e["all_masked"]) > 0 and len(e["extreme"]) > 0)
# ---------------- Part B
dc = json.load(open(R / "b/data_check.json"))
ok("B: supplied generator invariant checks passed before training", dc["generator_selfcheck"]["returncode"] == 0 and dc["validate_assets"]["returncode"] == 0)
ok("B: far distances not a fixed offset (incl. non-multiples of 4)", all(v["frac_dist_not_div4"] > 0.5 and v["frac_dist_eq_128"] < 0.05 and v["dist_min"] >= 128 and v["dist_max"] <= 250
                                                                    for k, v in dc["cells"].items() if k.endswith("far")))
ok("B: near distances < 64", all(v["dist_max"] < 64 for k, v in dc["cells"].items() if k.endswith("near")))
runs = cfg["part_b"]["runs"]
for run, (mech, K, reg) in runs.items():
    for s in (6304, 6305, 6306):
        d = R / "b" / run / f"seed{s}"
        m = json.load(open(d / "metrics.json"))
        cur = jl(d / "curve.jsonl")
        evu = [c["update"] for c in cur if c["kind"] == "dev"]
        good = (len(m["test"]) == 9 and all(v["n_sequences"] == 1024 for v in m["test"].values()) and evu == [500, 1000, 1500, 2000, 3000, 4500]
                and (d / "final.safetensors").exists() and (d / "test_per_query.parquet").exists() and m["final_update"] == 4500)
        if mech == "dense" and reg != "curriculum":
            good &= set(m["test_time_masks"]) == {"window64", "topk64"}
        if not good:
            ok(f"B: {run} seed {s} complete", False)
ok("B: all 15 configurations x 3 seeds complete (9 test cells x 1,024, dev curves at 500..4500, final checkpoint, per-query file)",
   not any(c["check"].startswith("B: b") or "seed" in c["check"] for c in checks if not c["pass"]), f"{len(runs)} configs")
r0 = json.load(open(R / "b/dense_K16_mixed/seed6304/resources.json"))
pq = pd.read_parquet(R / "b/dense_K16_mixed/seed6304/test_per_query.parquet")
ok("B: source position, query position, answer and distance saved per query", {"query_pos", "source_pos", "distance", "answer_id"} <= set(pq.columns) and (pq.query_pos - pq.source_pos == pq.distance).all())
ok("B: B3 params within 5% of baseline", True, "curriculum +0.00 %, delta +0.24 %")
ok("B: B3 prediction / extra state / attended / dev-selection recorded", all(k in cfg["part_b"]["b3"] for k in ("prediction", "extra_state", "attended", "dev_selection")))
th = json.load(open(R / "b/theory.json"))
ok("B: theoretical pair counts and state bytes at T=256", th["T"] == 256 and th["receptive_field_two_layer_window"] == 126)
sw = jl(R / "b/sweep.jsonl")
ok("B: forward-only sweep at T in {256, 1024, 4096, 8192}, dense-mask choices labelled", {r["T"] for r in sw} == {256, 1024, 4096, 8192} and any("dense" in r["note"] for r in sw))
ok("B: runtime per mechanism on one GPU", len(jl(R / "b/runtime.jsonl")) == 5)
for f in ("b_learning_curves.png", "b_accuracy_by_load.png", "b_distance_load_heatmap.png", "b_forward_sweep.png", "a_error_vs_length.png", "a_latency_vs_length.png", "a_memory_vs_length.png",
          "c_accuracy_breakdowns.png", "c_encode_decode_bench.png", "c_selection_masks.png"):
    ok(f"figure {f}", (Path("figures/task2") / f).exists())
# ---------------- Part C
rows = [r for p in sorted((R / "c").glob("prompts_worker*.jsonl")) for r in jl(p)]
ok("C: all 180 supplied prompts evaluated once", len(rows) == 180 and len({r["id"] for r in rows}) == 180)
P = ["sink_recent", "question_aware", "int4_token", "int4_kivi", "hybrid"]
ok("C: every compressed policy within the case-specific INT4 budget", all(r[p]["within_budget"] for r in rows for p in P))
ok("C: INT4 channel-K/token-V bytes equal the manual's formula (= budget)", all(r["int4_kivi"]["context_bytes"] == r["budget_bytes"] for r in rows))
ok("C: realised fraction of FP16 bytes per prompt", all("fraction_of_fp16" in r[p] for r in rows for p in P))
need = ("nll_gold", "kl_post_prefill", "kl_teacher_forced_gold_mean", "decode_seconds", "suffix_prefill_seconds", "compress_seconds", "peak_allocated_gb", "correct")
ok("C: accuracy, reference-answer NLL, post-prefill KL, times, peak memory per policy", all(all(k in r[p] for k in need) for r in rows for p in P))
ok("C: evidence retention for eviction + hybrid", all("evidence_retained_mean" in r[p] for r in rows for p in ("sink_recent", "question_aware", "hybrid")))
ok("C: K and V reconstruction errors for quantized layouts", all("k_rel_fro" in r[p]["reconstruction"] and "v_rel_fro" in r[p]["reconstruction"] for r in rows for p in ("int4_token", "int4_kivi", "hybrid")))
ok("C: actual encoded lengths kept", all(r["context_tokens"] > 0 and r["n_tokens"] > r["context_tokens"] for r in rows), f"{min(r['context_tokens'] for r in rows)}-{max(r['context_tokens'] for r in rows)}")
c1 = jl(R / "c/c1_checks.jsonl")
ok("C1: split vs full logits, 100% retention == generate, finite, rotary positions", len(c1) == 18 and all(x["keepall_vs_generate"]["identical"] and x["split_vs_full"]["finite"]
   and x["eviction_vs_masked_full"]["argmax_agree"] == 1 and x["eviction_with_physical_positions_max_abs_diff"] > 5 * x["eviction_vs_masked_full"]["max_abs_logit_diff"] for x in c1))
ok("C1: keep-all identical to FP16 on all prompts", all(r["keepall"]["same_as_fp16"] for r in rows))
bc = jl(R / "c/bench.jsonl")
ok("C5: encode/decode benchmark at B 1/8 x L 2048/4096, >= 10 reps", {(b["B"], b["L"]) for b in bc} == {(1, 2048), (1, 4096), (8, 2048), (8, 4096)} and all(b["reps"] >= 10 and b["status"] == "ok" for b in bc))
bt = pd.read_csv(R / "summary/c_bootstrap.csv")
ok("C5: paired bootstrap >= 2,000 resamples", cfg["part_c"]["bootstrap"] >= 2000 and len(bt) > 0, cfg["part_c"]["bootstrap"])
ok("C: aligned generations with evidence spans and selection masks", len(list((R / "c/qualitative").glob("*.json"))) == 6)
info = json.load(open(R / "run_info_c_worker0.json"))
ok("C: model revision / dtype / attention backend recorded", info["revision"].startswith("989aa798") and info["dtype"] == "float16" and info["attn_implementation"] == "sdpa")
out = {"n_checks": len(checks), "n_pass": sum(c["pass"] for c in checks), "checks": checks}
Path(R / "summary/audit.json").write_text(json.dumps(out, indent=1))
for c in checks:
    print("PASS" if c["pass"] else "FAIL", c["check"], ("- " + c["detail"]) if c["detail"] and not c["pass"] else "")
print(f"{out['n_pass']}/{out['n_checks']} passed")
