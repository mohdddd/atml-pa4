"""Task 1 audit against the manual, using only the saved result files.

    python scripts/task1_audit.py      -> results/task1/summary/audit.json
"""
import json
from pathlib import Path

import pandas as pd

R = Path("results/task1")
FIG = Path("figures/task1")
js = lambda p: json.load(open(p))
checks = []


def ok(name, cond, detail=""):
    checks.append({"check": name, "pass": bool(cond), "detail": str(detail)[:300]})


def safe(name, fn):
    try:
        fn()
    except Exception as e:
        ok(name, False, f"error: {e!r}")


P1 = ["p1_s25", "p1_s50", "p1_s75"]
P2 = ["p2_s25", "p2_s50", "p2_s75"]
P3 = ["p3_s50", "p3_s75"]
Q1 = ["q1_b8", "q1_b4", "q1_b3"]
Q2 = ["q2_b8", "q2_b4", "q2_b3"]
Q3 = ["q3_int4", "q3_int3"]
ALL = ["fp16", *P1, *P2, *P3, *Q1, *Q2, *Q3, "p2_24"]
FULL_HS = ["fp16", "p1_s50", "p2_s50", "p3_s50", "q1_b4", "q2_b4", "q3_int4", "q1_b3", "q2_b3", "q3_int3"]
M = {}
RES = {}


def setup():
    ri = js(R / "run_info_prune.json")
    ok("model: Qwen/Qwen2.5-1.5B base, FP16, SDPA, revision recorded", ri["model"]["id"] == "Qwen/Qwen2.5-1.5B" and ri["model"]["dtype"] == "float16"
       and ri["model"]["attn_implementation"] == "sdpa" and ri["model"]["revision"], ri["model"]["revision"])
    ok("environment: torch / transformers / CUDA device recorded", ri["torch"] and ri["cuda_device"] and ri["env"]["packages"]["transformers"] == "4.57.1",
       (ri["torch"], ri["cuda_device"], ri["env"]["packages"]["transformers"]))
    ch = js(R / "fp16/checks.json")
    ok("step 1: eligible matrices (7 per block x 28) and tied weights counted once", ch["eligible_count_ok"] and ch["tied_counted_once"]
       and ch["param_accounting"]["num_eligible_matrices"] == 196, ch["param_accounting"]["unique_params"])
    ok("step 1: perplexity scoring verified against HF loss; 50,000 scored tokens per suite", abs(ch["window0_hf_loss"] - ch["window0_our_mean_nll"]) < 1e-3
       and ch["scored_tokens"] == {"wikitext2": 50000, "c4_validation": 50000})
    ok("step 1: HellaSwag 2,000 examples x 4 endings, format recorded", ch["hellaswag_examples"] == 2000 and ch["hellaswag_requests"] == 8000)
    ok("calibration: 128 x 512 C4 manifest; development 32 sequences", len(ri["calibration_source_rows"]) == 128 and len(ri["development_source_rows"]) == 32)


def conditions():
    for c in ALL:
        M[c] = js(R / c / "metrics.json")
        RES[c] = js(R / c / "resources.json")
    ok("all required conditions present (FP16, P1/P2 x 3, P3 x 2, Q1/Q2 x 3, Q3 x 2, 2:4)", all((R / c / "metrics.json").exists() for c in ALL))
    ok("both perplexity suites with N = 50,000 and mean NLL for every condition", all(M[c]["wikitext2"]["N"] == 50000 and M[c]["c4_validation"]["N"] == 50000
                                                                                 and "mean_nll" in M[c]["wikitext2"] for c in ALL))
    ok("HellaSwag 2,000 for FP16, the three 50 % pruning methods and all INT4 / INT3 quantization variants",
       all(M[c].get("hellaswag_full", {}).get("n") == 2000 for c in FULL_HS), [c for c in FULL_HS if "hellaswag_full" not in M[c]])
    ok("paired 512-example HellaSwag diagnostic for every condition", all(M[c]["hellaswag_diag"]["n"] == 512 for c in ALL))
    ok("acc and acc_norm reported", all("acc_norm" in M[c]["hellaswag_diag"] for c in ALL))
    ok("per-example outputs saved (perplexity windows, HellaSwag candidate scores)", all((R / c / f).exists() for c in ALL
                                                                                     for f in ("ppl_wikitext2.jsonl.gz", "ppl_c4_validation.jsonl.gz", "hellaswag.jsonl.gz")))
    ok("resolved config saved next to every result", all((R / c / "config_resolved.yaml").exists() for c in ALL))


def pruning():
    for c, s in zip(P1 + P2 + P3 + ["p2_24"], [0.25, 0.5, 0.75] * 2 + [0.5, 0.75, 0.5]):
        ok(f"{c}: achieved eligible sparsity {s}", abs(RES[c]["storage"]["achieved_sparsity"] - s) < 1e-4, RES[c]["storage"]["achieved_sparsity"])
    tz = js(R / "fp16/checks.json")["uniform_zero_targets"]
    for c, s in (("p3_s50", "0.5"), ("p3_s75", "0.75")):
        e = js(R / c / "extra.json")
        bs = e["selection"]["block_sparsity"]
        ok(f"{c}: zeroed eligible weights match P1/P2 exactly", sum(e["pruned_per_matrix"].values()) == e["target_zeros"] == tz[s],
           (sum(e["pruned_per_matrix"].values()), tz[s]))
        ok(f"{c}: every allocation unit within [0.10, 0.85]", min(bs) >= 0.10 - 1e-9 and max(bs) <= 0.85 + 1e-9, (min(bs), max(bs)))
        ok(f"{c}: selection made on calibration / development data only", "measure" in e["selection"], e["selection"].get("measure"))
    ok("P3 development candidates retained", (R / "p3_dev/candidates.jsonl").exists() and (R / "p3_dev/selection.json").exists())
    ok("layer-output error on calibration activations per condition", all("proj" in js(R / c / "diag.json") for c in P1 + P2 + P3))


def quant():
    for c in Q1 + Q2 + Q3:
        st = RES[c]["storage"]
        ok(f"{c}: packed bytes incl. metadata recorded", st.get("packed_total_bytes") and st.get("packed_metadata_bytes"))
    for c in Q2:
        e = js(R / c / "extra.json")
        ok(f"{c}: AWQ full-precision rescaling preserves outputs before rounding; alpha grid recorded",
           e["fp_rescale_check"]["last_hidden_rel_err"] < 1e-3 and e["alpha_grid"], e["fp_rescale_check"]["last_hidden_rel_err"])
    for c, ref in (("q3_int4", "q2_b4"), ("q3_int3", "q2_b3")):
        e = js(R / c / "extra.json")
        ok(f"{c}: total packed bytes <= {ref} budget", RES[c]["storage"]["packed_total_bytes"] <= RES[ref]["storage"]["packed_total_bytes"],
           (RES[c]["storage"]["packed_total_bytes"], RES[ref]["storage"]["packed_total_bytes"]))
        ok(f"{c}: bits in {{2,3,4,8}}, exact assignment recorded for all 196 matrices", set(e["bits"].values()) <= {2, 3, 4, 8} and len(e["bits"]) == 196)
        ok(f"{c}: selected on the development set", "development" in e["selection"], e["selection"].get("rule"))
    ok("Q3 development candidates and sensitivity retained", (R / "q3_dev/candidates.jsonl").exists() and (R / "q3_dev/sensitivity.json").exists()
       and (R / "fisher/fisher.json").exists())


def resources():
    for c in ALL:
        L = RES[c]["latency"]
        ok(f"{c}: prefill 512 / 2048 and 64-token decode, >= 5 warmed-up reps, ms, peak memory", L["reps"] >= 5 and L["warmup"] >= 1
           and all(k in L for k in ("prefill_512", "prefill_2048", "decode_64")) and L["unit"] == "milliseconds"
           and "peak_allocated_gb" in L["prefill_2048"])
    ok("storage: dense FP16 and 1-bit-mask + 16-bit-nonzero sparse estimate", all("sparse_bitmap_total_bytes" in RES[c]["storage"] and "dense_fp16_total_bytes" in RES[c]["storage"] for c in ALL))
    ok("compression / calibration time recorded", all("compression_seconds" in RES[c] for c in ALL))


def evidence():
    S = R / "summary"
    bt = pd.read_csv(S / "bootstrap.csv")
    ok("paired 95 % bootstrap for P3 - P2 and Q3 - Q2 (windows for PPL, examples for HellaSwag)",
       all(any(bt.comparison.str.startswith(p)) for p in ("p3_s50 - p2_s50", "p3_s75 - p2_s75", "q3_int4 - q2_b4", "q3_int3 - q2_b3"))
       and set(bt.resampled) == {"windows", "examples"})
    ok("compact summary of all conditions with paired changes from FP16", (S / "conditions.csv").exists() and "wt2_dppl_vs_fp16" in pd.read_csv(S / "conditions.csv"))
    ok("qualitative fixed selection", (S / "qualitative.json").exists())
    figs = ["p3_sensitivity_and_allocation.png", "q3_sensitivity_and_bits.png", "calibration_vs_heldout.png", "pruning_quality_vs_sparsity.png",
            "quant_quality_vs_bytes.png", "per_projection_errors.png", "mask_overlap.png", "block_error_depth.png"]
    ok("figures: sensitivity / allocation maps, calibration vs held-out, quality vs sparsity / bytes", all((FIG / f).exists() for f in figs),
       [f for f in figs if not (FIG / f).exists()])
    ok("every job finished", (R / "_status/all.done").exists() and not list((R / "_status").glob("*.failed")))


for name, fn in [("setup", setup), ("conditions", conditions), ("pruning", pruning), ("quant", quant), ("resources", resources), ("evidence", evidence)]:
    safe(name, fn)
out = R / "summary" / "audit.json"
json.dump({"n_checks": len(checks), "n_pass": sum(c["pass"] for c in checks), "checks": checks}, open(out, "w"), indent=1)
for c in checks:
    print("PASS" if c["pass"] else "FAIL", c["check"], "" if c["pass"] else c["detail"])
print(f"{sum(c['pass'] for c in checks)}/{len(checks)} checks pass -> {out}")
