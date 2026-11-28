"""Task 1 summary tables, paired bootstrap intervals, figures and qualitative cases (from saved results only).

    python -m pa4.task1.pipeline aggregate      (PA4_DRY_RUN=1 for the dry-run folder)

Outputs: results/task1/summary/{summary.md, conditions.csv, bootstrap.csv, per_projection_errors.csv,
block_errors.csv, p3_candidates.csv, q3_candidates.csv, qualitative.json} and figures/task1/*.png.

Bootstrap (paired, 95% percentile, 10,000 resamples, seed 6304): HellaSwag resamples examples (the same
resampled examples for both conditions); perplexity resamples whole evaluation windows and recomputes the
pooled token NLL (sum NLL / sum tokens) for both conditions before exponentiating.
Qualitative rule: among the first 512 HellaSwag IDs (evaluated for every condition), in manifest order,
(a) the first 6 examples the FP16 model gets right (acc_norm) and at least one of the 50%-sparsity / INT3
conditions gets wrong, (b) the first 2 examples FP16 gets wrong and at least one such condition gets right.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from pa4.common.paths import FIGURES
from pa4.common.runlog import read_json, read_jsonl, write_json
from pa4.task1 import config, data
from pa4.task1.modeling import PROJS

PRUNE = ["p1_s25", "p1_s50", "p1_s75", "p2_s25", "p2_s50", "p2_s75", "p2_24", "p3_s50", "p3_s75"]
QUANT = ["q1_b8", "q1_b4", "q1_b3", "q2_b8", "q2_b4", "q2_b3", "q3_int4", "q3_int3"]
ALL = ["fp16"] + PRUNE + QUANT
LABEL = {"fp16": "FP16", "p1": "P1 magnitude", "p2": "P2 Wanda", "p3": "P3 nonuniform Wanda", "p2_24": "Wanda 2:4",
         "q1": "Q1 RTN", "q2": "Q2 AWQ-style", "q3": "Q3 mixed precision"}
COLOR = {"fp16": "#444444", "p1": "#1f77b4", "p2": "#ff7f0e", "p3": "#2ca02c", "p2_24": "#d62728",
         "q1": "#1f77b4", "q2": "#ff7f0e", "q3": "#2ca02c"}
PAIRS = [("p3_s50", "p2_s50"), ("p3_s75", "p2_s75"), ("q3_int4", "q2_b4"), ("q3_int3", "q2_b3")]


def method(c):
    return "p2_24" if c == "p2_24" else c.split("_")[0]


def _load(root, c):
    d = root / c
    if not (d / "metrics.json").exists():
        return None
    out = {"metrics": read_json(d / "metrics.json"), "res": read_json(d / "resources.json"), "diag": read_json(d / "diag.json")}
    out["extra"] = read_json(d / "extra.json") if (d / "extra.json").exists() else {}
    for s in ("wikitext2", "c4_validation"):
        f = d / f"ppl_{s}.jsonl.gz"
        out[s] = read_jsonl(f) if f.exists() else None
    f = d / "hellaswag.jsonl.gz"
    out["hs"] = {r["order"]: r for r in read_jsonl(f)} if f.exists() else None
    return out


def _w(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _fmt(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def condition_rows(R):
    base = R.get("fp16")
    rows = []
    for c in ALL:
        r = R.get(c)
        if r is None:
            continue
        m, st, lat = r["metrics"], r["res"]["storage"], r["res"].get("latency", {})
        row = {"condition": c, "method": LABEL.get(method(c), c),
               # pruning: achieved eligible-weight sparsity; quantization: not a sparsity (fraction of weights
               # that happen to dequantize to exactly 0 is kept separately)
               "achieved_sparsity": st["achieved_sparsity"] if c[0] != "q" else 0.0,
               "exact_zero_fraction": 1 - st["eligible_nonzeros"] / st["eligible_weights"],
               "nominal_bits": st.get("nominal_bits_per_eligible_weight"),
               "effective_bits_incl_metadata": st.get("effective_bits_per_eligible_weight"),
               "reported_storage_MB": st["reported_storage_bytes"] / 1e6,
               "dense_fp16_MB": st["dense_fp16_total_bytes"] / 1e6,
               "sparse_bitmap_MB": st["sparse_bitmap_total_bytes"] / 1e6,
               "packed_MB": st.get("packed_total_bytes", float("nan")) / 1e6 if "packed_total_bytes" in st else None}
        for s, tag in (("wikitext2", "wt2"), ("c4_validation", "c4")):
            if s in m:
                row[f"{tag}_N"] = m[s]["N"]
                row[f"{tag}_nll"] = m[s]["mean_nll"]
                row[f"{tag}_ppl"] = m[s]["ppl"]
                if base and c != "fp16":
                    row[f"{tag}_dppl_vs_fp16"] = m[s]["ppl"] - base["metrics"][s]["ppl"]
        for hk, tag in (("hellaswag_diag", "hs512"), ("hellaswag_full", "hs2000")):
            if hk in m:
                row[f"{tag}_acc"] = m[hk]["acc"]
                row[f"{tag}_acc_norm"] = m[hk]["acc_norm"]
                if base and c != "fp16" and hk in base["metrics"]:
                    row[f"{tag}_dacc_norm_pp"] = 100 * (m[hk]["acc_norm"] - base["metrics"][hk]["acc_norm"])
        row["calib_nll"] = m["calibration"]["mean_nll"]
        row["dev_nll"] = m["development"]["mean_nll"]
        row["compression_s"] = r["res"]["compression_seconds"]
        row["compression_peak_GB"] = r["res"]["compression_peak_allocated_gb"]
        for k in ("prefill_512", "prefill_2048", "decode_64"):
            if k in lat:
                row[f"{k}_ms"] = lat[k]["mean_ms"]
                row[f"{k}_std_ms"] = lat[k]["std_ms"]
        if "prefill_2048" in lat:
            row["peak_prefill2048_GB"] = lat["prefill_2048"].get("peak_allocated_gb")
            row["peak_decode_GB"] = lat["decode_64"].get("peak_allocated_gb")
        rows.append(row)
    return rows


def bootstrap(R, B, seed):
    rng = np.random.default_rng(seed)
    out = []
    for a, b in PAIRS:
        A, Bc = R.get(a), R.get(b)
        if A is None or Bc is None:
            continue
        for s in ("wikitext2", "c4_validation"):
            wa = {w["window_id"]: w for w in A[s]}
            wb = {w["window_id"]: w for w in Bc[s]}
            ids = sorted(wa)
            assert ids == sorted(wb)
            n = np.array([wa[i]["n"] for i in ids], float)
            la = np.array([wa[i]["nll_sum"] for i in ids])
            lb = np.array([wb[i]["nll_sum"] for i in ids])
            idx = rng.integers(0, len(ids), (B, len(ids)))
            d = np.exp(la[idx].sum(1) / n[idx].sum(1)) - np.exp(lb[idx].sum(1) / n[idx].sum(1))
            pt = math.exp(la.sum() / n.sum()) - math.exp(lb.sum() / n.sum())
            out.append(dict(comparison=f"{a} - {b}", metric=f"{s} ppl", units="perplexity", n_units=len(ids),
                            resampled="windows", estimate=pt, ci_low=float(np.percentile(d, 2.5)), ci_high=float(np.percentile(d, 97.5))))
        common = sorted(set(A["hs"]) & set(Bc["hs"]))
        for metric, k in (("hellaswag acc", "pred"), ("hellaswag acc_norm", "pred_norm")):
            ca = np.array([A["hs"][o][k] == A["hs"][o]["gold"] for o in common], float)
            cb = np.array([Bc["hs"][o][k] == Bc["hs"][o]["gold"] for o in common], float)
            idx = rng.integers(0, len(common), (B, len(common)))
            d = 100 * (ca[idx].mean(1) - cb[idx].mean(1))
            out.append(dict(comparison=f"{a} - {b}", metric=metric, units="percentage points", n_units=len(common),
                            resampled="examples", estimate=100 * (ca.mean() - cb.mean()),
                            ci_low=float(np.percentile(d, 2.5)), ci_high=float(np.percentile(d, 97.5))))
    return out


def qualitative(R, root):
    base = R.get("fp16")
    cmp_ = [c for c in ["p1_s50", "p2_s50", "p3_s50", "p2_24", "q1_b3", "q2_b3", "q3_int3"] if R.get(c)]
    if base is None or not cmp_:
        return []
    docs = {d["order"]: d for d in data.hellaswag(config.load()["data"]["hellaswag_diag_n"])}
    right = lambda r: r["pred_norm"] == r["gold"]
    a, b = [], []
    for o in sorted(o for o in base["hs"] if o in docs):
        if not all(o in R[c]["hs"] for c in cmp_):
            continue
        br = right(base["hs"][o])
        others = [right(R[c]["hs"][o]) for c in cmp_]
        if br and not all(others) and len(a) < 6:
            a.append(o)
        if not br and any(others) and len(b) < 2:
            b.append(o)
    cases = []
    for kind, ids in (("fp16 right, some compressed wrong", a), ("fp16 wrong, some compressed right", b)):
        for o in ids:
            d = docs[o]
            case = {"type": kind, "order": o, "context": d["query"], "endings": d["choices"], "gold": d["gold"], "conditions": {}}
            for c in ["fp16"] + cmp_:
                r = R[c]["hs"][o]
                case["conditions"][c] = {"loglik": r["loglik"], "loglik_per_char": [l / n for l, n in zip(r["loglik"], r["char_len"])],
                                         "pred_norm": r["pred_norm"], "pred": r["pred"]}
            cases.append(case)
    return cases


# ---------------------------------------------------------------- figures
def figures(R, root, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir.mkdir(parents=True, exist_ok=True)
    made = []
    base = R.get("fp16")
    metrics = [("wikitext2", "WikiText-2 test PPL (N=50,000)", True), ("c4_validation", "C4 validation PPL (N=50,000)", True),
               ("hellaswag_diag", "HellaSwag acc_norm (first 512 IDs)", False)]

    def val(r, k):
        m = r["metrics"].get(k)
        return None if m is None else (m["ppl"] if "ppl" in m else 100 * m["acc_norm"])

    # 1) pruning: quality vs sparsity
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (k, title, logy) in zip(axs, metrics):
        for meth, conds in (("p1", ["p1_s25", "p1_s50", "p1_s75"]), ("p2", ["p2_s25", "p2_s50", "p2_s75"]), ("p3", ["p3_s50", "p3_s75"])):
            pts = [(R[c]["res"]["storage"]["achieved_sparsity"], val(R[c], k)) for c in conds if R.get(c)]
            if base:
                pts = [(0.0, val(base, k))] + pts
            if pts:
                ax.plot(*zip(*pts), "o-", color=COLOR[meth], label=LABEL[meth])
        if R.get("p2_24"):
            ax.plot([0.5], [val(R["p2_24"], k)], "s", color=COLOR["p2_24"], ms=8, label=LABEL["p2_24"])
        if base:
            ax.axhline(val(base, k), color=COLOR["fp16"], ls=":", lw=1, label="FP16")
        ax.set_xlabel("global eligible-weight sparsity")
        ax.set_ylabel("perplexity" if logy else "acc_norm (%)")
        if logy:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figdir / "pruning_quality_vs_sparsity.png", dpi=150); plt.close(fig)
    made.append("pruning_quality_vs_sparsity.png")

    # 2) quantization: quality vs packed bytes
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (k, title, logy) in zip(axs, metrics):
        for meth, conds in (("q1", ["q1_b8", "q1_b4", "q1_b3"]), ("q2", ["q2_b8", "q2_b4", "q2_b3"]), ("q3", ["q3_int4", "q3_int3"])):
            pts = sorted((R[c]["res"]["storage"]["packed_total_bytes"] / 1e9, val(R[c], k)) for c in conds if R.get(c))
            if pts:
                ax.plot(*zip(*pts), "o-" if meth != "q3" else "D", color=COLOR[meth], label=LABEL[meth], ms=7)
        if base:
            ax.plot([base["res"]["storage"]["dense_fp16_total_bytes"] / 1e9], [val(base, k)], "*", color=COLOR["fp16"], ms=12, label="FP16 dense")
        ax.set_xlabel("packed model size incl. metadata (GB)")
        ax.set_ylabel("perplexity" if logy else "acc_norm (%)")
        if logy:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figdir / "quant_quality_vs_bytes.png", dpi=150); plt.close(fig)
    made.append("quant_quality_vs_bytes.png")

    # 3) P3 sensitivity + allocations
    sel_f = root / "p3_dev" / "selection.json"
    if sel_f.exists() and R.get("p2_s50") and R.get("p2_s75"):
        sel = read_json(sel_f)
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
        for S, ls in ((0.5, "-"), (0.75, "--")):
            ex = R[f"p2_s{int(S * 100)}"]["extra"]["dense_path"]
            L = np.arange(len(ex))
            axs[0].plot(L, [b["isolated_block_rel_err"][str(S)] for b in ex], "o" + ls, ms=3, label=f"isolated block error, Wanda {int(S * 100)}%")
            if S == 0.5:
                for M in sorted(ex[0]["owl_ratio"], key=float):
                    axs[1].plot(L, [100 * b["owl_ratio"][M] for b in ex], "o-", ms=3, label=f"OWL outlier ratio, M={M}")
            s = sel[str(S)]
            axs[2].bar(L + (-0.2 if S == 0.5 else 0.2), s["block_sparsity"], width=0.4,
                       label=f"target {int(S * 100)}%: {s['measure']}, λ={s['lambda']}")
            axs[2].axhline(S, color="k", lw=0.8, ls=ls)
        axs[0].set_yscale("log"); axs[0].set_ylabel("rel. block-output error (calibration)")
        axs[1].set_ylabel("outlier ratio (%)")
        axs[2].set_ylabel("allocated sparsity s_l"); axs[2].set_ylim(0, 1)
        from matplotlib.ticker import MaxNLocator
        for ax in axs:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        for ax, t in zip(axs, ["P3 probe: one block pruned at a time", "P3 probe: OWL outlier ratio (dense model)", "P3 selected block sparsities"]):
            ax.set_xlabel("Transformer block"); ax.set_title(t, fontsize=10); ax.grid(alpha=0.3); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(figdir / "p3_sensitivity_and_allocation.png", dpi=150); plt.close(fig)
        made.append("p3_sensitivity_and_allocation.png")

    # 4) Q3 sensitivity heatmaps + bit maps
    sens_f, qsel_f = root / "q3_dev" / "sensitivity.json", root / "q3_dev" / "selection.json"
    if sens_f.exists() and qsel_f.exists():
        sens, qsel = read_json(sens_f), read_json(qsel_f)
        L = 1 + max(int(r["unit"].split(".")[0]) for r in sens["fisher_trace"])
        fig, axs = plt.subplots(1, 4, figsize=(17, 4.2))
        for ax, (m, t) in zip(axs[:2], [("fisher_trace", "log10 Fisher-weighted damage at 3 bits"), ("output_error", "log10 rel. output error at 3 bits")]):
            M = np.full((L, 7), np.nan)
            for r in sens[m]:
                l, p = r["unit"].split(".")
                M[int(l), PROJS.index(p)] = math.log10(max(r["3"], 1e-30))
            im = ax.imshow(M.T, aspect="auto", cmap="viridis")
            fig.colorbar(im, ax=ax)
            ax.set_title(t, fontsize=9)
        for ax, bname in zip(axs[2:], ["q3_int4", "q3_int3"]):
            if bname not in qsel:
                continue
            from matplotlib.colors import BoundaryNorm, ListedColormap
            M = np.zeros((L, 7))
            for u, b in qsel[bname]["bits"].items():
                l, p = u.split(".")
                M[int(l), PROJS.index(p)] = [2, 3, 4, 8].index(b)
            cm = ListedColormap(["#2b0b3f", "#3b8bc2", "#7ccf6b", "#f7e04b"])
            im = ax.imshow(M.T, aspect="auto", cmap=cm, norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4))
            cb = fig.colorbar(im, ax=ax, ticks=[0, 1, 2, 3])
            cb.ax.set_yticklabels(["2 bit", "3 bit", "4 bit", "8 bit"])
            ax.set_title(f"{bname} bits ({qsel[bname]['measure']}; {qsel[bname]['used_eligible_bytes'] / 1e6:.1f}"
                         f" / {qsel[bname]['budget_eligible_bytes'] / 1e6:.1f} MB)", fontsize=9)
        for ax in axs:
            ax.set_yticks(range(7)); ax.set_yticklabels(PROJS, fontsize=7); ax.set_xlabel("Transformer block")
        fig.tight_layout(); fig.savefig(figdir / "q3_sensitivity_and_bits.png", dpi=150); plt.close(fig)
        made.append("q3_sensitivity_and_bits.png")

    # 5) calibration criterion vs held-out quality
    cs = [c for c in ALL if R.get(c) and "wikitext2" in R[c]["metrics"]]
    if cs:
        fig, axs = plt.subplots(1, 3, figsize=(14, 4))
        for ax, (xk, yk, xl, yl) in zip(axs, [("calibration", "wikitext2", "calibration NLL (128 C4-train seqs)", "WikiText-2 NLL"),
                                              ("development", "c4_validation", "development NLL (32 C4-train seqs)", "C4 validation NLL"),
                                              ("development", "hellaswag_diag", "development NLL", "HellaSwag acc_norm (512, %)")]):
            MK = {"fp16": "*", "p1": "o", "p2": "o", "p3": "o", "p2_24": "s", "q1": "D", "q2": "D", "q3": "D"}
            seen = set()
            for c in cs:
                x = R[c]["metrics"][xk]["mean_nll"]
                y = R[c]["metrics"][yk]["mean_nll"] if "nll" in yl.lower() else 100 * R[c]["metrics"][yk]["acc_norm"]
                mth = method(c)
                ax.plot(x, y, MK[mth], color=COLOR.get(mth, "k"), ms=6, alpha=0.85,
                        label=None if mth in seen else LABEL[mth])
                seen.add(mth)
            ax.set_xscale("log")
            if "nll" in yl.lower():
                ax.set_yscale("log")
            ax.set_xlabel(xl + " (log)"); ax.set_ylabel(yl); ax.grid(alpha=0.3, which="both")
        axs[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(figdir / "calibration_vs_heldout.png", dpi=150); plt.close(fig)
        made.append("calibration_vs_heldout.png")

    # 6) per-projection isolated output errors (mean over blocks)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    groups = [(axs[0], [("p1_s25", "P1 25%"), ("p2_s25", "P2 25%"), ("p1_s50", "P1 50%"), ("p2_s50", "P2 50%"), ("p1_s75", "P1 75%"), ("p2_s75", "P2 75%")]),
              (axs[1], [("q1_b8", "Q1 INT8"), ("q2_b8", "Q2 INT8"), ("q1_b4", "Q1 INT4"), ("q2_b4", "Q2 INT4"), ("q1_b3", "Q1 INT3"), ("q2_b3", "Q2 INT3")])]
    for ax, conds in groups:
        conds = [(c, l) for c, l in conds if R.get(c)]
        w = 0.8 / max(1, len(conds))
        for j, (c, l) in enumerate(conds):
            e = [np.mean([r["rel_out_err"] for r in R[c]["diag"]["proj"] if r["proj"] == p]) for p in PROJS]
            ax.bar(np.arange(7) + (j - len(conds) / 2 + 0.5) * w, e, width=w, label=l, alpha=0.6 if c[1] == "1" else 1.0)
        ax.set_xticks(range(7)); ax.set_xticklabels(PROJS, fontsize=8); ax.set_yscale("log")
        ax.set_ylabel("mean rel. output error on calibration inputs"); ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=7, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    axs[0].set_title("pruning: isolated per-projection error", fontsize=10); axs[1].set_title("quantization: isolated per-projection error", fontsize=10)
    fig.tight_layout(); fig.savefig(figdir / "per_projection_errors.png", dpi=150); plt.close(fig)
    made.append("per_projection_errors.png")

    # 7) cumulative block error along depth
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in ["p1_s50", "p2_s50", "p3_s50", "p2_24", "q1_b3", "q2_b3", "q3_int3"]:
        if R.get(c):
            ax.plot([b["block_rel_err"] for b in R[c]["diag"]["block"]], label=c, color=COLOR[method(c)],
                    ls="-" if c[0] == "p" else "--")
    ax.set_yscale("log"); ax.set_xlabel("Transformer block"); ax.set_ylabel("rel. block-output error vs FP16 (compressed path)")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(figdir / "block_error_depth.png", dpi=150); plt.close(fig)
    made.append("block_error_depth.png")

    # 8) magnitude vs Wanda mask overlap
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in ["p2_s25", "p2_s50", "p2_s75"]:
        if R.get(c):
            ex = R[c]["extra"]["dense_path"]
            ov = [sum(b["overlap"][p]["pruned_both"] for b in ex) / sum(b["overlap"][p]["pruned_wanda"] for b in ex) for p in PROJS]
            ax.plot(range(7), ov, "o-", label=f"sparsity {c[-2:]}%")
    ax.set_xticks(range(7)); ax.set_xticklabels(PROJS, fontsize=8); ax.set_ylim(0, 1)
    ax.set_ylabel("fraction of Wanda-pruned weights\nalso pruned by magnitude"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(figdir / "mask_overlap.png", dpi=150); plt.close(fig)
    made.append("mask_overlap.png")
    return made


def spearman(a, b):
    from scipy.stats import spearmanr

    r = spearmanr(a, b)
    return float(r.statistic if hasattr(r, "statistic") else r.correlation)


def main():
    cfg = config.load()
    root = config.results_root()
    out = root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    figdir = FIGURES / ("task1_dryrun" if cfg["is_dry_run"] else "task1")
    R = {c: _load(root, c) for c in ALL}
    R = {c: v for c, v in R.items() if v is not None}
    rows = condition_rows(R)
    _w(out / "conditions.csv", rows)
    bs = bootstrap(R, cfg["eval"]["bootstrap_resamples"], cfg["seed"])
    _w(out / "bootstrap.csv", bs)
    _w(out / "per_projection_errors.csv", [dict(condition=c, **r) for c in R for r in R[c]["diag"]["proj"]])
    _w(out / "block_errors.csv", [dict(condition=c, **r) for c in R for r in R[c]["diag"]["block"]])
    for t in ("p3", "q3"):
        f = root / f"{t}_dev" / "candidates.jsonl"
        if f.exists():
            cand = read_jsonl(f)
            _w(out / f"{t}_candidates.csv", [{k: (v["mean_nll"] if k == "development" else v) for k, v in r.items()
                                              if k not in ("bits", "score", "block_sparsity")} for r in cand])
    qual = qualitative(R, root)
    write_json(out / "qualitative.json", qual)
    made = figures(R, root, figdir)

    # ---------------- summary.md
    L = ["# Task 1 summary (generated by `python -m pa4.task1.pipeline aggregate`)", ""]
    L.append("## Quality (paired against FP16: identical windows / examples)")
    L.append("| condition | sparsity | bits (nominal / eff.) | storage MB | WT2 PPL | C4 PPL | HS512 acc / norm | HS2000 acc / norm | Δ WT2 PPL | Δ HS norm (pp) | calib NLL | dev NLL |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        L.append(f"| {r['condition']} | {_fmt(r['achieved_sparsity'], 4)} | {_fmt(r['nominal_bits'], 2)} / {_fmt(r.get('effective_bits_incl_metadata'), 3)} | "
                 f"{_fmt(r['reported_storage_MB'], 1)} | {_fmt(r.get('wt2_ppl'))} | {_fmt(r.get('c4_ppl'))} | "
                 f"{_fmt(r.get('hs512_acc'), 4)} / {_fmt(r.get('hs512_acc_norm'), 4)} | {_fmt(r.get('hs2000_acc'), 4)} / {_fmt(r.get('hs2000_acc_norm'), 4)} | "
                 f"{_fmt(r.get('wt2_dppl_vs_fp16'))} | {_fmt(r.get('hs2000_dacc_norm_pp', r.get('hs512_dacc_norm_pp')), 2)} | {_fmt(r['calib_nll'], 4)} | {_fmt(r['dev_nll'], 4)} |")
    if R.get("fp16"):
        m = R["fp16"]["metrics"]
        L.append("")
        L.append(f"Scored tokens: WikiText-2 N={m['wikitext2']['N']} ({m['wikitext2']['windows']} windows), "
                 f"C4 validation N={m['c4_validation']['N']} ({m['c4_validation']['windows']} windows). "
                 "Storage MB = sparse bitmap format (pruning), packed incl. metadata (quantization), dense FP16 (FP16); all include the FP16 non-eligible parameters (tied embedding counted once).")
    L += ["", "## Paired 95% bootstrap intervals", "| comparison | metric | n | estimate | 95% CI |", "|---|---|---|---|---|"]
    for b in bs:
        L.append(f"| {b['comparison']} | {b['metric']} ({b['units']}) | {b['n_units']} {b['resampled']} | {b['estimate']:+.3f} | [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}] |")
    L += ["", "## Resources (dense FP16 execution for every condition; no sparse / low-bit kernels)",
          "| condition | dense FP16 MB | sparse-bitmap MB | packed MB | compression s | compression peak GB | prefill 512 ms | prefill 2048 ms | decode 64 ms | peak prefill-2048 GB |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['condition']} | {_fmt(r['dense_fp16_MB'], 1)} | {_fmt(r['sparse_bitmap_MB'], 1)} | {_fmt(r.get('packed_MB'), 1)} | "
                 f"{_fmt(r['compression_s'], 1)} | {_fmt(r['compression_peak_GB'], 2)} | {_fmt(r.get('prefill_512_ms'), 1)} ± {_fmt(r.get('prefill_512_std_ms'), 1)} | "
                 f"{_fmt(r.get('prefill_2048_ms'), 1)} ± {_fmt(r.get('prefill_2048_std_ms'), 1)} | {_fmt(r.get('decode_64_ms'), 1)} ± {_fmt(r.get('decode_64_std_ms'), 1)} | {_fmt(r.get('peak_prefill2048_GB'), 2)} |")
    # selection effort and sensitivity-allocation relations
    L += ["", "## Selection effort and sensitivity checks"]
    for t in ("p3", "q3"):
        f = root / f"{t}_dev" / "candidates.jsonl"
        if f.exists():
            cand = read_jsonl(f)
            L.append(f"- {t.upper()}: {len(cand)} development-set candidates, {sum(c['seconds'] for c in cand) / 60:.1f} GPU-min "
                     f"(see summary/{t}_candidates.csv); selection: `{t}_dev/selection.json`.")
    if (root / "p3_dev" / "selection.json").exists() and R.get("p2_s50"):
        sel = read_json(root / "p3_dev" / "selection.json")
        for S in ("0.5", "0.75"):
            ex = R.get(f"p2_s{int(float(S) * 100)}")
            if ex and S in sel:
                iso = [b["isolated_block_rel_err"][S] for b in ex["extra"]["dense_path"]]
                L.append(f"- P3 {S}: selected {sel[S]['measure']} λ={sel[S]['lambda']}; Spearman(block sparsity, isolated block error) = "
                         f"{spearman(sel[S]['block_sparsity'], iso):+.3f}; sparsity range [{min(sel[S]['block_sparsity']):.3f}, {max(sel[S]['block_sparsity']):.3f}].")
        ex = R["p2_s50"]["extra"]["dense_path"]
        iso = [b["isolated_block_rel_err"]["0.5"] for b in ex]
        for M in ex[0]["owl_ratio"]:
            L.append(f"- Spearman(OWL outlier ratio M={M}, isolated Wanda-50% block error) = {spearman([b['owl_ratio'][M] for b in ex], iso):+.3f}")
    if R.get("fp16") and "latency" in R["fp16"]["res"]:
        L += ["", "## Theoretical vs measured savings (relative to FP16)", "| condition | storage ratio | prefill-2048 time ratio | decode time ratio | peak-memory ratio |", "|---|---|---|---|---|"]
        b0 = next(r for r in rows if r["condition"] == "fp16")
        for r in rows:
            if r["condition"] == "fp16" or "prefill_2048_ms" not in r:
                continue
            q = lambda k: _fmt(r[k] / b0[k], 3) if r.get(k) is not None and b0.get(k) else "—"
            L.append(f"| {r['condition']} | {q('reported_storage_MB')} | {q('prefill_2048_ms')} | {q('decode_64_ms')} | {q('peak_prefill2048_GB')} |")
    # matched-budget checks
    L += ["", "## Matched-budget checks"]
    for S, p2, p3 in (("0.5", "p2_s50", "p3_s50"), ("0.75", "p2_s75", "p3_s75")):
        if R.get(p2) and R.get(p3):
            z2 = R[p2]["res"]["storage"]["eligible_weights"] - R[p2]["res"]["storage"]["eligible_nonzeros"]
            z3 = R[p3]["res"]["storage"]["eligible_weights"] - R[p3]["res"]["storage"]["eligible_nonzeros"]
            z1 = (R[f"p1_s{p2[-2:]}"]["res"]["storage"]["eligible_weights"] - R[f"p1_s{p2[-2:]}"]["res"]["storage"]["eligible_nonzeros"]) if R.get(f"p1_s{p2[-2:]}") else None
            bl = R[p3]["extra"]["selection"]["block_sparsity"]
            L.append(f"- sparsity {S}: zeroed eligible weights P1 {z1}, P2 {z2}, P3 {z3} (target {R[p3]['extra']['target_zeros']}); "
                     f"P3 block sparsities in [{min(bl):.4f}, {max(bl):.4f}] (bounds 0.10-0.85); excluded parameters never pruned.")
    for q3, q2 in (("q3_int4", "q2_b4"), ("q3_int3", "q2_b3")):
        if R.get(q3) and R.get(q2):
            a, b = R[q3]["res"]["storage"], R[q2]["res"]["storage"]
            L.append(f"- {q3}: total packed {a['packed_total_bytes']:,} B (eligible {a['packed_eligible_bytes']:,} incl. metadata "
                     f"{a['packed_metadata_bytes']:,}) <= {q2} {b['packed_total_bytes']:,} B: {a['packed_total_bytes'] <= b['packed_total_bytes']}; "
                     f"bit histogram (weights) {a['bit_histogram']}.")
    # does a calibration/development improvement carry over?
    L += ["", "## Development-set criterion vs held-out outcome (adaptive minus uniform, same budget)",
          "| comparison | Δ dev NLL | Δ calib NLL | Δ WT2 NLL | Δ C4 NLL | Δ HS acc_norm (pp) |", "|---|---|---|---|---|---|"]
    for a, b in PAIRS:
        if R.get(a) and R.get(b):
            ma, mb = R[a]["metrics"], R[b]["metrics"]
            hk = "hellaswag_full" if "hellaswag_full" in ma and "hellaswag_full" in mb else "hellaswag_diag"
            L.append(f"| {a} - {b} | {ma['development']['mean_nll'] - mb['development']['mean_nll']:+.4f} | "
                     f"{ma['calibration']['mean_nll'] - mb['calibration']['mean_nll']:+.4f} | {ma['wikitext2']['mean_nll'] - mb['wikitext2']['mean_nll']:+.4f} | "
                     f"{ma['c4_validation']['mean_nll'] - mb['c4_validation']['mean_nll']:+.4f} | {100 * (ma[hk]['acc_norm'] - mb[hk]['acc_norm']):+.2f} ({hk[10:]}) |")
    # theoretical (arithmetic / bytes) vs measured
    if R.get("fp16") and "latency" in R["fp16"]["res"]:
        L += ["", "## Theoretical reductions if sparse / low-bit kernels existed (not measured; every model above runs dense FP16)",
              "| condition | eligible MACs kept (unstructured sparse kernel) | eligible weight bytes / FP16 | measured prefill-2048 time / FP16 |", "|---|---|---|---|"]
        f0 = R["fp16"]["res"]["latency"]["prefill_2048"]["mean_ms"]
        for c in ALL[1:]:
            if not R.get(c) or "latency" not in R[c]["res"]:
                continue
            st = R[c]["res"]["storage"]
            macs = st["eligible_nonzeros"] / st["eligible_weights"] if c[0] == "p" else 1.0
            wb = (st["sparse_bitmap_eligible_bytes"] if c[0] == "p" else st["packed_eligible_bytes"]) / st["dense_fp16_eligible_bytes"]
            L.append(f"| {c} | {macs:.3f} | {wb:.3f} | {R[c]['res']['latency']['prefill_2048']['mean_ms'] / f0:.3f} |")
    L += ["", "## Figures"] + [f"- figures/{figdir.name}/{m}" for m in made]
    L += ["", f"Qualitative HellaSwag cases: summary/qualitative.json ({len(qual)} cases; selection rule in pa4/task1/aggregate.py docstring)."]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
