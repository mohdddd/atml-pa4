"""Task 2 summary tables and figures, built only from saved result files under results/task2*/.

    python -m pa4.task2.aggregate [a b c]

Writes results/<root>/summary/{summary_ab.md, summary_c.md, *.csv} and figures/<root>/*.png.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pa4.common.paths import FIGURES
from pa4.common.runlog import read_json, read_jsonl, write_json
from pa4.task2 import config

# validated categorical palette (fixed order; colour follows the entity, never its rank)
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "lines.linewidth": 2, "lines.markersize": 5, "savefig.dpi": 160})
    return plt


def _logx(a, ticks):
    a.set_xscale("log")
    a.set_xticks(list(ticks), [str(int(t)) for t in ticks])
    a.minorticks_off()


def md_table(df: pd.DataFrame, floatfmt="{:.4g}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("" if math.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def boot_ci(diff: np.ndarray, n: int, seed: int) -> tuple:
    """Paired percentile bootstrap over prompts: resample prompt indices, mean of per-prompt differences."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    m = diff[idx].mean(1)
    return float(diff.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ============================================================================= Part A
A_METHODS = ["dense", "tiled_autograd", "tiled_recompute", "sdpa_default", "sdpa_efficient", "sdpa_math"]
A_COL = {"dense": PAL[0], "tiled_autograd": PAL[1], "tiled_recompute": PAL[2], "sdpa": PAL[3], "sdpa_default": PAL[3],
         "sdpa_efficient": PAL[4], "sdpa_math": PAL[6]}
A_MK = {"dense": "o", "tiled_autograd": "s", "tiled_recompute": "^", "sdpa": "D", "sdpa_default": "D", "sdpa_efficient": "v", "sdpa_math": "P"}


def agg_a(root: Path, out: Path, figs: Path) -> list[str]:
    plt = _plt()
    d = root / "a"
    md = ["## Part A - exact attention operators", ""]
    cor = read_jsonl(d / "correctness.jsonl")
    rows = []
    for r in cor:
        row = {"dtype": r["dtype"], "L": r["L"], "method": r["method"], "status": r["status"], "reference": r.get("reference", "")}
        for k in ("out", "dq", "dk", "dv"):
            if k in r:
                row[f"{k}_max_abs"] = r[k]["max_abs"]
                row[f"{k}_rel_fro"] = r[k]["rel_fro"]
        row["sdpa_backend"] = r.get("backend", "")
        rows.append(row)
    cdf = pd.DataFrame(rows)
    cdf.to_csv(out / "a_correctness.csv", index=False)
    md += ["### A1-A3 output and gradient error vs the dense FP32 reference (B=2, H=4, d=64)",
           "Reference = dense FP32 on the same (dtype-rounded) inputs; `fwd` rows = forward-only reference "
           "(FP32 backward reference infeasible on the GPU). Errors = max |x - ref|; rel = ||x - ref||_F / ||ref||_F.", "",
           md_table(cdf[[c for c in ["dtype", "L", "method", "reference", "status", "out_max_abs", "out_rel_fro", "dq_max_abs",
                                      "dk_max_abs", "dv_max_abs", "sdpa_backend"] if c in cdf]]), ""]
    tiles = pd.DataFrame([{"dtype": t["dtype"], "L": t["L"], "block_q": t["block_q"], "block_k": t["block_k"], "backward": t["backward"],
                           "out_max_abs": t["out"]["max_abs"], "dq_max_abs": t["dq"]["max_abs"], "dk_max_abs": t["dk"]["max_abs"],
                           "dv_max_abs": t["dv"]["max_abs"], "score_tile_elements": t["max_intermediate_elements"]["score_tile"]}
                          for t in read_jsonl(d / "tiles.jsonl")])
    tiles.to_csv(out / "a_tiles.csv", index=False)
    md += ["### A2 tiled attention across tile sizes (block_q, block_k), dtypes and a length that is not a tile multiple", "",
           md_table(tiles.groupby(["dtype", "L", "backward"]).agg(tile_shapes=("block_q", "size"), out_max_abs_worst=("out_max_abs", "max"),
                                                                  grad_max_abs_worst=("dq_max_abs", "max")).reset_index()), "",
           "Largest intermediate of the tiled forward = one score tile per (batch, head): block_q x block_k elements "
           "(vs L x L for dense). The autograd backward stores every tile's intermediates (see memory table); the "
           "recompute backward keeps only O, the row log-sum-exp and the inputs. Neither is a fused FlashAttention kernel.", ""]
    cau = read_json(d / "causality.json")
    md += ["### A1 causality (keys/values at positions > t replaced by 10 x N(0,1))", "",
           md_table(pd.DataFrame(cau)[["dtype", "L", "t", "method", "max_abs_change_rows_le_t", "max_abs_change_rows_gt_t"]]), ""]
    e = read_json(d / "edge_cases.json")
    am = pd.DataFrame([{"dtype": x["dtype"], "method": x["method"], "status": x.get("status", "ok"),
                        "masked_rows_out_max_abs": x.get("masked_rows_output_max_abs"), "masked_rows_nan_frac": x.get("masked_rows_nan_fraction"),
                        "other_rows_max_abs": x.get("other_rows", {}).get("max_abs"), "grads_finite": x.get("grads_finite", "")}
                       for x in e["all_masked"]])
    ex = pd.DataFrame([{"dtype": x["dtype"], "scale": x["scale"], "method": x["method"], "status": x.get("status"),
                        "out_max_abs": x.get("out", {}).get("max_abs"), "nan_fraction": x.get("nan_fraction")} for x in e["extreme"]])
    md += [f"### A1 edge cases (L = {e['L']})", "", "All-masked rows (extra key-padding mask hides keys 0-15; dense/tiled define the output as 0):", "",
           md_table(am), "", "Extreme scores (Q and K multiplied by the scale; reference = FP64 dense on CPU):", "", md_table(ex), ""]
    bench = read_jsonl(d / "bench.jsonl")
    brow = []
    for r in bench:
        f, b = r.get("forward", {}), r.get("forward_backward", {})
        brow.append({"dtype": r["dtype"], "L": r["L"], "method": r["method"], "backend": r.get("backend_detected", ""),
                     "fwd_status": f.get("status", r["status"]), "fwd_ms_median": f.get("median_ms", np.nan), "fwd_ms_std": f.get("std_ms", np.nan),
                     "fwdbwd_status": b.get("status", r["status"]), "fwdbwd_ms_median": b.get("median_ms", np.nan), "fwdbwd_ms_std": b.get("std_ms", np.nan),
                     "fwd_peak_alloc_gb": f.get("peak_allocated_gb", np.nan), "fwd_peak_reserved_gb": f.get("peak_reserved_gb", np.nan),
                     "fwdbwd_peak_alloc_gb": b.get("peak_allocated_gb", np.nan), "fwdbwd_peak_reserved_gb": b.get("peak_reserved_gb", np.nan),
                     "reps": f.get("reps", np.nan)})
    bdf = pd.DataFrame(brow)
    bdf.to_csv(out / "a_bench.csv", index=False)
    md += ["### A3 latency and memory (CUDA-synchronised, warm-up then timed repetitions; ms; GB)", "",
           md_table(bdf[["dtype", "L", "method", "backend", "fwd_status", "fwd_ms_median", "fwdbwd_status", "fwdbwd_ms_median",
                         "fwd_peak_alloc_gb", "fwdbwd_peak_alloc_gb", "fwdbwd_peak_reserved_gb", "reps"]]), ""]
    bk = read_json(d / "backends.json")
    btab = []
    for x in bk:
        row = {"dtype": x["dtype"], "L": x["L"], "dispatched (default)": x["dispatched"]}
        for m, v in x["forced"].items():
            st = v["status"]
            row[m.replace("sdpa_", "forced ")] = "ok" if st == "ok" else ("unsupported" if st.startswith("unsupported") else st)
        btab.append(row)
    md += ["### A3 SDPA backend table (dispatched backend from the profiler; forced backends)", "", md_table(pd.DataFrame(btab)), "",
           "Unsupported / OOM / skipped conditions are listed explicitly in the tables above (status columns).", ""]
    # ---- figures
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
    for i, dt in enumerate(["float16", "float32"]):
        for m in ["dense", "tiled_autograd", "tiled_recompute", "sdpa"]:
            if dt == "float32" and m == "dense":
                continue  # dense FP32 is the reference itself
            s = cdf[(cdf.dtype == dt) & (cdf.method == m) & (cdf.status == "ok")].sort_values("L")
            if len(s):
                ax[i].plot(s.L, s.out_max_abs, marker=A_MK[m], color=A_COL[m], label=f"{m} output")
                if "dq_max_abs" in s:
                    s2 = s.dropna(subset=["dq_max_abs"])
                    ax[i].plot(s2.L, s2[["dq_max_abs", "dk_max_abs", "dv_max_abs"]].max(1), marker=A_MK[m], color=A_COL[m], ls="--",
                               alpha=0.8, label=f"{m} grad (max of dQ,dK,dV)")
        ax[i].set(yscale="log", title=f"{dt} inputs" + (" (dense FP32 = reference)" if dt == "float32" else ""),
                  xlabel="sequence length L", ylabel="max |error| vs dense FP32")
        _logx(ax[i], sorted(cdf.L.unique()))
        miss = cdf[(cdf.dtype == dt) & (cdf.status != "ok")]
        note = "; ".join(f"{r.method} L={r.L}: {r.status}" for r in miss.itertuples())
        nogr = sorted(cdf[(cdf.dtype == dt) & (cdf.reference == "fwd")].L.unique())
        if nogr:
            note += ("; " if note else "") + f"no gradient reference at L={','.join(map(str, nogr))} (outputs only)"
        if note:
            ax[i].text(0.0, -0.3, note, transform=ax[i].transAxes, fontsize=6, color=INK2, va="top", wrap=True)
    h, l = ax[0].get_legend_handles_labels()
    ax[1].legend(h, l, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.set_size_inches(9.5, 3.9)
    fig.tight_layout()
    fig.savefig(figs / "a_error_vs_length.png")
    plt.close(fig)
    for key, ylab, fname in (("ms_median", "median latency (ms)", "a_latency_vs_length.png"),
                             ("peak_alloc_gb", "peak allocated GPU memory (GB)", "a_memory_vs_length.png")):
        fig, ax = plt.subplots(2, 2, figsize=(9, 6.2), sharex=True)
        for j, dt in enumerate(["float16", "float32"]):
            for i, ph in enumerate(["fwd", "fwdbwd"]):
                a = ax[i, j]
                for m in A_METHODS:
                    s = bdf[(bdf.dtype == dt) & (bdf.method == m)].sort_values("L")
                    s = s[s[f"{ph}_status"] == "ok"]
                    if len(s):
                        a.plot(s.L, s[f"{ph}_{key}"], marker=A_MK[m], color=A_COL[m], label=m)
                fails = bdf[(bdf.dtype == dt) & (bdf[f"{ph}_status"].isin(["oom", "skipped_infeasible"])) & bdf.method.isin(A_METHODS)]
                if len(fails):
                    a.text(0.98, 0.02, "not shown: " + "; ".join(f"{r['method']} L={r.L} {r[f'{ph}_status']}" for _, r in fails.iterrows()),
                           transform=a.transAxes, fontsize=6, color=INK2, ha="right", va="bottom")
                a.set(yscale="log", title=f"{dt} - {'forward only' if ph == 'fwd' else 'forward + backward'}", ylabel=ylab)
                _logx(a, sorted(bdf.L.unique()))
                if i == 1:
                    a.set_xlabel("sequence length L (B=2, H=4, d=64)")
        ax[0, 1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.tight_layout()
        fig.savefig(figs / fname)
        plt.close(fig)
    md += ["Figures: `a_error_vs_length.png`, `a_latency_vs_length.png`, `a_memory_vs_length.png`.", ""]
    return md


# ============================================================================= Part B
MECH_COL = {"dense": PAL[0], "sliding": PAL[1], "local_dilated": PAL[2], "linear": PAL[3], "delta": PAL[4]}
BINS = [(0, 32), (32, 64), (64, 128), (128, 256)]


def load_b(root: Path):
    runs = []
    for p in sorted((root / "b").glob("*/seed*/metrics.json")):
        m = read_json(p)
        r = read_json(p.parent / "resources.json")
        m["resources"] = r
        m["curve"] = read_jsonl(p.parent / "curve.jsonl")
        m["dir"] = p.parent
        runs.append(m)
    return runs


def bin_table(pq: pd.DataFrame) -> dict:
    """Accuracy per (eval K, distance bin) pooling the near, far and mixed test sets of that K."""
    out = {}
    for K in (4, 8, 16):
        s = pq[pq.K == K]
        for lo, hi in BINS:
            b = s[(s.distance >= lo) & (s.distance < hi)]
            out[(K, f"[{lo},{hi})")] = (float(b.correct.mean()) if len(b) else np.nan, len(b))
    return out


def agg_b(root: Path, out: Path, figs: Path, cfg: dict) -> list[str]:
    plt = _plt()
    runs = load_b(root)
    md = ["## Part B - multi-query associative recall (MQAR)", ""]
    if not runs:
        return md + ["(no runs yet)", ""]
    theory = read_json(root / "b" / "theory.json")
    dc = read_json(root / "b" / "data_check.json")
    md += [f"Data check: supplied generator self-check `{dc['generator_selfcheck']['stdout_tail'][-1]}`; validator exit "
           f"{dc['validate_assets']['returncode']}; checksums ok = {all(v['ok'] for v in dc['checksums'].values())}; "
           f"test/dev sequence overlap = {dc['test_dev_sequence_overlap']}. Training-stream/test overlap per run in `b_runs.csv`.",
           f"Receptive field of a two-layer W = 64 window model: 2(W - 1) = {theory['receptive_field_two_layer_window']} positions; "
           "far-regime queries (distance >= 128) are outside it by construction (an architectural access limit, not a training failure).",
           "Chance: label space 1/64 = 0.0156; random choice among the K values present 1/K = 0.25 / 0.125 / 0.0625 (K = 4 / 8 / 16).", ""]
    # ---- per-run table
    rows = []
    for m in runs:
        r = {"run": m["run"], "seed": m["seed"], "mechanism": m["mechanism"], "K_train": m["K_train"], "regime_train": m["regime_train"]}
        for cell, v in m["test"].items():
            r[f"test_{cell}_acc"] = v["acc"]
            r[f"test_{cell}_loss"] = v["loss"]
        for mask, cells in m["test_time_masks"].items():
            for cell, v in cells.items():
                r[f"{mask}_{cell}_acc"] = v["acc"]
        res = m["resources"]
        tr = [c for c in m["curve"] if c["kind"] == "train"]
        r.update(final_train_loss=float(np.mean([c["loss"] for c in tr[-10:]])), any_nonfinite_loss=not all(c["loss_finite"] for c in tr),
                 train_seconds=res["train_seconds"], ms_per_update=res["ms_per_update_mean"], params=res["trainable_params"],
                 peak_alloc_gb=res.get("peak_allocated_gb"), stream_test_overlap=res["stream_test_sequence_overlap"],
                 checkpoint_mb=res.get("checkpoint_mb"))
        rows.append(r)
    df = pd.DataFrame(rows).sort_values(["mechanism", "K_train", "regime_train", "seed"])
    df.to_csv(out / "b_runs.csv", index=False)
    order = list(cfg["part_b"]["runs"])
    summ = []
    for run in order:
        s = df[df.run == run]
        if not len(s):
            continue
        K = int(s.K_train.iloc[0])
        row = {"run": run, "mech": s.mechanism.iloc[0], "K": K, "train regime": s.regime_train.iloc[0], "seeds": len(s)}
        for reg in ("near", "far", "mixed"):
            v = s[f"test_K{K}_{reg}_acc"]
            row[f"{reg} acc"] = f"{v.mean():.3f} ± {v.std(ddof=0):.3f}"
        row["mixed loss"] = s[f"test_K{K}_mixed_loss"].mean()
        row["final train loss"] = s.final_train_loss.mean()
        row["ms/update"] = s.ms_per_update.mean()
        row["params"] = int(s.params.iloc[0])
        summ.append(row)
    sdf = pd.DataFrame(summ)
    sdf.to_csv(out / "b_summary.csv", index=False)
    md += ["### B1/B2/B3 test accuracy at the training K (mean ± sd over seeds, 1,024 sequences per cell, final update)", "",
           md_table(sdf), ""]
    # ---- accuracy by load (every model on every K)
    lrows = []
    for run in order:
        s = df[df.run == run]
        if not len(s):
            continue
        row = {"run": run}
        for K in (4, 8, 16):
            for reg in ("near", "far", "mixed"):
                row[f"K{K} {reg}"] = s[f"test_K{K}_{reg}_acc"].mean()
        lrows.append(row)
    ldf = pd.DataFrame(lrows)
    ldf.to_csv(out / "b_accuracy_by_load.csv", index=False)
    md += ["### Near / far / mixed accuracy by number of pairs K (every model evaluated on all 9 test cells; seed mean)",
           "A model evaluated at a K it was not trained on is out of distribution for its training load.", "", md_table(ldf, "{:.3f}"), ""]
    # ---- distance bins (per-query files)
    hm_rows, labels, trainedK = [], [], []
    bin_rec = []
    for run in order:
        sub = [m for m in runs if m["run"] == run]
        if not sub:
            continue
        variants = [("", "test_per_query.parquet")]
        if sub[0]["mechanism"] == "dense":
            variants += [(f" + test-time {k}", f"test_per_query_{k}.parquet") for k in cfg["part_b"]["test_time_masks"]]
        for suffix, fname in variants:
            pqs = [pd.read_parquet(m["dir"] / fname) for m in sub if (m["dir"] / fname).exists()]
            if not pqs:
                continue
            tabs = [bin_table(p) for p in pqs]
            vals = []
            for K in (4, 8, 16):
                for lo, hi in BINS:
                    key = (K, f"[{lo},{hi})")
                    a = np.nanmean([t[key][0] for t in tabs])
                    vals.append(a)
                    bin_rec.append({"model": run + suffix, "eval_K": K, "bin": key[1], "acc": a, "n_queries_per_seed": tabs[0][key][1],
                                    "seeds": len(tabs)})
            hm_rows.append(vals)
            labels.append(run + suffix)
            trainedK.append(sub[0]["K_train"])
    bdf = pd.DataFrame(bin_rec)
    bdf.to_csv(out / "b_distance_bins.csv", index=False)
    if hm_rows:
        piv = bdf.pivot_table(index="model", columns=["eval_K", "bin"], values="acc", sort=False)
        piv.columns = [f"K{k} {b}" for k, b in piv.columns]
        md += ["### Accuracy by distance bin and load (pooled near + far + mixed test sets of each K; seed mean)", "",
               md_table(piv.reset_index(), "{:.3f}"), ""]
        H = np.array(hm_rows)
        fig, ax = plt.subplots(figsize=(10, 0.36 * len(labels) + 1.6))
        im = ax.imshow(H, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(H.shape[0]):
            for j in range(H.shape[1]):
                if not np.isnan(H[i, j]):
                    ax.text(j, i, f"{H[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if H[i, j] > 0.6 else INK)
            k = (4, 8, 16).index(trainedK[i])
            ax.add_patch(plt.Rectangle((4 * k - 0.5, i - 0.5), 4, 1, fill=False, ec=PAL[1], lw=1.6))
        ax.set_xticks(range(12), [f"{b[0]}-{b[1] - 1}" for _ in range(3) for b in BINS], fontsize=7, rotation=45)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        for k in range(1, 3):
            ax.axvline(4 * k - 0.5, color="white", lw=3)
        for k, K in enumerate((4, 8, 16)):
            ax.text(4 * k + 1.5, -0.62, f"evaluated at K = {K}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.grid(False)
        ax.set_xlabel("source-query distance bin (tokens)")
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
        cb.set_label("accuracy")
        ax.set_title("MQAR accuracy by distance and load (orange box = K the model was trained at)", fontsize=9, pad=22)
        fig.tight_layout()
        fig.savefig(figs / "b_distance_load_heatmap.png")
        plt.close(fig)
    # ---- train-time vs test-time mask controls
    crow = []
    for K in (4, 8, 16):
        cand = [(f"dense_K{K}_mixed", "", "dense, trained mixed, no mask"),
                (f"dense_K{K}_mixed", "window64", "dense, trained mixed, W=64 mask at test only"),
                (f"dense_K{K}_mixed", "topk64", "dense, trained mixed, top-64 at test only"),
                (f"sw_K{K}_near", "", "W=64 window, trained near"),
                (f"sw_K{K}_mixed", "", "W=64 window, trained mixed"),
                (f"dense_K{K}_near", "", "dense, trained near"),
                (f"dense_K{K}_near", "window64", "dense, trained near, W=64 mask at test only")]
        for run, mask, desc in cand:
            s = df[df.run == run]
            if not len(s):
                continue
            pre = f"{mask}_" if mask else "test_"
            row = {"K": K, "model": desc, "run": run}
            for reg in ("near", "far", "mixed"):
                col = f"{pre}K{K}_{reg}_acc"
                row[reg] = s[col].mean() if col in s else np.nan
            crow.append(row)
    cdf = pd.DataFrame(crow)
    cdf.to_csv(out / "b_mask_controls.csv", index=False)
    md += ["### Train-time vs test-time mask controls (accuracy at K, seed mean)", "", md_table(cdf, "{:.3f}"), ""]
    # ---- B3 (reported intervention + retained earlier design)
    for key, title in (("b3", "B3 intervention (reported)"), ("b3_retained", "Retained earlier intervention design")):
        b3 = cfg["part_b"].get(key)
        if not b3:
            continue
        s3, sc = df[df.run == b3["name"]], df[df.run == b3["comparator"]]
        if not (len(s3) and len(sc)):
            md += [f"### {title}: {b3['name']} (not run yet)", ""]
            continue
        rr = []
        for seed in sorted(set(s3.seed) & set(sc.seed)):
            a_, b_ = s3[s3.seed == seed].iloc[0], sc[sc.seed == seed].iloc[0]
            rr.append({"seed": str(int(seed)), **{f"{reg} {b3['name']}": a_[f"test_K16_{reg}_acc"] for reg in ("near", "far", "mixed")},
                       **{f"{reg} {b3['comparator']}": b_[f"test_K16_{reg}_acc"] for reg in ("near", "far", "mixed")},
                       "mixed diff": a_["test_K16_mixed_acc"] - b_["test_K16_mixed_acc"]})
        bt = pd.DataFrame(rr)
        bt.to_csv(out / f"{key}.csv", index=False)
        extra = f" Adjustment: {b3['state_adjustment']}." if "state_adjustment" in b3 else ""
        md += [f"### {title}: {b3['name']} vs {b3['comparator']} (K = 16, final-test sets, final update)", "",
               f"Description: {b3['description']}", "", f"Motivation: {b3['motivation']}", "",
               f"Prediction: {b3['prediction']}", "",
               f"Extra persistent state: {b3['extra_state']}.{extra} Attended positions / state dimensions: {b3['attended']}. "
               f"Extra parameters: {b3['extra_params']} ({int(s3.params.iloc[0])} vs {int(sc.params.iloc[0])}, "
               f"{100 * (s3.params.iloc[0] / sc.params.iloc[0] - 1):+.2f}%). Development-selection rule: {b3['dev_selection']}.", "",
               *( [f"Status: {b3['status']}", ""] if "status" in b3 else []), md_table(bt, "{:.3f}"), ""]
    # ---- theory vs measured resources
    rt = {r["mechanism"]: r for r in read_jsonl(root / "b" / "runtime.jsonl")} if (root / "b" / "runtime.jsonl").exists() else {}
    trow = []
    for mech, t in theory["per_mechanism"].items():
        base = mech if mech in MECH_COL else None
        s = df[df.mechanism == base] if base else df.iloc[0:0]
        trow.append({"mechanism": mech, "attended pairs / head (T=256)": t["pairs_per_head"],
                     "mean accessible positions / query (1 layer)": t["mean_positions_per_query"],
                     "state elements / layer": t.get("state", {}).get("elements", ""), "state bytes FP32 / layer": t.get("state_bytes_fp32_per_layer", ""),
                     "measured train ms/update (runs)": s.ms_per_update.mean() if len(s) else np.nan,
                     "measured train step ms (same GPU)": rt.get(base, {}).get("train_step", {}).get("median_ms", np.nan),
                     "measured inference fwd ms (same GPU)": rt.get(base, {}).get("inference_forward", {}).get("median_ms", np.nan),
                     "peak alloc GB (training)": s.peak_alloc_gb.mean() if len(s) else np.nan})
    tdf = pd.DataFrame(trow)
    tdf.to_csv(out / "b_resources.csv", index=False)
    md += ["### Theoretical vs measured cost (T = 256, B = 32 for measured; training uses dense boolean masks for the window / "
           "dilated patterns, so their measured cost is NOT that of a sparse kernel)", "", md_table(tdf), ""]
    if (root / "b" / "sweep.jsonl").exists():
        sw = pd.DataFrame(read_jsonl(root / "b" / "sweep.jsonl"))
        sw.to_csv(out / "b_sweep.csv", index=False)
        piv = sw.pivot_table(index="impl", columns="T", values="median_ms", sort=False)
        st = sw.pivot_table(index="impl", columns="T", values="status", aggfunc="first", sort=False)
        tab = piv.copy().astype(object)
        for c in tab.columns:
            tab[c] = [f"{v:.2f}" if s_ == "ok" else s_ for v, s_ in zip(piv[c], st[c])]
        tab = tab.reset_index()
        tab["note"] = [sw[sw.impl == i].note.iloc[0] for i in tab.impl]
        md += ["### Forward-only operator sweep (fixed random Q/K/V, B = 4, H = 4, d = 32, FP32; median ms)", "", md_table(tab), ""]
        fam = {"dense": PAL[0], "sliding": PAL[1], "localdil": PAL[2], "topk64": PAL[7], "linear": PAL[3], "delta": PAL[4]}
        ls = {"sdpa_causal": "-", "densemask_sdpa": "--", "blocked": "-", "structured": "-", "dense_scores": "-", "chunked": "-",
              "prefix_tensor": "--", "recurrent": ":", "parallel_trisolve": "-"}
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for impl in sw.impl.unique():
            s = sw[(sw.impl == impl) & (sw.status == "ok")].sort_values("T")
            f = impl.split("_")[0]
            style = next((v for k, v in ls.items() if impl.endswith(k)), "-")
            for a, col in ((ax[0], "median_ms"), (ax[1], "peak_allocated_above_inputs_gb")):
                if col in s and len(s):
                    a.plot(s["T"], s[col], color=fam.get(f, INK2), ls=style, marker="o", label=impl)
        for a, yl in ((ax[0], "forward time (ms, median)"), (ax[1], "peak allocated above inputs (GB)")):
            a.set(yscale="log", xlabel="sequence length T", ylabel=yl)
            _logx(a, sorted(sw["T"].unique()))
        ax[1].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax[0].set_title("missing points = OOM (see table)", fontsize=8, color=INK2)
        fig.tight_layout()
        fig.savefig(figs / "b_forward_sweep.png")
        plt.close(fig)
    # ---- learning curves
    fig, ax = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
    for j, K in enumerate((4, 8, 16)):
        for run in order:
            sub = [m for m in runs if m["run"] == run and m["K_train"] == K]
            if not sub:
                continue
            mech, reg = sub[0]["mechanism"], sub[0]["regime_train"]
            col, style = MECH_COL[mech], {"mixed": "-", "near": "--"}.get(reg, "-.")
            reg = "near" if reg == "near" else "mixed"
            tr = [pd.DataFrame([c for c in m["curve"] if c["kind"] == "train"]) for m in sub]
            u = tr[0]["update"].values
            L = np.array([t.loss.values for t in tr])
            ax[0, j].plot(u, L.mean(0), color=col, ls=style, lw=1.6, label=f"{run}")
            ax[0, j].fill_between(u, L.min(0), L.max(0), color=col, alpha=0.15, lw=0)
            dv = [pd.DataFrame([c for c in m["curve"] if c["kind"] == "dev"]) for m in sub]
            ud = dv[0]["update"].values
            A = np.array([d_[f"K{K}_{reg}_acc"].values for d_ in dv])
            ax[1, j].plot(ud, A.mean(0), color=col, ls=style, marker="o", label=f"{run} (dev {reg})")
            ax[1, j].fill_between(ud, A.min(0), A.max(0), color=col, alpha=0.15, lw=0)
        ax[0, j].set(title=f"trained at K = {K}", ylabel="training loss (10-update mean)" if j == 0 else "")
        ax[1, j].axhline(1 / K, color=INK2, lw=1, ls=":")
        ax[1, j].axhline(1 / 64, color=INK2, lw=1, ls="-.")
        ax[1, j].set(xlabel="optimizer update", ylabel="dev accuracy (training regime)" if j == 0 else "", ylim=(-0.02, 1.02))
    handles, labs = {}, []
    for a in ax[0]:
        for h, l in zip(*a.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(list(handles.values()), list(handles), fontsize=7, loc="lower center", ncol=5)
    fig.suptitle("MQAR learning curves (mean over 3 seeds, band = min-max; solid = trained mixed, dashed = trained near, dash-dot = B3 curriculum; "
                 "dotted = 1/K, dash-dot = 1/64)", fontsize=9)
    fig.set_size_inches(11, 7)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(figs / "b_learning_curves.png")
    plt.close(fig)
    # ---- accuracy by load figure
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for j, reg in enumerate(("near", "far", "mixed")):
        for run in order:
            s = ldf[ldf.run == run]
            if not len(s):
                continue
            mech = df[df.run == run].mechanism.iloc[0]
            trk = df[df.run == run].K_train.iloc[0]
            tr_reg = df[df.run == run].regime_train.iloc[0]
            y = [s[f"K{K} {reg}"].iloc[0] for K in (4, 8, 16)]
            ax[j].plot([4, 8, 16], y, color=MECH_COL[mech], ls={"mixed": "-", "near": "--"}.get(tr_reg, "-."), marker="o", lw=1.4, label=run)
            ax[j].plot([trk], [s[f"K{trk} {reg}"].iloc[0]], marker="*", ms=11, color=MECH_COL[mech], ls="none")
        ax[j].set(title=f"{reg} test set", xlabel="number of pairs K (evaluation)", ylim=(-0.02, 1.02))
        _logx(ax[j], [4, 8, 16])
    ax[0].set_ylabel("accuracy (seed mean)")
    ax[2].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Accuracy by load (star = training K; dashed = trained on near-only data)", fontsize=9)
    fig.tight_layout()
    fig.savefig(figs / "b_accuracy_by_load.png")
    plt.close(fig)
    md += ["Figures: `b_learning_curves.png`, `b_accuracy_by_load.png`, `b_distance_load_heatmap.png`, `b_forward_sweep.png`.", ""]
    return md


# ============================================================================= Part C
C_POL = ["sink_recent", "question_aware", "int4_token", "int4_kivi", "hybrid"]
C_LABEL = {"fp16": "FP16 reference", "sink_recent": "sink+recent FP16 eviction", "question_aware": "question-aware FP16 eviction",
           "int4_token": "INT4 token-wise K+V", "int4_kivi": "INT4 channel-K / token-V", "hybrid": "hybrid FP16 + INT2",
           "keepall": "100% kept (edit path)"}
C_COL = {"fp16": INK2, "sink_recent": PAL[0], "question_aware": PAL[1], "int4_token": PAL[2], "int4_kivi": PAL[3], "hybrid": PAL[4]}


def agg_c(root: Path, out: Path, figs: Path, cfg: dict) -> list[str]:
    plt = _plt()
    d = root / "c"
    rows = [r for p in sorted(d.glob("prompts_worker*.jsonl")) for r in read_jsonl(p)]
    md = ["## Part C - KV-cache compression of Qwen2.5-1.5B-Instruct (FP16, SDPA)", ""]
    if not rows:
        return md + ["(no prompts yet)", ""]
    rows = sorted(rows, key=lambda r: r["index"])
    n = len(rows)
    nb = cfg["part_c"]["bootstrap"]
    pols = ["fp16", *C_POL, "keepall"]
    flat = []
    for r in rows:
        f = {k: r[k] for k in ("id", "index", "target_tokens", "position", "distractors", "context_tokens", "suffix_tokens", "n_tokens",
                               "budget_bytes", "fp16_context_bytes", "budget_fraction", "context_prefill_seconds")}
        f["evidence_start"], f["evidence_end"] = r["evidence_tokens"]
        f["scoring_seconds"] = r["scoring"]["suffix_forward_full_cache_seconds"] + r["scoring"]["importance_seconds"]
        for p in pols:
            x = r[p]
            f[f"{p}_correct"] = int(x["correct"])
            f[f"{p}_pred"] = x["pred"]
            f[f"{p}_nll_gold"] = x["nll_gold"][0]
            f[f"{p}_nll_ref"] = x["nll_ref_answer"][0]
            f[f"{p}_bytes"] = x["context_bytes"]
            f[f"{p}_fraction"] = x["fraction_of_fp16"]
            f[f"{p}_decode_s"] = x["decode_seconds"]
            f[f"{p}_n_gen"] = x["n_generated"]
            f[f"{p}_suffix_s"] = x["suffix_prefill_seconds"]
            if p != "fp16":
                for k in ("kl_post_prefill", "kl_teacher_forced_gold_mean", "compress_seconds", "within_budget", "evidence_retained_mean",
                          "evidence_retained_any_head", "fp16_positions", "peak_allocated_gb", "live_cache_bytes_end",
                          "shared_suffix_generated_fp16_bytes", "same_as_fp16", "finite", "stream_flushes"):
                    f[f"{p}_{k}"] = x.get(k, np.nan)
                for k in ("k_rel_fro", "v_rel_fro"):
                    f[f"{p}_{k}"] = x.get("reconstruction", {}).get(k, np.nan)
        flat.append(f)
    df = pd.DataFrame(flat)
    df.to_csv(out / "c_per_prompt.csv", index=False)
    ref_ok = df.fp16_correct == 1
    md += [f"{n} prompts (2 lengths x 3 evidence positions x 3 distractor counts x 10). Actual encoded lengths (chat template): "
           f"context {df.context_tokens.min()}-{df.context_tokens.max()} tokens, question suffix {df.suffix_tokens.min()}-"
           f"{df.suffix_tokens.max()}, total {df.n_tokens.min()}-{df.n_tokens.max()}. FP16 reference correct on "
           f"{int(ref_ok.sum())}/{n}.", ""]
    # ---- C1
    if (d / "c1_checks.jsonl").exists():
        c1 = read_jsonl(d / "c1_checks.jsonl")
        t = pd.DataFrame([{"id": x["id"], "L ctx": x["context_tokens"], "split vs full max abs dlogit": x["split_vs_full"]["max_abs_logit_diff"],
                           "split vs full argmax agree": x["split_vs_full"]["argmax_agree"],
                           "keep-all == model.generate": x["keepall_vs_generate"]["identical"],
                           "keep-all post-prefill max abs d": x["keepall_vs_generate"]["post_prefill_max_abs_diff"],
                           "all finite": x["split_vs_full"]["finite"] and x["keepall_vs_generate"]["finite"],
                           "evicted vs masked-full max abs d": x["eviction_vs_masked_full"]["max_abs_logit_diff"],
                           "evicted argmax agree": x["eviction_vs_masked_full"]["argmax_agree"],
                           "physical len": x["eviction_vs_masked_full"]["physical_cache_len"],
                           "wrong (physical) positions max abs d": x["eviction_with_physical_positions_max_abs_diff"]} for x in c1])
        t.to_csv(out / "c1_checks.csv", index=False)
        md += ["### C1 full-precision cache validation", "",
               "Split = context prefill then suffix on the cache; keep-all = 100 % retention through the cache-editing path "
               "(gather + logical rotary positions + physical cache positions) followed by greedy decoding, compared token by token "
               "with `model.generate` (greedy, repetition_penalty 1.0); evicted vs masked-full = keep 8 sink + 64 recent + every "
               "3rd position, compared with one full forward whose 4D mask hides the same keys from the suffix; the last column "
               "uses physical instead of original rotary positions (must differ).", "", md_table(t, "{:.4g}"), "",
               f"Keep-all policy on all {n} prompts: generations identical to FP16 on {int(df.keepall_same_as_fp16.sum())}/{n}, "
               f"max post-prefill KL {df.keepall_kl_post_prefill.max():.2e}, all logits finite: {bool(df[[f'{p}_finite' for p in [*C_POL, 'keepall']]].all().all())}.", ""]
    cell = df.groupby(["target_tokens", "position", "distractors"]).fp16_correct.mean().unstack("distractors")
    md += ["### C1 full-cache (FP16) retrieval accuracy per cell (10 prompts each; descriptive)", "", md_table(cell.reset_index(), "{:.2f}"), ""]
    # ---- main matched-budget table
    main = []
    for p in pols:
        row = {"policy": C_LABEL[p], "accuracy": df[f"{p}_correct"].mean(),
               "acc given FP16 correct": df.loc[ref_ok, f"{p}_correct"].mean() if ref_ok.any() else np.nan,
               "gold-code NLL (sum, nats)": df[f"{p}_nll_gold"].mean(), "FP16-answer NLL": df[f"{p}_nll_ref"].mean(),
               "post-prefill KL": df.get(f"{p}_kl_post_prefill", pd.Series([0.0])).mean() if p != "fp16" else 0.0,
               "teacher-forced KL": df[f"{p}_kl_teacher_forced_gold_mean"].mean() if p != "fp16" else 0.0,
               "evidence retained (FP16)": df[f"{p}_evidence_retained_mean"].mean() if p in ("sink_recent", "question_aware", "hybrid") else np.nan,
               "context bytes / FP16 (mean)": df[f"{p}_fraction"].mean(), "min": df[f"{p}_fraction"].min(), "max": df[f"{p}_fraction"].max(),
               "<= budget (all)": bool(df[f"{p}_within_budget"].all()) if p not in ("fp16", "keepall") else "-",
               "FP16 positions (mean)": df[f"{p}_fp16_positions"].mean() if f"{p}_fp16_positions" in df else np.nan}
        main.append(row)
    mdf = pd.DataFrame(main)
    mdf.to_csv(out / "c_main.csv", index=False)
    md += ["### C2-C5 matched INT4-budget table (budget = actual serialized bytes of uniform INT4 channel-K / token-V of each "
           "prompt's pre-question context cache; all 180 prompts)", "",
           "Accuracy = exact match of the extracted 5-digit code (greedy, <= 12 new tokens); acc given FP16 correct conditions on the "
           "unchanged model being right (unconditional accuracy keeps every prompt). NLLs are teacher-forced sums over the 5 code "
           "tokens; KL(P_FP16 || P_policy) over the full vocabulary, post-prefill = at the first answer position, teacher-forced = "
           "mean over the 5 gold-code positions. Evidence retained = fraction of gold-evidence tokens kept in FP16, averaged over "
           "layers x KV heads (evaluation only; never given to a policy).", "", md_table(mdf, "{:.4g}"), ""]
    # ---- bootstrap
    comps = [(p, "fp16") for p in C_POL] + [("question_aware", "sink_recent"), ("int4_kivi", "int4_token"), ("hybrid", "question_aware"),
                                          ("hybrid", "int4_kivi"), ("hybrid", "sink_recent")]
    brow = []
    for a, b in comps:
        for metric, col in (("accuracy (pp)", "correct"), ("gold NLL (nats)", "nll_gold")):
            diff = (df[f"{a}_{col}"] - df[f"{b}_{col}"]).values.astype(float)
            mean, lo, hi = boot_ci(diff, nb, cfg["seed"])
            sc = 100 if col == "correct" else 1
            brow.append({"comparison": f"{C_LABEL[a]} - {C_LABEL[b]}", "metric": metric, "diff": mean * sc, "95% CI low": lo * sc,
                         "95% CI high": hi * sc, "n prompts": len(diff)})
        if ref_ok.sum() > 1 and b == "fp16":
            diff = (df.loc[ref_ok, f"{a}_correct"] - 1).values.astype(float)
            mean, lo, hi = boot_ci(diff, nb, cfg["seed"])
            brow.append({"comparison": f"{C_LABEL[a]} - FP16, given FP16 correct", "metric": "accuracy (pp)", "diff": mean * 100,
                         "95% CI low": lo * 100, "95% CI high": hi * 100, "n prompts": int(ref_ok.sum())})
    bt = pd.DataFrame(brow)
    bt.to_csv(out / "c_bootstrap.csv", index=False)
    md += [f"### Paired bootstrap over prompts ({nb:,} resamples, percentile 95% CI, seed {cfg['seed']})", "", md_table(bt, "{:.3f}"), ""]
    # ---- breakdowns
    brk = []
    for fac in ("target_tokens", "position", "distractors"):
        for lev, s in df.groupby(fac):
            row = {"factor": fac, "level": lev, "n": len(s)}
            for p in ["fp16", *C_POL]:
                row[C_LABEL[p]] = s[f"{p}_correct"].mean()
            for p in ("sink_recent", "question_aware", "hybrid"):
                row[f"evid. {p}"] = s[f"{p}_evidence_retained_mean"].mean()
            brk.append(row)
    kdf = pd.DataFrame(brk)
    kdf.to_csv(out / "c_breakdowns.csv", index=False)
    md += ["### Breakdown by context length, evidence position and distractor count (accuracy; evidence retained)", "", md_table(kdf, "{:.3f}"), ""]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    for j, fac in enumerate(("target_tokens", "position", "distractors")):
        s = kdf[kdf.factor == fac]
        levels = list(s.level)
        if fac == "position":
            levels = [l for l in ("start", "middle", "end") if l in levels]
            s = s.set_index("level").loc[levels].reset_index()
        x = np.arange(len(levels))
        w = 0.8 / 6
        for i, p in enumerate(["fp16", *C_POL]):
            ax[j].bar(x + (i - 2.5) * w, s[C_LABEL[p]], width=w * 0.9, color=C_COL[p], label=C_LABEL[p])
            for xi, v in zip(x, s[C_LABEL[p]]):
                if v == 0:
                    ax[j].text(xi + (i - 2.5) * w, 0.01, "0", ha="center", va="bottom", fontsize=6, color=INK)
        ax[j].set_xticks(x, [str(l) for l in levels])
        ax[j].set(title={"target_tokens": "nominal context length", "position": "gold evidence position", "distractors": "distractor records"}[fac],
                  ylim=(0, 1.05))
    ax[0].set_ylabel("exact-match accuracy")
    ax[2].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(figs / "c_accuracy_breakdowns.png")
    plt.close(fig)
    # ---- systems
    sysr = []
    for p in pols:
        g = df[f"{p}_n_gen"].clip(lower=1)
        row = {"policy": C_LABEL[p], "context prefill s (shared)": df.context_prefill_seconds.mean(),
               "scoring s": df.scoring_seconds.mean() if p in ("question_aware", "hybrid") else 0.0,
               "compress s": df[f"{p}_compress_seconds"].mean() if p != "fp16" else 0.0,
               "suffix prefill s": df[f"{p}_suffix_s"].mean(), "decode s": df[f"{p}_decode_s"].mean(),
               "decode ms/token": (df[f"{p}_decode_s"] / g).mean() * 1e3,
               "context bytes MB (serialized)": df[f"{p}_bytes"].mean() / 2**20,
               "live cache MB at end": df[f"{p}_live_cache_bytes_end"].mean() / 2**20 if p != "fp16" else np.nan,
               "shared suffix+generated FP16 MB": df[f"{p}_shared_suffix_generated_fp16_bytes"].mean() / 2**20 if p != "fp16" else np.nan,
               "peak allocated GB": df[f"{p}_peak_allocated_gb"].mean() if p != "fp16" else np.nan}
        sysr.append(row)
    sdf = pd.DataFrame(sysr)
    sdf.to_csv(out / "c_systems.csv", index=False)
    pk = rows[0].get("context_prefill_peak_allocated_gb")
    md += ["### Systems cost per prompt (means; seconds, CUDA-synchronised)", "",
           f"Context prefill peak allocated memory (shared by all policies; eviction after prefill cannot reduce it): "
           f"{np.mean([r.get('context_prefill_peak_allocated_gb') or np.nan for r in rows]):.2f} GB. Peak allocated during a policy includes "
           "the model weights, the FP16 context copy kept for compression and one dequantized layer at a time; packed storage "
           "(serialized bytes) is therefore NOT the allocated GPU memory.", "", md_table(sdf, "{:.4g}"), ""]
    rec = []
    for p in ("int4_token", "int4_kivi", "hybrid"):
        rec.append({"policy": C_LABEL[p], "K rel. Frobenius error": df[f"{p}_k_rel_fro"].mean(), "V rel. Frobenius error": df[f"{p}_v_rel_fro"].mean(),
                    "note": "quantized context part only" + (" (INT2 positions)" if p == "hybrid" else "")})
    md += ["### C3 reconstruction errors (mean over prompts)", "", md_table(pd.DataFrame(rec), "{:.4f}"), ""]
    hy = df.hybrid_fp16_positions
    md += [f"C4 hybrid allocation: FP16 positions {hy.min():.0f}-{hy.max():.0f} (mean {hy.mean():.0f}) incl. 8 sink + 64 recent, the rest INT2 in "
           f"complete 64-token groups; question-aware selection cost = scoring {df.scoring_seconds.mean():.3f} s + build "
           f"{df.hybrid_compress_seconds.mean():.3f} s per prompt (gather/reorder included).", ""]
    # ---- benchmark
    if (d / "bench.jsonl").exists():
        bench = read_jsonl(d / "bench.jsonl")
        bt = pd.DataFrame([{"L": r["L"], "B": r["B"], "variant": r["variant"], "status": r["status"],
                            "serialized MB": r.get("serialized_bytes", np.nan) / 2**20, "pack ms": r.get("pack_ms", {}).get("median", np.nan),
                            "unpack ms": r.get("unpack_ms", {}).get("median", np.nan), "decode step ms": r.get("decode_step_ms", {}).get("median", np.nan),
                            "decode step std": r.get("decode_step_ms", {}).get("std", np.nan),
                            "step extra alloc GB": r.get("decode_step_peak_extra_allocated_gb", np.nan), "reps": r["reps"]} for r in bench])
        bt.to_csv(out / "c_bench.csv", index=False)
        md += ["### C5 packed-cache encode / decode benchmark (median over timed reps after warm-up; ms)", "",
               "Pack = quantize + bit-pack the whole cache (28 layers); unpack = dequantize all layers; decode step = one "
               "batched forward for one new token with the FP16 cache vs the packed cache dequantized layer by layer before SDPA.", "",
               md_table(bt, "{:.3f}"), ""]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        shapes = [(L_, B_) for L_ in sorted(bt.L.unique()) for B_ in sorted(bt.B.unique())]
        x = np.arange(len(shapes))
        vs = list(bt.variant.unique())
        w = 0.8 / len(vs)
        qv = [v for v in vs if v != "fp16"]
        w2 = 0.8 / (2 * max(1, len(qv)))
        for i, v in enumerate(vs):
            y = [bt[(bt.L == L_) & (bt.B == B_) & (bt.variant == v)]["decode step ms"].mean() for L_, B_ in shapes]
            ax[0].bar(x + (i - (len(vs) - 1) / 2) * w, y, width=w * 0.9, color=PAL[i], label=v)
        for i, v in enumerate(qv):
            ci = vs.index(v)
            pk = [bt[(bt.L == L_) & (bt.B == B_) & (bt.variant == v)]["pack ms"].mean() for L_, B_ in shapes]
            up = [bt[(bt.L == L_) & (bt.B == B_) & (bt.variant == v)]["unpack ms"].mean() for L_, B_ in shapes]
            off = (2 * i - (2 * len(qv) - 1) / 2) * w2
            ax[1].bar(x + off, pk, width=w2 * 0.9, color=PAL[ci], label=f"{v} pack")
            ax[1].bar(x + off + w2, up, width=w2 * 0.9, color=PAL[ci], alpha=0.4, label=f"{v} unpack")
        for a, t in ((ax[0], "decode step (ms)"), (ax[1], "pack / unpack whole cache (ms)")):
            a.set_xticks(x, [f"L={L_}\nB={B_}" for L_, B_ in shapes])
            a.set_ylabel(t)
        ax[0].legend(fontsize=7)
        ax[1].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.tight_layout()
        fig.savefig(figs / "c_encode_decode_bench.png")
        plt.close(fig)
    # ---- qualitative
    qd = d / "qualitative"
    qs = sorted(qd.glob("*.json")) if qd.exists() else []
    if qs:
        qrows = []
        fig, ax = plt.subplots(len(qs), 1, figsize=(10, 1.7 * len(qs) + 0.8), sharex=False, gridspec_kw={"hspace": 0.75})
        ax = np.atleast_1d(ax)
        pols3 = ("sink_recent", "question_aware", "hybrid")
        for i, p in enumerate(qs):
            q = read_json(p)
            for pol, g in q["generations"].items():
                qrows.append({"id": q["id"], "gold": q["code"], "policy": C_LABEL[pol], "output": g["text"].replace("\n", " ")[:40],
                              "pred": g["pred"], "correct": g["correct"]})
            a0, a1 = q["evidence_tokens"]
            M = np.array([q["selection_share_per_token"][pol] for pol in pols3], dtype=float)
            im = ax[i].imshow(M, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
            ax[i].axvline(a0 - 0.5, color=PAL[7], lw=1.2)
            ax[i].axvline(a1 - 0.5, color=PAL[7], lw=1.2)
            ax[i].set_yticks(range(3), ["sink+recent", "question-aware", "hybrid FP16"], fontsize=7)
            ax[i].grid(False)
            ok = " ".join(f"{k}={'✓' if q['generations'][k]['correct'] else '✗'}" for k in ("fp16", *pols3))
            ax[i].set_title(f"{q['id']}: evidence tokens {a0}-{a1 - 1} (red lines) of {q['context_tokens']}; correct: {ok}",
                            fontsize=7.5, loc="left")
        ax[-1].set_xlabel("context token position")
        cb = fig.colorbar(im, ax=list(ax), fraction=0.02, pad=0.01)
        cb.set_label("share of the (layer, KV head) caches keeping the token in FP16", fontsize=7)
        fig.suptitle("FP16 token-selection masks of the eviction / hybrid policies on the fixed qualitative prompts", fontsize=9)
        fig.savefig(figs / "c_selection_masks.png", bbox_inches="tight")
        plt.close(fig)
        qdf = pd.DataFrame(qrows)
        qdf.to_csv(out / "c_qualitative.csv", index=False)
        md += [f"### Aligned generations (selection rule: {cfg['part_c']['qualitative_rule']})", "", md_table(qdf), "",
               "Token-selection masks and evidence spans: `c_selection_masks.png`; per-token selection shares in "
               "`results/task2/c/qualitative/<id>.json`.", ""]
    md += ["Figures: `c_accuracy_breakdowns.png`, `c_encode_decode_bench.png`, `c_selection_masks.png`.", ""]
    return md


# ============================================================================= main
def main(parts=("a", "b", "c")):
    cfg = config.load()
    root = config.results_root()
    out = root / "summary"
    figs = FIGURES / root.name
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    if "a" in parts or "b" in parts:
        md = [f"# Task 2 Parts A + B summary ({root.name})", "", "Every number below is read from files under "
              f"`results/{root.name}/`; regenerate with `python -m pa4.task2.aggregate a b`.", ""]
        if "a" in parts and (root / "a" / "bench.jsonl").exists():
            md += agg_a(root, out, figs)
        if "b" in parts and (root / "b" / "theory.json").exists():
            md += agg_b(root, out, figs, cfg)
        (out / "summary_ab.md").write_text("\n".join(md) + "\n")
    if "c" in parts and (root / "c").exists():
        md = [f"# Task 2 Part C summary ({root.name})", "", "Every number below is read from files under "
              f"`results/{root.name}/c/`; regenerate with `python -m pa4.task2.aggregate c`.", ""]
        md += agg_c(root, out, figs, cfg)
        (out / "summary_c.md").write_text("\n".join(md) + "\n")
    print("aggregate: wrote", out, figs)


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("a", "b", "c"))
