"""Task 3 summary tables and figures, built only from saved result files under results/task3*/.

    python -m pa4.task3.aggregate          (PA4_DRY_RUN=1 -> results/task3_dryrun)

Writes results/<root>/summary/{summary.md, *.csv, *.json} and figures/<root>/*.png. Statistics: paired percentile
bootstrap over prompts (stats.bootstrap resamples, seed stats.bootstrap_seed); per-prompt values are first averaged
over the two repetitions; training seeds are reported separately and as a seed mean.
Qualitative selection rules are fixed in the code (QUAL_* below) and stated in summary.md.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from pa4.common.paths import FIGURES
from pa4.common.runlog import read_json, read_jsonl, write_json
from pa4.task3 import config
from pa4.task3 import costmodel as CM

RUNS = config.RUNS
DRAFTS = ["original", *RUNS]
# validated categorical palette (dataviz validator: all checks pass, contrast WARN -> values in tables / labels)
COL = {"original": "#257de0", "off": "#f47230", "on": "#00b894", "target": "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BANK_ORDER = ["teacher", "exact_spec_original_gamma4", "original_draft", "own_off_s6304", "own_off_s6305", "own_on_s6304", "own_on_s6305"]
BINS = ["1-16", "17-32", "33-64", "65-192"]
DOMAINS = ["math", "familiar", "shifted"]


def dcol(d: str) -> str:
    return COL["original"] if d == "original" else COL["target"] if d == "target" else COL[d.split("_")[0]]


def dls(d: str) -> str:
    return "--" if d.endswith("6305") else "-"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "lines.linewidth": 2, "lines.markersize": 6, "savefig.dpi": 160})
    return plt


def md_table(df: pd.DataFrame, floatfmt="{:.4g}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if (v is None or math.isnan(v)) else floatfmt.format(v))
            else:
                cells.append(str(v).replace("|", "\\|").replace("\n", "\\n"))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


class Ctx:
    def __init__(self):
        self.cfg = config.load()
        self.root = config.results_root()
        self.out = self.root / "summary"
        self.figs = FIGURES / self.root.name
        self.out.mkdir(parents=True, exist_ok=True)
        self.figs.mkdir(parents=True, exist_ok=True)
        self.B = self.cfg["stats"]["bootstrap"]
        self.seed = self.cfg["stats"]["bootstrap_seed"]

    def csv(self, df: pd.DataFrame, name: str):
        df.to_csv(self.out / name, index=False)

    def boot(self, stat, arrays):
        return CM.paired_bootstrap(stat, [np.asarray(a, dtype=float) for a in arrays], n=self.B, seed=self.seed)


# ============================================================================= sampler correctness
def agg_sampler(C: Ctx) -> list[str]:
    md = ["## Step 1 - exact speculative sampling: validation", ""]
    p = C.root / "sampler" / "toy_chi2.json"
    if not p.exists():
        return md + ["(no toy_chi2.json)", ""]
    r = read_json(p)
    rows = [{"sampler": k, "n_sequences": v["n"], "chi2": v["chi2"], "df": v["df"], "p_value": v["p_value"],
             "min_expected_count": v["min_expected"], "rejected_at_0.01": v["rejected_at_0.01"],
             "max_abs_freq_error": v["max_abs_freq_error"], "acc_per_examined": (v["stats"]["accepted"] / v["stats"]["examined"]) if v["stats"]["examined"] else None,
             "bonus_rounds": v["stats"]["bonus"], "residual_rounds": v["stats"]["residual"], "one_token_rounds": v["stats"]["one_token"]}
            for k, v in r["runs"].items()]
    df = pd.DataFrame(rows)
    C.csv(df, "sampler_chi2.csv")
    md += [f"Toy: 3-symbol position-dependent Markov target vs a different draft, joint law of length-3 sequences (27 cells, "
           f"exact by enumeration), {r['n_sequences']:,} fixed-seed sequences per sampler, Pearson chi-square df 26. "
           f"Overall pass: **{r['pass']}** (correct samplers not rejected at 0.01, the wrong-residual sampler rejected, all expected counts >= 10).", "",
           md_table(df), "", "Mechanics: " + ", ".join(f"{k} {'pass' if v['pass'] else 'FAIL'}" for k, v in r["mechanics"].items())
           + f" (EOS emitted via {r['mechanics']['eos'].get('eos_paths_seen')}). Joint table: `summary/../sampler/toy_joint_table.csv`.", ""]
    jt = pd.read_csv(C.root / "sampler" / "toy_joint_table.csv", dtype={"sequence": str})
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 3.4))
    x = np.arange(len(jt))
    ax.bar(x, jt["p_target"], color="#d9d9d9", width=0.8, label="exact target joint p(x1,x2,x3)")
    for k, c, m in [("spec_gamma2", COL["original"], "o"), ("spec_gamma4", COL["on"], "^"), ("target_only", COL["target"], "s"),
                    ("wrong_gamma2", COL["off"], "x")]:
        if f"freq_{k}" in jt:
            ax.plot(x, jt[f"freq_{k}"], m, color=c, ms=5, ls="none", label=f"empirical, {k.replace('_', ' ')}")
    ax.set_xticks(x, jt["sequence"], rotation=90, fontsize=7)
    ax.set_xlabel("length-3 sequence")
    ax.set_ylabel("probability")
    ax.set_title(f"Toy Markov check: joint sequence probabilities ({r['n_sequences']:,} samples per sampler)", fontsize=9)
    ax.legend(ncol=3, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(C.figs / "sampler_toy_joint.png")
    plt.close(fig)
    md += ["Figure: `sampler_toy_joint.png`.", ""]
    rm = C.root / "checks" / "real_model_checks.json"
    if rm.exists():
        q = read_json(rm)
        sp = pd.DataFrame(q["split_prefill"] + q["rollback"])
        md += [f"Real models ({q.get('gpu')}, attention {q.get('attn_implementation')}): max TV between split-prefill / "
               f"rolled-back cache distributions and a fresh full forward = {q['max_tv_split_or_rollback']:.2e}; cache length after "
               f"rollback always as expected: {all(x['cache_len_after'] == x['expected_len'] for x in q['rollback'])}; "
               f"draft = target self-speculation acceptance {q['self_draft_acceptance']:.4f}; invariant runs (gamma 2, 4, "
               f"cache length asserted every round) {len(q['invariant_runs'])}; pass **{q['pass']}**.", ""]
        C.csv(sp, "real_model_checks.csv")
    pr = C.root.parent / "task3" / "checks" / "supplied_prefix_bank_script.json"
    if pr.exists():
        q = read_json(pr)
        err = [x for x in q.get("stderr_tail", []) if "Error" in x]
        eff = {k: v.get("effective_with_script_arguments") for k, v in q.get("generation_settings", {}).items()}
        md += [f"Supplied prefix-bank script (`{q['command']}`): return code {q['returncode']}; "
               f"error: `{err[-1] if err else 'none'}`; bank written: {q['bank_file_written']}; settings left in effect by its "
               f"arguments: {json.dumps(eff)}.", ""]
    return md


# ============================================================================= distillation
def agg_distill(C: Ctx) -> list[str]:
    md = ["## Steps 3-4 - distillation (40,000 teacher-scored tokens per run)", ""]
    rows, logs = [], {}
    for run in RUNS:
        d = C.root / "train" / run
        if not (d / "resources.json").exists():
            continue
        res = read_json(d / "resources.json")
        lg = pd.DataFrame(read_jsonl(d / "train_log.jsonl"))
        logs[run] = lg
        mj = C.root / "merge" / f"{run}.json"
        mg = read_json(mj) if mj.exists() else {}
        s = res["seconds"]
        train_s = sum(s[k] for k in ("teacher_generation", "student_rollout", "teacher_scoring", "student_forward_backward", "optimizer_step"))
        rows.append({"run": run, "method": res["method"], "seed": res["seed"], "updates": res["updates"],
                     "skipped_updates": res["skipped_updates"], "scored_math": res["scored_tokens"]["math"],
                     "scored_short": res["scored_tokens"]["short"], "presentations": res["presentations"],
                     "pres_math": res["response_lengths"]["math"]["n"], "pres_short": res["response_lengths"]["short"]["n"],
                     "mean_len_math": res["response_lengths"]["math"]["mean"], "mean_len_short": res["response_lengths"]["short"]["mean"],
                     "eos_frac_math": res["response_lengths"]["math"]["eos_fraction"], "eos_frac_short": res["response_lengths"]["short"]["eos_fraction"],
                     "quota_truncated": res["quota_truncated_presentations"], "split_across_updates": res["split_presentations"],
                     "teacher_generation_s": s["teacher_generation"], "student_rollout_s": s["student_rollout"],
                     "teacher_scoring_s": s["teacher_scoring"], "student_fwd_bwd_s": s["student_forward_backward"],
                     "optimizer_s": s["optimizer_step"], "recovery_ckpt_s": s["recovery_checkpoint"],
                     "merge_s": mg.get("merge_seconds"), "train_total_s": train_s,
                     "total_with_merge_s": train_s + (mg.get("merge_seconds") or 0.0), "peak_alloc_gb": res["peak_alloc_gb"],
                     "kl_first5": float(lg["kl_per_token"].head(5).mean()), "kl_last10": float(lg["kl_per_token"].tail(10).mean()),
                     "adapter_params": res["adapter_params"], "student_total_params": res["student_params"]["total_unique"]})
    if not rows:
        return md + ["(no finished runs)", ""]
    df = pd.DataFrame(rows)
    C.csv(df, "distill_costs.csv")
    show = df[["run", "updates", "skipped_updates", "presentations", "mean_len_math", "mean_len_short", "eos_frac_math",
               "quota_truncated", "split_across_updates", "teacher_generation_s", "student_rollout_s", "teacher_scoring_s",
               "student_fwd_bwd_s", "optimizer_s", "merge_s", "total_with_merge_s", "peak_alloc_gb", "kl_first5", "kl_last10"]]
    md += ["Cost components are separate synchronised wall-clock totals on one T4 (teacher generation = the off-policy pool, "
           "counted per response share of its batch; merge = merge into a fresh FP16 backbone).", "", md_table(show), ""]
    seedv = []
    for m in ("off", "on"):
        a = df[df.run.str.startswith(m)]
        if len(a) == 2:
            seedv.append({"method": m, "kl_last10_mean": a.kl_last10.mean(), "kl_last10_abs_seed_diff": abs(a.kl_last10.diff().iloc[-1]),
                          "train_total_s_mean": a.train_total_s.mean(), "train_total_s_abs_seed_diff": abs(a.train_total_s.diff().iloc[-1])})
    if seedv:
        C.csv(pd.DataFrame(seedv), "distill_seed_variation.csv")
        md += ["Training-seed variation (final 10 updates):", "", md_table(pd.DataFrame(seedv)), ""]
    rm = C.root / "checks" / "real_model_checks.json"
    if rm.exists():
        q = read_json(rm)
        pc = pd.DataFrame([{"model": "target Qwen2.5-1.5B-Instruct", "parameters": q["target"]["params"]["total_unique"]},
                           {"model": "draft Qwen2.5-0.5B-Instruct", "parameters": q["draft"]["params"]["total_unique"]},
                           {"model": "LoRA adapter (r 8, q/k/v/o)", "parameters": int(df.adapter_params.iloc[0])}])
        pc["fraction_of_draft"] = pc.parameters / q["draft"]["params"]["total_unique"]
        C.csv(pc, "param_counts.csv")
        md += ["Parameter counts (tied embeddings counted once):", "", md_table(pc), ""]
    mrows = []
    for run in RUNS:
        mj = C.root / "merge" / f"{run}.json"
        if mj.exists():
            mg = read_json(mj)
            mrows.append({"run": run, "max_abs_logit_diff": mg["merged_vs_unmerged"]["max_abs_logit_diff"],
                          "mean_kl": mg["merged_vs_unmerged"]["mean_kl"], "max_kl": mg["merged_vs_unmerged"]["max_kl"],
                          "argmax_agreement": mg["merged_vs_unmerged"]["argmax_agreement"],
                          "max_abs_logit_diff_autocast": mg["merged_vs_unmerged_autocast"]["max_abs_logit_diff"],
                          "kl_merged_vs_original": mg["merged_vs_original"]["mean_kl"], "positions": mg["merged_vs_unmerged"]["positions"],
                          "merge_s": mg["merge_seconds"], "checkpoint_mb": mg["checkpoint_bytes"] / 2**20})
    if mrows:
        C.csv(pd.DataFrame(mrows), "merge_check.csv")
        md += ["Merged vs unmerged (PEFT wrapper, FP32 adapters) logits on the same 8 training prompts:", "", md_table(pd.DataFrame(mrows)), ""]
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for run, lg in logs.items():
        c, ls = dcol(run), dls(run)
        axs[0].plot(lg.cum_tokens, lg.kl_per_token, color=c, ls=ls, lw=0.6, alpha=0.35)
        axs[0].plot(lg.cum_tokens, lg.kl_per_token.rolling(10, min_periods=1).mean(), color=c, ls=ls, lw=2, label=run)
        tot = lg[[c_ for c_ in lg.columns if c_.startswith("t_") and c_ != "t_recovery_checkpoint"]].sum(axis=1)
        axs[1].plot(lg.cum_tokens, tot / 60, color=c, ls=ls, label=run)
    axs[0].set_xlabel("teacher-scored response tokens")
    axs[0].set_ylabel("forward KL per token (nats)")
    axs[0].set_title("Training loss (thin: per update, thick: 10-update mean)", fontsize=9)
    axs[1].set_xlabel("teacher-scored response tokens")
    axs[1].set_ylabel("cumulative compute time (min)")
    axs[1].set_title("Cost incl. teacher pool / rollouts / scoring / updates", fontsize=9)
    for a in axs:
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(C.figs / "distill_curves.png")
    plt.close(fig)
    md += ["Figure: `distill_curves.png` (off-policy orange, on-policy green; seed 6305 dashed).", ""]
    return md


# ============================================================================= distribution comparison
def agg_dist(C: Ctx) -> list[str]:
    md = ["## Step 5 - distribution comparison on common prefixes", ""]
    p = C.root / "dist" / "per_prefix.parquet"
    if not p.exists():
        return md + ["(no dist results)", ""]
    d = pd.read_parquet(p)
    met = ["fkl", "rkl", "tv", "exp_acc", "greedy_agree"]
    main = d.groupby(["bank", "draft"])[met].mean().reset_index()
    main["n_prefixes"] = d.groupby(["bank", "draft"]).size().values
    main["bank"] = pd.Categorical(main.bank, [b for b in BANK_ORDER if b in set(main.bank)], ordered=True)
    main["draft"] = pd.Categorical(main.draft, DRAFTS, ordered=True)
    main = main.sort_values(["bank", "draft"])
    C.csv(main, "dist_main.csv")
    br = d.groupby(["bank", "draft", "domain", "bin"])[met].mean().reset_index()
    br["n_prefixes"] = d.groupby(["bank", "draft", "domain", "bin"]).size().values
    C.csv(br, "dist_breakdown.csv")
    br2 = d.assign(span=np.where(d.position <= 64, "short_1-64", "long_65-192")).groupby(["bank", "draft", "domain", "span"])[met].mean().reset_index()
    C.csv(br2, "dist_breakdown_short_long.csv")
    md += ["Token-weighted means over the same saved prefixes (every draft on every bank; teacher = target distribution, "
           "full vocabulary, T = 1). Expected one-token acceptance = 1 - TV.", ""]
    for m in ("exp_acc", "fkl", "rkl", "greedy_agree"):
        pv = main.pivot(index="bank", columns="draft", values=m).reset_index()
        pv.columns = [str(c) for c in pv.columns]
        md += [f"**{m}**", "", md_table(pv), ""]
    # seed dispersion
    sd_rows = []
    for b in main.bank.unique():
        for m_ in ("off", "on"):
            a = main[(main.bank == b) & main.draft.astype(str).str.startswith(m_)]
            if len(a) == 2:
                sd_rows.append({"bank": b, "method": m_, "exp_acc_mean": a.exp_acc.mean(), "exp_acc_abs_seed_diff": abs(a.exp_acc.diff().iloc[-1]),
                                "fkl_mean": a.fkl.mean(), "fkl_abs_seed_diff": abs(a.fkl.diff().iloc[-1])})
    if sd_rows:
        C.csv(pd.DataFrame(sd_rows), "dist_seed_dispersion.csv")
        md += ["Training-seed dispersion:", "", md_table(pd.DataFrame(sd_rows)), ""]
    # teacher-bank breakdown table (math / familiar / shifted x short / long)
    tb = br2[br2.bank == "teacher"].pivot_table(index=["domain", "span"], columns="draft", values="exp_acc").reset_index()
    tb.columns = [str(c) for c in tb.columns]
    md += ["Expected acceptance on the teacher bank by workload and response position:", "", md_table(tb), ""]
    # figures
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    t = br[br.bank == "teacher"]
    for a, dom in zip(axs, DOMAINS):
        for dr in DRAFTS:
            s = t[(t.domain == dom) & (t.draft == dr)].set_index("bin").reindex(BINS)
            a.plot(range(4), s.exp_acc, marker="o", color=dcol(dr), ls=dls(dr), label=dr)
        a.set_xticks(range(4), BINS)
        a.set_xlabel("response position")
        a.set_title(f"teacher bank, {dom}", fontsize=9)
    axs[0].set_ylabel("expected acceptance 1 - TV")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(C.figs / "dist_expected_acceptance_by_position.png")
    plt.close(fig)
    pv = main.pivot(index="bank", columns="draft", values="exp_acc")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    im = ax.imshow(pv.values, cmap="Blues", aspect="auto", vmin=np.nanmin(pv.values) - 0.02, vmax=np.nanmax(pv.values))
    ax.grid(False)
    ax.set_xticks(range(pv.shape[1]), [str(c) for c in pv.columns])
    ax.set_yticks(range(pv.shape[0]), [str(i) for i in pv.index])
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if v > np.nanmean(pv.values) + 0.5 * np.nanstd(pv.values) else INK)
    ax.set_xlabel("draft evaluated")
    ax.set_ylabel("prefix bank")
    ax.set_title("Expected one-token acceptance 1 - TV (token-weighted)", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(C.figs / "dist_bank_by_draft.png")
    plt.close(fig)
    md += ["Figures: `dist_expected_acceptance_by_position.png`, `dist_bank_by_draft.png`.", ""]
    # aligned prefix-level disagreements (rule: teacher bank, per domain the 3 prefixes with the largest |TV_off - TV_on|, seed 6304)
    pre = pd.read_parquet(C.root / "dist" / "prefixes.parquet")
    k = C.cfg["dist_eval"]["disagreement_examples"]
    keys = ["bank", "prompt_id", "position"]
    w = d[d.bank == "teacher"].pivot_table(index=["prompt_id", "position", "domain"], columns="draft", values="tv").reset_index()
    ex = []
    if {"off_s6304", "on_s6304"} <= set(w.columns):
        w["diff"] = w["off_s6304"] - w["on_s6304"]
        for dom in DOMAINS:
            top = w[w.domain == dom].reindex(w[w.domain == dom]["diff"].abs().sort_values(ascending=False).index).head(k)
            for _, r in top.iterrows():
                pr = pre[(pre.bank == "teacher") & (pre.prompt_id == r.prompt_id) & (pre.position == r.position)].iloc[0]
                row = {"domain": dom, "prompt_id": r.prompt_id, "position": int(r.position), "prefix_tail": pr.prefix_tail_text,
                       "sampled_next": pr.next_token_text,
                       "teacher_top3": ", ".join(f"{a!r}:{b:.2f}" for a, b in zip(pr.teacher_top3_text, pr.teacher_top3_p))}
                for dr in ("original", "off_s6304", "on_s6304"):
                    q = d[(d.bank == "teacher") & (d.prompt_id == r.prompt_id) & (d.position == r.position) & (d.draft == dr)].iloc[0]
                    row[f"{dr}_top3"] = ", ".join(f"{a!r}:{b:.2f}" for a, b in zip(q.draft_top3_text, q.draft_top3_p))
                    row[f"tv_{dr}"] = q.tv
                ex.append(row)
    if ex:
        exd = pd.DataFrame(ex)
        C.csv(exd, "dist_disagreements.csv")
        md += [f"Aligned prefix-level disagreements (rule: teacher bank, per domain the {k} saved prefixes with the largest "
               "|TV(off_s6304) - TV(on_s6304)|):", "", md_table(exd, "{:.3f}"), ""]
    # target-vs-speculative consistency
    pit = pd.read_parquet(C.root / "dist" / "pit.parquet")
    from scipy import stats

    cons = []
    for b in ("teacher", "exact_spec_original_gamma4", "original_draft"):
        x = pit[pit.bank == b]
        if len(x) == 0:
            continue
        cons.append({"bank": b, "tokens": len(x), "prompts": x.prompt_id.nunique(),
                     "ks_pit_teacher_p": stats.kstest(x.pit_teacher, "uniform").pvalue, "mean_pit_teacher": x.pit_teacher.mean(),
                     "ks_pit_original_p": stats.kstest(x.pit_original.dropna(), "uniform").pvalue,
                     "mean_teacher_logp_token": x.teacher_logp_token.mean(),
                     "mean_len": x.groupby("prompt_id").len.first().mean(),
                     "eos_fraction": (x.groupby("prompt_id").finish.first() == "eos").mean()})
    if cons:
        cd = pd.DataFrame(cons)
        a, b = pit[pit.bank == "teacher"], pit[pit.bank == "exact_spec_original_gamma4"]
        extra = {}
        if len(a) and len(b):
            extra["ks_two_sample_pit_teacher_vs_spec_p"] = stats.ks_2samp(a.pit_teacher, b.pit_teacher).pvalue
            pa = a.groupby("prompt_id").teacher_logp_token.mean()
            pb = b.groupby("prompt_id").teacher_logp_token.mean()
            j = pa.index.intersection(pb.index)
            extra["diff_mean_teacher_logp_spec_minus_teacher"] = C.boot(lambda u, v: float(np.mean(u - v)), [pb[j].values, pa[j].values])
            la = a.groupby("prompt_id").len.first()
            lb = b.groupby("prompt_id").len.first()
            extra["diff_len_spec_minus_teacher"] = C.boot(lambda u, v: float(np.mean(u - v)), [lb[j].values, la[j].values])
            o = d[(d.draft == "original")]
            ea = o[o.bank == "teacher"].groupby("prompt_id").exp_acc.mean()
            eb = o[o.bank == "exact_spec_original_gamma4"].groupby("prompt_id").exp_acc.mean()
            jj = ea.index.intersection(eb.index)
            extra["diff_original_exp_acc_spec_minus_teacher"] = C.boot(lambda u, v: float(np.mean(u - v)), [eb[jj].values, ea[jj].values])
        C.csv(cd, "consistency_target_vs_spec.csv")
        write_json(C.out / "consistency_target_vs_spec.json", extra)
        md += ["Target-vs-speculative distributional consistency (banks i vs iii; PIT under the teacher should be U(0, 1) "
               "for both, and fail for the original-draft bank; KS tests pool all response tokens):", "", md_table(cd), "",
               "Paired over prompts (bootstrap 95 % CI): " + "; ".join(
                   f"{k} {v['estimate']:.4f} [{v['ci_low']:.4f}, {v['ci_high']:.4f}]" if isinstance(v, dict) else f"{k} {v:.3g}"
                   for k, v in extra.items()), ""]
        fig, axs = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
        for a_, (bn, lab) in zip(axs, [("teacher", "(i) teacher bank"), ("exact_spec_original_gamma4", "(iii) exact speculative bank"),
                                       ("original_draft", "(ii) original-draft bank")]):
            x = pit[pit.bank == bn].pit_teacher
            a_.hist(x, bins=20, range=(0, 1), density=True, color=COL["original"] if bn != "original_draft" else COL["off"], rwidth=0.92)
            a_.axhline(1.0, color=INK2, lw=1, ls="--")
            a_.set_title(f"{lab}, n={len(x):,}", fontsize=9)
            a_.set_xlabel("PIT under the teacher")
        axs[0].set_ylabel("density")
        fig.tight_layout()
        fig.savefig(C.figs / "consistency_pit.png")
        plt.close(fig)
        md += ["Figure: `consistency_pit.png`.", ""]
    return md


# ============================================================================= speculative benchmarks
def load_bench(C: Ctx, pattern: str) -> pd.DataFrame:
    rows = []
    for p in sorted((C.root / "bench").glob(pattern)):
        if p.name.endswith("_warmup.json"):
            continue
        for r in read_jsonl(p):
            s, t = r["spec"], r["target_only"]
            verif = sum(1 for g in s["round_g"] if g > 0)
            rows.append({"bench": r["bench"], "rep": r["rep"], "prompt_id": r["prompt_id"], "j": r["j"], "domain": r["domain"],
                         "draft": r["draft"], "gamma": r["gamma"], "first": r["first"], "gpu": r["gpu"],
                         "n_spec": s["n_tokens"], "n_to": t["n_tokens"], "finish_spec": s["finish"], "finish_to": t["finish"],
                         "proposed": s["proposed"], "examined": s["examined"], "accepted": s["accepted"], "verif_rounds": verif,
                         "accepted_in_verif": sum(a for a, g in zip(s["round_accepted"], s["round_g"]) if g > 0),
                         "rounds": s["rounds"], "bonus_rounds": s["bonus_rounds"], "residual_rounds": s["residual_rounds"],
                         "target_forward": s["target_forward"], "draft_forward": s["draft_forward"], "to_forward": t["target_forward"],
                         **{f"spec_{k}": s[f"t_{k}"] for k in ("prefill", "draft_proposal", "target_verification", "acceptance_sampling", "cache_rollback", "host", "total")},
                         **{f"to_{k}": t[f"t_{k}"] for k in ("prefill", "target_step", "sampling", "host", "total")},
                         "spec_tps": s["tokens_per_s"], "to_tps": t["tokens_per_s"], "spec_dtps": s["decode_tokens_per_s"], "to_dtps": t["decode_tokens_per_s"],
                         "spec_peak_gb": s["peak_alloc_bytes"] / 2**30, "to_peak_gb": t["peak_alloc_bytes"] / 2**30,
                         "pair_peak_gb": (r["weight_bytes_target"] + r["weight_bytes_draft"] + s["peak_alloc_bytes"] - s["static_alloc_bytes"]) / 2**30,
                         "target_only_peak_gb_derived": (r["weight_bytes_target"] + t["peak_alloc_bytes"] - t["static_alloc_bytes"]) / 2**30,
                         "spec_text": s.get("text"), "to_text": t.get("text")})
    df = pd.DataFrame(rows)
    if len(df):
        df["speedup"] = df.spec_tps / df.to_tps
        df["acc_examined"] = df.accepted / df.examined.replace(0, np.nan)
    return df


def cond_table(df: pd.DataFrame, by=("bench", "draft", "gamma")) -> pd.DataFrame:
    g = df.groupby(list(by))
    t = pd.DataFrame({
        "rows": g.size(), "prompts": g.prompt_id.nunique(),
        "acc_per_examined": g.accepted.sum() / g.examined.sum(), "acc_per_proposed": g.accepted.sum() / g.proposed.sum(),
        "mean_accepted_per_verification": g.accepted_in_verif.sum() / g.verif_rounds.sum(),
        "target_passes_per_token": g.target_forward.sum() / g.n_spec.sum(), "draft_passes_per_token": g.draft_forward.sum() / g.n_spec.sum(),
        "spec_tok_s": g.spec_tps.mean(), "target_only_tok_s": g.to_tps.mean(), "mean_prompt_speedup": g.speedup.mean(),
        "time_ratio_pooled": g.to_total.sum() / g.spec_total.sum() * g.n_spec.sum() / g.n_to.sum(),
        "decode_speedup_pooled": (g.n_spec.sum() / (g.spec_total.sum() - g.spec_prefill.sum())) / (g.n_to.sum() / (g.to_total.sum() - g.to_prefill.sum())),
        "mean_tokens_spec": g.n_spec.mean(), "mean_tokens_target_only": g.n_to.mean(),
        "eos_frac_spec": g.finish_spec.apply(lambda s: (s == "eos").mean()), "eos_frac_target_only": g.finish_to.apply(lambda s: (s == "eos").mean()),
        "truncated_frac_spec": g.finish_spec.apply(lambda s: (s == "length").mean()),
        "peak_alloc_gb_pair_derived": g.pair_peak_gb.max(), "peak_alloc_gb_target_only_derived": g.target_only_peak_gb_derived.max(),
        "peak_alloc_gb_measured_spec": g.spec_peak_gb.max(),
    }).reset_index()
    return t


def cost_rows(df: pd.DataFrame, by=("bench", "draft", "gamma")) -> pd.DataFrame:
    out = []
    for key, x in df.groupby(list(by)):
        g = x.gamma.iloc[0]
        step = x.to_target_step.sum() / x.to_forward.sum()
        c = (x.spec_draft_proposal.sum() / x.draft_forward.sum()) / step if x.draft_forward.sum() else np.nan
        v = (x.spec_target_verification.sum() / x.verif_rounds.sum()) / step
        a = x.accepted.sum() / x.examined.sum()
        S_dec = (x.n_spec.sum() / (x.spec_total.sum() - x.spec_prefill.sum())) / (x.n_to.sum() / (x.to_total.sum() - x.to_prefill.sum()))
        be = CM.break_even_alpha(g, c, v)
        out.append({**dict(zip(by, key)), "target_step_ms": step * 1e3, "c": c, "v_gamma": v, "alpha": a,
                    "S_hat": CM.s_hat(a, g, c, v), "S_measured_decode": S_dec,
                    "S_measured_end_to_end": (x.n_spec.sum() / x.spec_total.sum()) / (x.n_to.sum() / x.to_total.sum()),
                    "break_even_alpha": be if be is not None else np.nan, "break_even_exists": be is not None,
                    "accept_sampling_ms_per_round": x.spec_acceptance_sampling.sum() / x.rounds.sum() * 1e3,
                    "cache_rollback_ms_per_round": x.spec_cache_rollback.sum() / x.rounds.sum() * 1e3})
    return pd.DataFrame(out)


def per_prompt(df: pd.DataFrame, value: str) -> pd.DataFrame:
    """rep-averaged per-prompt value, columns = (draft, gamma)."""
    return df.groupby(["prompt_id", "draft", "gamma"])[value].mean().unstack(["draft", "gamma"])


def agg_bench(C: Ctx) -> list[str]:
    md = ["## Steps 2 and 6 - speculative execution", ""]
    s2 = load_bench(C, "s2_rep*.jsonl")
    s6 = load_bench(C, "s6_rep*.jsonl")
    f6 = load_bench(C, "s6_fixed64_rep*.jsonl")
    um = load_bench(C, "s6_unmerged.jsonl")
    allb = pd.concat([x for x in (s2, s6, f6, um) if len(x)], ignore_index=True) if any(len(x) for x in (s2, s6, f6, um)) else pd.DataFrame()
    if not len(allb):
        return md + ["(no benchmark results)", ""]
    allb.drop(columns=["spec_text", "to_text"]).to_csv(C.out / "bench_per_prompt.csv", index=False)
    ct = cond_table(allb)
    C.csv(ct, "bench_conditions.csv")
    C.csv(cond_table(allb, ("bench", "rep", "draft", "gamma")), "bench_conditions_by_rep.csv")
    cr = cost_rows(allb)
    C.csv(cr, "cost_model.csv")
    cols = ["bench", "draft", "gamma", "prompts", "acc_per_examined", "acc_per_proposed", "mean_accepted_per_verification",
            "target_passes_per_token", "draft_passes_per_token", "spec_tok_s", "target_only_tok_s", "mean_prompt_speedup",
            "decode_speedup_pooled", "eos_frac_spec", "truncated_frac_spec", "peak_alloc_gb_pair_derived"]
    md += ["Per condition (rows = prompt x repetition; adjacent target-only run per row; s2 = Step 2 pre-distillation baseline, "
           "s6 = Step 6 counterbalanced benchmark, s6f = fixed-64-token diagnostic with EOS ignored, s6_unmerged = PEFT "
           "wrapper timing). Peak memory = weights of target + this draft + measured incremental peak.", "",
           md_table(ct[cols]), "", "Cost model (c, v_gamma from the per-round timers and the adjacent target-only step; "
           "alpha = accepted / examined):", "", md_table(cr), ""]
    # time decomposition (ms per output token)
    dec = []
    for key, x in allb.groupby(["bench", "draft", "gamma"]):
        n = x.n_spec.sum()
        dec.append({"bench": key[0], "draft": key[1], "gamma": key[2], "path": "speculative",
                    **{k: x[f"spec_{k}"].sum() / n * 1e3 for k in ("prefill", "draft_proposal", "target_verification", "acceptance_sampling", "cache_rollback", "host")},
                    "total_ms_per_token": x.spec_total.sum() / n * 1e3})
        m = x.n_to.sum()
        dec.append({"bench": key[0], "draft": key[1], "gamma": key[2], "path": "target_only (adjacent)",
                    "prefill": x.to_prefill.sum() / m * 1e3, "target_verification": x.to_target_step.sum() / m * 1e3,
                    "acceptance_sampling": x.to_sampling.sum() / m * 1e3, "host": x.to_host.sum() / m * 1e3,
                    "total_ms_per_token": x.to_total.sum() / m * 1e3})
    dd = pd.DataFrame(dec).fillna(0.0)
    C.csv(dd, "time_decomposition.csv")
    md += ["Time decomposition, ms per output token (target-only: target forward listed under target_verification, sampling "
           "under acceptance_sampling):", "", md_table(dd), ""]
    plt = _plt()
    sub = dd[dd.bench == ("s6" if len(s6) else "s2")]
    sub = sub[(sub.path == "speculative") | ((sub.path != "speculative") & (sub.draft == "original"))]
    labels = [f"{r.draft} g{r.gamma}" if r.path == "speculative" else f"target-only (g{r.gamma} pairs)" for r in sub.itertuples()]
    parts = ["prefill", "draft_proposal", "target_verification", "acceptance_sampling", "cache_rollback", "host"]
    pc = ["#bdbdbd", COL["off"], COL["original"], COL["on"], COL["target"], "#7f7f7f"]
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(sub) + 1.4))
    left = np.zeros(len(sub))
    for k, c in zip(parts, pc):
        ax.barh(range(len(sub)), sub[k], left=left, color=c, edgecolor="white", linewidth=1, label=k.replace("_", " "))
        left += sub[k].values
    ax.set_yticks(range(len(sub)), labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("ms per output token (64-token cap, EOS-aware)")
    ax.set_title("Per-token time decomposition (target-only: target forward / sampling)", fontsize=9)
    h, l_ = ax.get_legend_handles_labels()
    fig.legend(h, l_, ncol=6, fontsize=7, loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(C.figs / "bench_time_decomposition.png", bbox_inches="tight")
    plt.close(fig)
    # measured vs projected speedup
    c6 = cr[cr.bench == ("s6" if len(s6) else "s2")]
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for r in c6.itertuples():
        open_ = str(r.draft).endswith("6305")
        ax.plot(r.S_hat, r.S_measured_decode, "o" if r.gamma == 2 else "^", color=dcol(r.draft), ms=8,
                mfc="white" if open_ else dcol(r.draft), mew=1.6)
    lo = min(c6.S_hat.min(), c6.S_measured_decode.min()) * 0.97
    hi = max(c6.S_hat.max(), c6.S_measured_decode.max(), 1.0) * 1.02
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
    ax.axhline(1.0, color=INK2, lw=0.8)
    ax.set_xlabel("projected S_hat (alpha, c, v_gamma)")
    ax.set_ylabel("measured steady-decode speedup")
    ax.set_title("Measured vs projected speedup (dashed: y = x)", fontsize=9)
    hd = [Line2D([], [], color=COL[k], marker="s", ls="none", ms=7, label=l) for k, l in
          (("original", "original draft"), ("off", "off-policy"), ("on", "on-policy"))]
    hd += [Line2D([], [], color=INK2, marker="o", ls="none", ms=7, label="gamma 2"),
           Line2D([], [], color=INK2, marker="^", ls="none", ms=7, label="gamma 4"),
           Line2D([], [], color=INK2, marker="o", ls="none", ms=7, mfc="white", label="seed 6305 (open)")]
    ax.legend(handles=hd, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(C.figs / "bench_measured_vs_projected.png")
    plt.close(fig)
    md += ["Figures: `bench_time_decomposition.png`, `bench_measured_vs_projected.png`.", ""]
    # bootstrap CIs (s6, per prompt, rep-averaged)
    main = s6 if len(s6) else s2
    bt = []
    spd, acc = per_prompt(main, "speedup"), per_prompt(main, "acc_examined")
    for (dr, g) in spd.columns:
        bt.append({"comparison": f"{dr} g{g}: speedup (mean per-prompt tokens/s ratio)", **C.boot(np.mean, [spd[(dr, g)].dropna().values])})
        bt.append({"comparison": f"{dr} g{g}: acceptance accepted/examined (per-prompt mean)", **C.boot(np.nanmean, [acc[(dr, g)].values])})
    for g in sorted(main.gamma.unique()):
        if ("original", g) not in spd.columns:
            continue
        for dr in RUNS:
            if (dr, g) in spd.columns:
                bt.append({"comparison": f"{dr} - original, g{g}: speedup", **C.boot(lambda a, b: float(np.mean(a - b)), [spd[(dr, g)].values, spd[("original", g)].values])})
                ok = acc[[(dr, g), ("original", g)]].dropna()
                bt.append({"comparison": f"{dr} - original, g{g}: acceptance", **C.boot(lambda a, b: float(np.mean(a - b)), [ok[(dr, g)].values, ok[("original", g)].values])})
        for m in ("off", "on"):
            cs = [(f"{m}_s6304", g), (f"{m}_s6305", g)]
            if all(c in spd.columns for c in cs):
                bt.append({"comparison": f"{m} (seed mean) - original, g{g}: speedup",
                           **C.boot(lambda a, b, o: float(np.mean((a + b) / 2 - o)), [spd[cs[0]].values, spd[cs[1]].values, spd[("original", g)].values])})
                ok = acc[cs + [("original", g)]].dropna()
                bt.append({"comparison": f"{m} (seed mean) - original, g{g}: acceptance",
                           **C.boot(lambda a, b, o: float(np.mean((a + b) / 2 - o)), [ok[cs[0]].values, ok[cs[1]].values, ok[("original", g)].values])})
        cs = [(f"{m}_s{s}", g) for m in ("on", "off") for s in (6304, 6305)]
        if all(c in spd.columns for c in cs):
            bt.append({"comparison": f"on - off (seed means), g{g}: speedup",
                       **C.boot(lambda a, b, c_, d_: float(np.mean((a + b) / 2 - (c_ + d_) / 2)), [spd[c].values for c in cs])})
            ok = acc[cs].dropna()
            bt.append({"comparison": f"on - off (seed means), g{g}: acceptance",
                       **C.boot(lambda a, b, c_, d_: float(np.mean((a + b) / 2 - (c_ + d_) / 2)), [ok[c].values for c in cs])})
    btd = pd.DataFrame(bt)
    C.csv(btd, "bench_bootstrap.csv")
    md += [f"Paired bootstrap over prompts ({C.B:,} resamples, 95 % percentile CI, repetitions averaged per prompt):", "",
           md_table(btd[["comparison", "estimate", "ci_low", "ci_high", "n_prompts"]]), ""]
    # workload and output-length breakdowns (Step 7)
    wl = cond_table(main, ("draft", "gamma", "domain"))
    C.csv(wl, "bench_by_domain.csv")
    main = main.assign(len_bin=pd.cut(main.n_spec, [0, 8, 32, 64], labels=["1-8", "9-32", "33-64"]))
    lb = cond_table(main, ("draft", "gamma", "len_bin"))
    C.csv(lb, "bench_by_output_length.csv")
    md += ["By workload:", "", md_table(wl[["draft", "gamma", "domain", "prompts", "acc_per_examined", "mean_accepted_per_verification",
                                              "target_passes_per_token", "mean_prompt_speedup", "eos_frac_spec", "mean_tokens_spec"]]), "",
           "By actual output length (speculative run):", "", md_table(lb[["draft", "gamma", "len_bin", "rows", "acc_per_examined",
                                                                           "target_passes_per_token", "mean_prompt_speedup"]]), ""]
    # expected (bank) vs measured (trajectory) acceptance
    p = C.root / "dist" / "per_prefix.parquet"
    if p.exists():
        d = pd.read_parquet(p)
        e = d[(d.bank == "teacher") & (d.position <= 64)].groupby(["draft", "domain"]).exp_acc.mean().rename("expected_acc_teacher_bank_pos1_64")
        mm = main.groupby(["draft", "gamma", "domain"]).apply(lambda x: x.accepted.sum() / x.examined.sum(), include_groups=False).rename("measured_acc_per_examined")
        ev = mm.reset_index().merge(e.reset_index(), on=["draft", "domain"], how="left")
        C.csv(ev, "expected_vs_measured_acceptance.csv")
        md += ["Expected acceptance (1 - TV on the teacher bank, positions 1-64) vs measured accepted/examined on the "
               "speculative trajectories:", "", md_table(ev), ""]
        fig, ax = plt.subplots(figsize=(5, 4))
        mk = {"math": "o", "familiar": "s", "shifted": "D"}
        for r in ev.itertuples():
            ax.plot(r.expected_acc_teacher_bank_pos1_64, r.measured_acc_per_examined, mk[r.domain], color=dcol(r.draft),
                    ms=7 if r.gamma == 2 else 5, mfc="none" if r.gamma == 4 else dcol(r.draft))
        lo = np.nanmin(ev[["expected_acc_teacher_bank_pos1_64", "measured_acc_per_examined"]].values) - 0.02
        ax.plot([lo, 1], [lo, 1], color=INK2, ls="--", lw=1)
        ax.set_xlabel("expected acceptance on teacher bank (1 - TV)")
        ax.set_ylabel("measured accepted / examined")
        ax.set_title("Bank expectation vs trajectories\n(o math, s familiar, D shifted; filled g2, open g4)", fontsize=9)
        fig.tight_layout()
        fig.savefig(C.figs / "expected_vs_measured_acceptance.png")
        plt.close(fig)
        md += ["Figure: `expected_vs_measured_acceptance.png`.", ""]
    # microbenchmarks / warm setup
    mrows = []
    for f in ("s2_micro.jsonl", "s6_unmerged_micro.jsonl"):
        q = C.root / "bench" / f
        if q.exists():
            mrows += [dict(r, file=f) for r in read_jsonl(q)]
    if mrows:
        mb = pd.DataFrame(mrows)
        tgt = mb[mb.model == "target"].set_index("prompt_len")
        if len(tgt):
            for k in (1, 2, 3, 4, 5):
                if f"verify_{k}_s" in mb:
                    mb[f"v_tokens{k}_rel"] = mb.apply(lambda r: r[f"verify_{k}_s"] / tgt.decode_step_s.get(r.prompt_len, np.nan), axis=1)
            mb["c_rel_to_target_step"] = mb.apply(lambda r: r.decode_step_s / tgt.decode_step_s.get(r.prompt_len, np.nan), axis=1)
        C.csv(mb, "microbench.csv")
        md += ["Isolated per-call costs (median, synchronised; verify_k = one pass over k new tokens; *_rel = relative to the "
               "target's single-token step at the same prompt length):", "", md_table(mb.drop(columns=["file"])), ""]
    warm = []
    for q in sorted((C.root / "bench").glob("*_warmup.json")):
        w = read_json(q)
        for r in w["warmup"]:
            warm.append({"file": q.stem, **r})
    if warm:
        C.csv(pd.DataFrame(warm), "bench_warmup.csv")
    rm = C.root / "checks" / "real_model_checks.json"
    return md


# ============================================================================= standalone accuracy
def agg_standalone(C: Ctx) -> list[str]:
    md = ["## Step 7 - standalone accuracy (each model on its own, T = 1, caps 512 math / 32 short)", ""]
    p = C.root / "standalone" / "standalone.jsonl"
    if not p.exists():
        return md + ["(no standalone results)", ""]
    s = pd.DataFrame(read_jsonl(p))
    g = s.groupby(["model", "domain"])
    t = pd.DataFrame({"n": g.size(), "accuracy": g.correct.mean(), "truncated": g.truncated.mean(), "unextractable": g.unextractable.mean(),
                      "format_compliant": g.apply(lambda x: x["format_compliant"].mean() if "format_compliant" in x and x["format_compliant"].notna().any() else np.nan, include_groups=False),
                      "contains_answer": g.apply(lambda x: x["contains_answer"].mean() if "contains_answer" in x and x["contains_answer"].notna().any() else np.nan, include_groups=False),
                      "mean_tokens": g.n_tokens.mean()}).reset_index()
    order = ["target", *DRAFTS]
    t["model"] = pd.Categorical(t.model, order, ordered=True)
    t = t.sort_values(["model", "domain"])
    C.csv(t, "standalone_accuracy.csv")
    md += ["Accuracy pooled over repetitions; math = last \\boxed{} / last number vs the GSM8K answer; short form = exact "
           "match after stripping whitespace, quotes and one trailing period; format_compliant = output is exactly one "
           "month name / integer / two-letter code.", "", md_table(t), ""]
    pp = s.groupby(["prompt_id", "model"]).correct.mean().unstack("model")
    rows = []
    for m in RUNS + ["target"]:
        if m in pp and "original" in pp:
            rows.append({"comparison": f"{m} - original (all 120)", **C.boot(lambda a, b: float(np.mean(a - b)), [pp[m].values, pp["original"].values])})
    dom = s.groupby("prompt_id").domain.first()
    for m in RUNS:
        for dname in DOMAINS:
            ids = dom[dom == dname].index
            if m in pp and "original" in pp and len(ids):
                rows.append({"comparison": f"{m} - original ({dname})", **C.boot(lambda a, b: float(np.mean(a - b)), [pp.loc[ids, m].values, pp.loc[ids, "original"].values])})
    if rows:
        C.csv(pd.DataFrame(rows), "standalone_bootstrap.csv")
        md += ["Paired bootstrap of accuracy differences (per prompt, repetitions averaged):", "",
               md_table(pd.DataFrame(rows)[["comparison", "estimate", "ci_low", "ci_high", "n_prompts"]]), ""]
    return md


# ============================================================================= amortisation and qualitative
def agg_amortise(C: Ctx) -> list[str]:
    md = ["## Step 7 - deployment break-even including distillation and merge cost", ""]
    dc, s6 = C.out / "distill_costs.csv", load_bench(C, "s6_rep*.jsonl")
    if not dc.exists() or not len(s6):
        return md + ["(needs distill_costs.csv and the s6 benchmark)", ""]
    cost = pd.read_csv(dc).set_index("run")
    rows = []
    s6 = s6.assign(norm_save=s6.n_spec * (s6.to_total / s6.n_to - s6.spec_total / s6.n_spec), spec_per_tok=s6.spec_total / s6.n_spec)
    per = s6.groupby(["prompt_id", "draft", "gamma"])[["spec_total", "to_total", "norm_save", "spec_per_tok", "n_spec"]].mean()
    for g in sorted(s6.gamma.unique()):
        o = per.xs(("original", g), level=("draft", "gamma"))
        for run in RUNS:
            if run not in cost.index:
                continue
            x = per.xs((run, g), level=("draft", "gamma"))
            save_raw = float((x.to_total - x.spec_total).mean())
            save_norm = float(x.norm_save.mean())
            save_vs_orig = float((x.n_spec * (o.spec_per_tok.reindex(x.index) - x.spec_per_tok)).mean())
            up = float(cost.loc[run, "total_with_merge_s"])
            rows.append({"run": run, "gamma": g, "upfront_s (train + teacher pool + rollouts + merge)": up,
                         "saving_per_request_vs_target_only_s (length-normalised)": save_norm,
                         "saving_per_request_vs_target_only_s (raw paired runs)": save_raw,
                         "saving_per_request_vs_original_draft_s (length-normalised)": save_vs_orig,
                         "requests_to_break_even_vs_target_only": up / save_norm if save_norm > 0 else np.nan,
                         "requests_to_break_even_vs_original_draft": up / save_vs_orig if save_vs_orig > 0 else np.nan,
                         "original_draft_saving_vs_target_only_s (length-normalised)": float(o.norm_save.mean())})
    am = pd.DataFrame(rows)
    C.csv(am, "amortisation.csv")
    md += ["Per request = one EOS-aware 64-token-cap generation of the Step 6 benchmark (mean over the 120 prompts, "
           "repetitions averaged). Length-normalised saving = tokens emitted by the speculative run x (target-only minus "
           "speculative time per token), which removes the different output lengths of the two paired runs; the raw "
           "difference of the paired request times is also listed. NaN = no saving (never breaks even). Distillation "
           "cost counted on one T4.", "", md_table(am), ""]
    return md


QUAL_RULE = ("first GSM8K, first familiar and first shifted test prompt (manifest order); Step 6 repetition 0, gamma 4: "
             "the adjacent target-only output paired with the original draft, and the speculative outputs with the original, "
             "off_s6304 and on_s6304 drafts; standalone repetition 0 outputs of the target, original, off_s6304 and on_s6304; "
             "plus the first test prompt (manifest order) whose standalone correctness differs between original and on_s6304.")


def agg_qualitative(C: Ctx) -> list[str]:
    md = ["## Representative matched-prompt continuations", "", f"Selection rule: {QUAL_RULE}", ""]
    s6 = load_bench(C, "s6_rep*.jsonl")
    sp = C.root / "standalone" / "standalone.jsonl"
    st = pd.DataFrame(read_jsonl(sp)) if sp.exists() else pd.DataFrame()
    rows = []
    if len(s6):
        firsts = s6.sort_values("j").groupby("domain").prompt_id.first().to_dict()
        for dom in DOMAINS:
            pid = firsts.get(dom)
            if pid is None:
                continue
            x = s6[(s6.prompt_id == pid) & (s6.rep == 0) & (s6.gamma == s6.gamma.max())]
            o = x[x.draft == "original"]
            if len(o):
                rows.append({"prompt_id": pid, "domain": dom, "source": "target-only (adjacent to original g4)", "text": o.iloc[0].to_text})
            for dr in ("original", "off_s6304", "on_s6304"):
                y = x[x.draft == dr]
                if len(y):
                    r = y.iloc[0]
                    rows.append({"prompt_id": pid, "domain": dom, "source": f"speculative {dr} g{r.gamma} (acc {r.acc_examined:.2f}, {r.n_spec} tok)", "text": r.spec_text})
            if len(st):
                for m in ("target", "original", "off_s6304", "on_s6304"):
                    y = st[(st.prompt_id == pid) & (st.model == m) & (st.rep == 0)]
                    if len(y):
                        rows.append({"prompt_id": pid, "domain": dom, "source": f"standalone {m} (correct={bool(y.iloc[0].correct)}, {y.iloc[0].n_tokens} tok)", "text": y.iloc[0].text})
    if len(st) and {"original", "on_s6304"} <= set(st.model):
        a = st[(st.model == "original") & (st.rep == 0)].set_index("prompt_id")
        b = st[(st.model == "on_s6304") & (st.rep == 0)].set_index("prompt_id")
        diff = [pid for pid in a.sort_values("j").index if pid in b.index and bool(a.loc[pid, "correct"]) != bool(b.loc[pid, "correct"])]
        if diff:
            pid = diff[0]
            for m, z in (("original", a), ("on_s6304", b)):
                rows.append({"prompt_id": pid, "domain": z.loc[pid, "domain"], "source": f"standalone {m} (correct={bool(z.loc[pid, 'correct'])}; gold {z.loc[pid, 'gold']})", "text": z.loc[pid, "text"]})
    q = pd.DataFrame(rows)
    if len(q):
        C.csv(q, "qualitative.csv")
        q2 = q.copy()
        q2["text"] = q2.text.fillna("").str.slice(0, 300)
        md += [md_table(q2), "", "(texts cut at 300 characters here; full texts in `summary/qualitative.csv`)", ""]
    return md


def main():
    C = Ctx()
    md = [f"# Task 3 summary ({C.root.name})", "",
          "All numbers below are computed by `python -m pa4.task3.aggregate` from the files under "
          f"`results/{C.root.name}/`; CSVs next to this file hold the complete tables.", ""]
    for f in (agg_sampler, agg_distill, agg_dist, agg_bench, agg_standalone, agg_amortise, agg_qualitative):
        try:
            md += f(C)
        except Exception as e:  # keep the other sections
            import traceback

            traceback.print_exc()
            md += [f"({f.__name__} failed: {e!r})", ""]
    (C.out / "summary.md").write_text("\n".join(md) + "\n")
    print("wrote", C.out / "summary.md", "and", C.figs)


if __name__ == "__main__":
    main()
