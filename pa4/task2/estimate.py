"""Print a full-run time estimate from a Task 2 dry run (results/task2_dryrun).  python -m pa4.task2.estimate ab|c"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from pa4.common.paths import RESULTS
from pa4.common.runlog import load_config

FULL_A_LENGTHS = [256, 512, 1024, 2048, 4096, 8192]


def ab(root: Path):
    cfg = load_config(Path(__file__).resolve().parents[2] / "configs" / "task2" / "task2.yaml")
    st = {p.stem: json.loads(p.read_text()) for p in (root / "_status").glob("*.done")}
    print("finished jobs:", len(st))
    a = st.get("a_ops", {}).get("seconds")
    sw = st.get("b_sweep", {}).get("seconds")
    rt = st.get("b_runtime", {}).get("seconds")
    print(f"Part A dry run {a and round(a)} s, sweep {sw and round(sw)} s, runtime {rt and round(rt)} s")
    dry_L = cfg["dry_run"]["part_a"]["lengths"]
    fac_L = sum(l * l for l in FULL_A_LENGTHS) / sum(l * l for l in dry_L)
    fac_rep = (cfg["part_a"]["reps"] + cfg["part_a"]["warmup"] + 2) / (cfg["dry_run"]["part_a"]["reps"] + cfg["dry_run"]["part_a"]["warmup"] + 2)
    a_full = (a or 0) * fac_L * fac_rep * 0.8
    print(f"  -> Part A full estimate ~{a_full / 60:.0f} min (x{fac_L:.2f} lengths, x{fac_rep:.1f} reps)")
    per_mech = {}
    for p in sorted((root / "b").glob("*/seed*/resources.json")):
        r = json.loads(p.read_text())
        per_mech[r["mechanism"]] = r["ms_per_update_mean"]
        print(f"  {p.parent.parent.name}: {r['ms_per_update_mean']:.1f} ms/update, peak {r.get('peak_allocated_gb', 0):.2f} GB, "
              f"stream {r['stream_seconds']:.0f} s, test eval {r['test_eval_seconds']:.1f} s")
    for p in sorted((root / "b").glob("*/seed*/metrics.json")):
        m = json.loads(p.read_text())
        K = m["K_train"]
        print(f"  {m['run']}: test K{K} near/far/mixed "
              f"{m['test'][f'K{K}_near']['acc']:.3f}/{m['test'][f'K{K}_far']['acc']:.3f}/{m['test'][f'K{K}_mixed']['acc']:.3f}")
    if per_mech:
        tot = 0.0
        for run, (mech, K, reg) in cfg["part_b"]["runs"].items():
            ms = per_mech.get(mech, max(per_mech.values()))
            tot += 3 * (ms * 4500 / 1e3 + 60 + 30)  # + stream generation + evaluation
        print(f"  -> 42 training runs ~{tot / 60:.0f} GPU-min; with 2 GPUs and Part A on GPU 0: "
              f"~{(tot + a_full + 3 * (sw or 0) + (rt or 0)) / 2 / 60:.0f} min wall")


def c(root: Path):
    st = {p.stem: json.loads(p.read_text()) for p in (root / "_status").glob("*.done")}
    for k, v in sorted(st.items()):
        print(f"{k}: {v.get('seconds', 0):.0f} s")
    for p in sorted((root / "c").glob("prompts_worker*.jsonl")):
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        if rows:
            per = sum(r["seconds_total"] for r in rows) / len(rows)
            print(f"{p.name}: {len(rows)} prompts, {per:.1f} s/prompt -> 90 prompts per GPU ~{90 * per / 60:.0f} min")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "ab"
    root = RESULTS / (sys.argv[2] if len(sys.argv) > 2 else "task2_dryrun")
    {"ab": ab, "c": c}[which](root)
