"""Full-run time estimate from a dry run (results/task3_dryrun):  python -m pa4.task3.estimate [results dir]

Per job, the dry-run duration is scaled to the full workload (per-prompt / per-token / per-batch rates measured in
the dry run), then the two-worker queue (priorities, role restrictions, dependencies of pipeline.py) is simulated.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from pa4.common.paths import RESULTS
from pa4.common.runlog import read_jsonl
from pa4.task3 import pipeline as PL

FULL_DOMAIN = {"math": 60, "familiar": 30, "shifted": 30}


def _bench_rate(rows):
    """mean seconds per (prompt, condition) by domain: spec + adjacent target-only."""
    out = {}
    for d in FULL_DOMAIN:
        v = [r["spec"]["t_total"] + r["target_only"]["t_total"] for r in rows if r["domain"] == d]
        out[d] = float(np.mean(v)) if v else None
    return out


def estimate(root: Path) -> dict:
    st = {p.stem: json.loads(p.read_text()) for p in (root / "_status").glob("*.done")}
    dur = {}
    sec = lambda j: st.get(j, {}).get("seconds", 0.0)
    dur["validate"] = sec("validate")
    dur["s2_micro"] = sec("s2_micro") * 16
    for j, f, nconds in [("s2_bench_r0", "s2_rep0", 2), ("s2_bench_r1", "s2_rep1", 2), ("s6_r0", "s6_rep0", 10), ("s6_r1", "s6_rep1", 10)]:
        p = root / "bench" / f"{f}.jsonl"
        if p.exists():
            rows = read_jsonl(p)
            r = _bench_rate(rows)
            per_prompt = sum(FULL_DOMAIN[d] * (r[d] or r["math"] or 0) for d in FULL_DOMAIN) * nconds
            dur[j] = per_prompt + 60
    for j, f in [("s6f_r0", "s6_fixed64_rep0"), ("s6f_r1", "s6_fixed64_rep1"), ("s6_unmerged", "s6_unmerged")]:
        p = root / "bench" / f"{f}.jsonl"
        if p.exists():
            rows = read_jsonl(p)
            n = len({r["prompt_id"] for r in rows})
            dur[j] = sec(j) * 24 / max(n, 1)
    for b in ("bank_teacher", "bank_original_draft"):
        dur[b] = sec(b) * 4.5
    p = root / "banks" / "exact_spec_original_gamma4.jsonl"
    if p.exists():
        rows = read_jsonl(p)
        r = {d: np.mean([x["seconds"] for x in rows if x["domain"] == d] or [0]) for d in FULL_DOMAIN}
        dur["bank_spec"] = float(sum(FULL_DOMAIN[d] * r[d] for d in FULL_DOMAIN))
    for run in PL.RUNS:
        rp = root / "train" / run / "resources.json"
        if rp.exists():
            res = json.loads(rp.read_text())
            s = res["seconds"]
            t = (s["student_rollout"] + s["teacher_scoring"] + s["student_forward_backward"] + s["optimizer_step"]) * 50
            if run.startswith("off"):
                pool = read_jsonl(root / "train" / f"pool_{run.split('_')[1]}.jsonl")
                bm = sum({x["batch_seconds"] for x in pool if x["cat"] == "math"})
                bs = sum({x["batch_seconds"] for x in pool if x["cat"] == "short"})
                t += bm * 10 + bs * 3
            dur[f"train_{run}"] = t + 30
        dur[f"merge_{run}"] = sec(f"merge_{run}")
        dur[f"bank_own_{run}"] = sec(f"bank_own_{run}") * 4.5
    dur["standalone"] = sec("standalone") * 3
    dur["dist_eval"] = sec("dist_eval") * 17
    # simulate the two-worker queue
    J = PL.job_table({})
    done_at, t = {}, [0.0, 0.0]
    remaining = set(J)
    order = {r: PL.PRIORITY[r] + PL.TAIL[r] + [j for j in J if j not in PL.PRIORITY[r] + PL.TAIL[r]] for r in (0, 1)}
    while remaining:
        w = 0 if t[0] <= t[1] else 1
        pick = None
        for j in order[w]:
            deps, role = J[j]
            if j in remaining and (role is None or role == w) and all(d in done_at and done_at[d] <= t[w] for d in deps):
                pick = j
                break
        if pick is None:
            pend = [done_at[d] for j in remaining for d in J[j][0] if d in done_at and done_at[d] > t[w]]
            if pend:
                t[w] = min(pend)
                continue
            if any((J[j][1] in (None, w)) for j in remaining):
                t[w] = max(t)  # wait for the other worker
                if t[0] == t[1]:
                    t[w] += 1
                continue
            t[w] = float("inf")
            if all(x == float("inf") for x in t):
                break
            continue
        remaining.discard(pick)
        t[w] += dur.get(pick, 0.0)
        done_at[pick] = t[w]
    wall = max(v for v in done_at.values())
    return {"job_seconds_estimate": {k: round(v) for k, v in dur.items()}, "wall_hours_two_workers": wall / 3600,
            "gpu_hours_total": sum(dur.values()) / 3600, "finish_order": sorted(done_at, key=done_at.get),
            "note": "plus ~10 min parent setup (model download, CPU checks, toy chi-square, bank-script probe)"}


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS / "task3_dryrun"
    if not root.is_absolute():
        root = RESULTS.parent / root if (RESULTS.parent / root).exists() else RESULTS / root.name
    e = estimate(root)
    print(json.dumps(e, indent=1))


if __name__ == "__main__":
    main()
