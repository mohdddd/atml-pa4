"""Task 2 Parts A + B pipeline (Kaggle notebooks 20 / 21).

    python -m pa4.task2.pipeline_ab run          # data check, then one worker per GPU, then aggregate + push
    python -m pa4.task2.pipeline_ab worker --role 0|1
    python -m pa4.task2.pipeline_ab aggregate

Before any training the parent process runs the supplied MQAR generator self-check and validator and our own
invariant re-checks (results/task2/b/data_check.json); a failure stops the pipeline.
Worker 0 first runs the GPU-timing jobs alone on its device, sequentially: Part A (correctness + benchmark),
the Part B forward-only sweep and the per-mechanism runtime table. Both workers then claim MQAR training jobs
(14 configurations x 3 seeds = 42 runs) from one shared queue (file-locked claims, one job at a time per GPU).
Finished jobs leave results/task2/_status/<job>.done and are pushed to GitHub; a rerun skips them.
Deadline guard: no new job starts within 15 min of $PA4_DEADLINE.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback

import torch

from pa4.common.envinfo import env_report
from pa4.common.gitsync import push
from pa4.common.paths import REPO, WORK
from pa4.common.runlog import save_config, write_json, write_jsonl
from pa4.common.seed import set_seed
from pa4.task2 import config, part_a, part_b
from pa4.task2 import mqar

SOLO_JOBS = ["a_ops", "b_sweep", "b_runtime"]
GUARD_S = 15 * 60


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def train_jobs(cfg):
    """Ordered: biggest K first, so the long-tail jobs do not start last."""
    runs = sorted((r for r in cfg["part_b"]["runs"] if r != cfg["part_b"]["b3"]["name"]),  # B3 runs in pipeline_c
                  key=lambda r: (-cfg["part_b"]["runs"][r][1], r))
    return [(f"b_{r}_s{s}", r, s) for s in cfg["part_b"]["train"]["seeds"] for r in runs]


def all_jobs(cfg):
    return SOLO_JOBS + [j for j, _, _ in train_jobs(cfg)]


class Ctx:
    def __init__(self, role: int):
        self.role = role
        self.cfg = config.load()
        set_seed(self.cfg["seed"])
        self.dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.root = config.results_root()
        self.status = self.root / "_status"
        self.status.mkdir(parents=True, exist_ok=True)
        self.session = os.environ.get("PA4_SESSION_START", str(os.getppid()))
        self.deadline = float(os.environ.get("PA4_DEADLINE", "inf"))
        self.tag = "task2" + ("_dryrun" if self.cfg["is_dry_run"] else "")

    def done(self, job):
        return (self.status / f"{job}.done").exists()

    def mark(self, job, seconds, paths, extra=None):
        write_json(self.status / f"{job}.done", {"seconds": seconds, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                 "worker": self.role, "gpu": _gpu_name(), **(extra or {})})
        (self.status / f"{job}.claim").unlink(missing_ok=True)
        push([*paths, self.status / f"{job}.done"], f"{self.tag}: {job}")

    def claim(self, job) -> bool:
        """Atomically claim a job for this session (stale claims from an earlier session are taken over)."""
        with open(self.status / ".claims.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            if self.done(job):
                return False
            c = self.status / f"{job}.claim"
            if c.exists():
                try:
                    info = json.loads(c.read_text())
                except Exception:
                    info = {}
                if info.get("session") == self.session:
                    return False
            c.write_text(json.dumps({"session": self.session, "worker": self.role, "pid": os.getpid(),
                                     "time": time.strftime("%H:%M:%S")}))
            return True

    def time_ok(self, what):
        if time.time() > self.deadline - GUARD_S:
            log(f"deadline close: not starting {what}")
            return False
        return True


def _gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def solo_job(ctx: Ctx, job: str):
    cfg, root = ctx.cfg, ctx.root
    t0 = time.time()
    if job == "a_ops":
        d = root / "a"
        info = part_a.run(cfg, ctx.dev, d, deadline=ctx.deadline - GUARD_S)
        write_json(d / "resources.json", {**info, "gpu": _gpu_name(), "torch": torch.__version__,
                                          "cuda": torch.version.cuda})
        save_config(d / "config_resolved.yaml", {"part_a": cfg["part_a"], "seed": cfg["seed"]})
        paths = [d]
    elif job == "b_sweep":
        rows = part_b.sweep(cfg, ctx.dev)
        write_jsonl(root / "b" / "sweep.jsonl", rows)
        paths = [root / "b" / "sweep.jsonl"]
    elif job == "b_runtime":
        rows = part_b.runtime(cfg, ctx.dev)
        write_jsonl(root / "b" / "runtime.jsonl", rows)
        paths = [root / "b" / "runtime.jsonl"]
    else:
        raise ValueError(job)
    ctx.mark(job, time.time() - t0, paths)


def worker(role: int) -> int:
    ctx = Ctx(role)
    log(f"worker {role} on {_gpu_name()} (session {ctx.session}); results -> {ctx.root}")
    write_json(ctx.root / f"run_info_ab_worker{role}.json", {"env": env_report(), "torch": torch.__version__,
                                                             "gpu": _gpu_name(), "dry_run": ctx.cfg["is_dry_run"]})
    if role == 0:
        for job in SOLO_JOBS:
            if ctx.done(job) or not ctx.time_ok(job):
                continue
            if ctx.claim(job):
                log(f"=== {job} ===")
                solo_job(ctx, job)
    test_cells = mqar.frozen_cells("test", ctx.cfg["part_b"]["eval"]["test_per_cell"])
    dev_cells = mqar.frozen_cells("development", ctx.cfg["part_b"]["eval"]["dev_per_cell"])
    for job, run, seed in train_jobs(ctx.cfg):
        if ctx.done(job):
            continue
        if not ctx.time_ok(job):
            return 3
        if not ctx.claim(job):
            continue
        log(f"=== {job} ===")
        t0 = time.time()
        try:
            part_b.train_job(ctx.cfg, run, seed, ctx.root / "b", ctx.dev, test_cells, dev_cells, deadline=ctx.deadline)
        except TimeoutError:
            log(f"{job}: stopped by the deadline (will rerun from scratch next session)")
            return 3
        ctx.mark(job, time.time() - t0, [ctx.root / "b" / run / f"seed{seed}"])
    push([ctx.root / f"run_info_ab_worker{role}.json"], f"{ctx.tag}: run info worker {role}")
    return 0


def run():
    cfg = config.load()
    root = config.results_root()
    logs = WORK / "task2_logs"
    logs.mkdir(parents=True, exist_ok=True)
    tag = "task2" + ("_dryrun" if cfg["is_dry_run"] else "")
    (root / "b").mkdir(parents=True, exist_ok=True)
    log("MQAR data check (supplied generator self-check + validator + our invariants) ...")
    dc = part_b.data_check(cfg, root / "b")
    log("data check passed:", dc["generator_selfcheck"]["stdout_tail"][-1])
    write_json(root / "b" / "theory.json", part_b.theory(cfg))
    save_config(root / "config_resolved_ab.yaml", cfg)
    push([root / "b" / "data_check.json", root / "b" / "theory.json", root / "config_resolved_ab.yaml"], f"{tag}: MQAR data check")
    ngpu = torch.cuda.device_count()
    if ngpu >= 2:
        procs = []
        for i in range(2):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i))
            f = open(logs / f"ab_worker{i}.log", "a")
            procs.append(subprocess.Popen([sys.executable, "-u", "-m", "pa4.task2.pipeline_ab", "worker", "--role", str(i)],
                                          env=env, stdout=f, stderr=subprocess.STDOUT, cwd=REPO))
        while any(p.poll() is None for p in procs):
            time.sleep(60)
            st = root / "_status"
            log(f"done {len(list(st.glob('*.done')))}/{len(all_jobs(cfg))}; running:",
                sorted(x.stem for x in st.glob("*.claim")))
        codes = [p.returncode for p in procs]
    else:
        codes = [subprocess.run([sys.executable, "-u", "-m", "pa4.task2.pipeline_ab", "worker", "--role", "0"], cwd=REPO).returncode]
    log("worker exit codes:", codes)
    try:
        from pa4.task2 import aggregate

        aggregate.main(parts=("a", "b"))
        push([root / "summary", REPO / "figures" / root.name], f"{tag}: A+B summary and figures")
    except Exception:
        traceback.print_exc()
    done = all((root / "_status" / f"{j}.done").exists() for j in all_jobs(cfg))
    if done:
        write_json(root / "_status" / "ab_all.done", {"finished": time.strftime("%Y-%m-%d %H:%M:%S")})
        push([root / "_status"], f"{tag}: Parts A+B all jobs done")
    log("all A+B jobs done" if done else "NOT all jobs finished - rerun the notebook to continue")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "worker", "aggregate"])
    ap.add_argument("--role", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "run":
        run()
    elif a.cmd == "worker":
        sys.exit(worker(a.role))
    else:
        from pa4.task2 import aggregate

        aggregate.main(parts=("a", "b"))


if __name__ == "__main__":
    main()
