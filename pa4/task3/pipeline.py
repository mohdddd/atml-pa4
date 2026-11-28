"""Task 3 pipeline (Kaggle notebooks 30 = dry run, 31 = full run).

    python -m pa4.task3.pipeline run                # checks, then one worker per GPU, then aggregate + push
    python -m pa4.task3.pipeline worker --role 0|1
    python -m pa4.task3.pipeline aggregate

Parent (CPU, before any GPU timing): data checks, tokenizer / chat-template agreement (920 prompts), the toy
chi-square sampler validation, the probe of the supplied prefix-bank script; then two workers (CUDA_VISIBLE_DEVICES=0/1)
claim jobs from one shared queue (file-locked claims, dependencies, done markers in results/task3/_status/).
  validate          real-model split-prefill / rollback / self-draft checks (before any timing)
  s2_micro          isolated draft / target prefill, decode-step and verification costs at several prompt lengths
  s2_bench_r{0,1}   Step 2: original draft vs adjacent target-only, gamma 2 and 4, 120 prompts, 64-token cap
  bank_*            teacher / original-draft / exact-speculative (gamma 4) prefix banks
  train_<run>       off_policy (with its teacher pool) and on_policy, seeds 6304 / 6305
  merge_<run>       fresh FP16 backbone + merged LoRA, merged-vs-unmerged logits, HF Hub upload
  bank_own_<run>    each trained student's own-rollout bank (named merged checkpoint)
  standalone        standalone accuracy of the target, original and 4 merged drafts (2 reps)
  dist_eval         every draft on every bank (common prefixes), PIT consistency data
  s6_r{0,1}         Step 6 on GPU r only: 5 drafts x gamma {2, 4}, 120 prompts, 64-token cap, counterbalanced
  s6f_r{0,1}        fixed-64-token diagnostic (24 math prompts, EOS ignored for timing), GPU r only
  s6_unmerged       unmerged off_s6304 adapter vs its merged checkpoint (wrapper overhead), GPU 0
Deadline guard: no job starts (and long jobs stop at a checkpoint) within 15 min of $PA4_DEADLINE; rerun to resume.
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
from pathlib import Path

import pandas as pd
import torch

from pa4.common.envinfo import env_report
from pa4.common.gitsync import push
from pa4.common.paths import REPO, SCRATCH, WORK
from pa4.common.runlog import read_jsonl, save_config, write_json, write_jsonl
from pa4.common.seed import set_seed
from pa4.task3 import config
from pa4.task3 import data as D
from pa4.task3 import models as M

GUARD_S = 15 * 60
RUNS = config.RUNS
DRAFTS = ["original", *RUNS]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run_of(job: str) -> str:
    return job.split("_", 1)[1] if job.startswith(("train_", "merge_")) else job.replace("bank_own_", "")


def job_table(cfg) -> dict:
    """job -> (deps, role restriction or None)."""
    J = {"validate": ([], None), "s2_micro": (["validate"], None),
         "s2_bench_r0": (["validate"], None), "s2_bench_r1": (["validate"], None),
         "bank_teacher": (["validate"], None), "bank_original_draft": (["validate"], None),
         "bank_spec": (["validate"], None)}
    for r in RUNS:
        J[f"train_{r}"] = ([], None)
        J[f"merge_{r}"] = ([f"train_{r}"], None)
        J[f"bank_own_{r}"] = ([f"merge_{r}"], None)
    merges = [f"merge_{r}" for r in RUNS]
    J["standalone"] = (merges, None)
    J["dist_eval"] = (["bank_teacher", "bank_original_draft", "bank_spec", *[f"bank_own_{r}" for r in RUNS], *merges], None)
    for rr in (0, 1):
        J[f"s6_r{rr}"] = (merges + ["validate"], rr)
        J[f"s6f_r{rr}"] = (merges + ["validate"], rr)
    J["s6_unmerged"] = (["merge_off_s6304", "validate"], 0)
    return J


PRIORITY = {
    0: ["validate", "s2_micro", "bank_teacher", "bank_original_draft", "bank_spec", "s2_bench_r0", "s2_bench_r1",
        "train_off_s6304", "train_off_s6305", "train_on_s6305", "train_on_s6304"],
    1: ["train_on_s6304", "train_on_s6305", "train_off_s6305", "train_off_s6304", "s2_bench_r1", "s2_bench_r0",
        "bank_spec", "bank_teacher", "bank_original_draft"],
}
TAIL = {0: [*[f"merge_{r}" for r in RUNS], *[f"bank_own_{r}" for r in RUNS], "standalone", "dist_eval", "s6_r0", "s6f_r0", "s6_unmerged"],
        1: [*[f"merge_{r}" for r in RUNS[::-1]], *[f"bank_own_{r}" for r in RUNS[::-1]], "dist_eval", "standalone", "s6_r1", "s6f_r1"]}


class Worker:
    def __init__(self, role: int):
        self.role = role
        self.cfg = config.load()
        set_seed(self.cfg["seed"])
        self.dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.root = config.results_root()
        self.st = self.root / "_status"
        self.st.mkdir(parents=True, exist_ok=True)
        self.session = os.environ.get("PA4_SESSION_START", str(os.getppid()))
        self.deadline = float(os.environ.get("PA4_DEADLINE", "inf"))
        self.tag = self.root.name
        self.scratch = SCRATCH / self.tag
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.tok = M.load_tok(self.cfg, "target")
        self.P = D.load_prompts(self.cfg)
        self._target = self._orig = None
        self.jobs = job_table(self.cfg)
        self.uploads = []
        self.load_s = {}

    # ---------------------------------------------------------------- queue
    def done(self, j):
        return (self.st / f"{j}.done").exists()

    def claimed_live(self, j):
        c = self.st / f"{j}.claim"
        if not c.exists():
            return False
        try:
            return json.loads(c.read_text()).get("session") == self.session
        except Exception:
            return False

    def claim(self, j) -> bool:
        with open(self.st / ".claims.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            if self.done(j) or self.claimed_live(j):
                return False
            (self.st / f"{j}.claim").write_text(json.dumps({"session": self.session, "worker": self.role, "pid": os.getpid(),
                                                           "time": time.strftime("%H:%M:%S")}))
            return True

    def mark(self, j, seconds, paths, extra=None):
        write_json(self.st / f"{j}.done", {"seconds": seconds, "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "worker": self.role,
                                           "gpu": torch.cuda.get_device_name(0) if self.dev.type == "cuda" else "cpu", **(extra or {})})
        (self.st / f"{j}.claim").unlink(missing_ok=True)
        push([*paths, self.st / f"{j}.done"], f"{self.tag}: {j}")

    def order(self):
        base = PRIORITY[self.role] + TAIL[self.role]
        return base + [j for j in self.jobs if j not in base]

    def loop(self) -> int:
        failed = set()
        while True:
            if time.time() > self.deadline - GUARD_S:
                log(f"worker {self.role}: deadline guard, exiting")
                return 3
            pick, waiting = None, False
            for j in self.order():
                deps, role = self.jobs[j]
                if self.done(j) or j in failed or (role is not None and role != self.role):
                    continue
                if all(self.done(d) for d in deps):
                    if self.claim(j):
                        pick = j
                        break
                elif not any(d in failed for d in deps):
                    waiting = True
            if pick is None:
                others_running = any(self.claimed_live(j) and not self.done(j) for j in self.jobs)
                if waiting and others_running:
                    time.sleep(20)
                    continue
                return 0
            log(f"=== worker {self.role}: {pick} ===")
            t0 = time.time()
            try:
                status = self.run_job(pick)
            except Exception:
                traceback.print_exc()
                failed.add(pick)
                (self.st / f"{pick}.claim").unlink(missing_ok=True)
                (self.st / f"{pick}.failed").write_text(traceback.format_exc()[-4000:])
                push([self.st / f"{pick}.failed"], f"{self.tag}: {pick} FAILED")
                continue
            if status == "preempted":
                (self.st / f"{pick}.claim").unlink(missing_ok=True)
                return 3
            log(f"=== worker {self.role}: {pick} done in {time.time() - t0:.0f}s ===")

    # ---------------------------------------------------------------- models
    def target(self):
        if self._target is None:
            self._target, s = M.load_model(self.cfg, "target", self.dev)
            self.load_s["target"] = s
        return self._target

    def original(self):
        if self._orig is None:
            self._orig, s = M.load_model(self.cfg, "draft", self.dev)
            self.load_s["original"] = s
        return self._orig

    def adapter_state(self, run):
        return torch.load(self.root / "train" / run / "adapter.pt")

    def merged(self, run):
        """Merged FP16 checkpoint (scratch copy if present, else re-merged deterministically from adapter.pt)."""
        d = self.scratch / "merged" / run
        if (d / "config.json").exists():
            m, _ = M.load_model(self.cfg, "draft", self.dev, src=d)
            return m
        m, _ = M.merge_into_fresh(self.cfg, self.dev, self.adapter_state(run))
        return m

    def free(self, *ms):
        for m in ms:
            del m
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

    def drafts(self) -> dict:
        return {"original": self.original(), **{r: self.merged(r) for r in RUNS}}

    # ---------------------------------------------------------------- jobs
    def run_job(self, j: str):
        cfg, root, dev, tok = self.cfg, self.root, self.dev, self.tok
        t0 = time.time()
        test = self.P["test"]
        if j == "validate":
            from pa4.task3 import sampler_tests

            r = sampler_tests.real_model_checks(cfg, self.target(), self.original(), tok, self.P["train"], dev)
            r.update(env=env_report(), gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
                     attn_implementation=self.target().config._attn_implementation,
                     target={"repo": cfg["model_repos"]["target"], "revision": cfg["model_revisions"]["target"],
                             "params": M.param_counts(self.target()), "generation_config_defaults_not_used": self.target().generation_config.to_dict()},
                     draft={"repo": cfg["model_repos"]["draft"], "revision": cfg["model_revisions"]["draft"],
                            "params": M.param_counts(self.original()), "generation_config_defaults_not_used": self.original().generation_config.to_dict()},
                     model_load_seconds=self.load_s, dtype="float16", vocab={"target_logits": self.target().config.vocab_size, "draft_logits": self.original().config.vocab_size,
                                             "tokenizer": len(tok)})
            p = root / "checks" / "real_model_checks.json"
            write_json(p, r)
            if not r["pass"]:
                log("WARNING: real-model checks did not pass:", r["max_tv_split_or_rollback"], r["self_draft_acceptance"])
            self.mark(j, time.time() - t0, [p], {"pass": r["pass"]})
        elif j == "s2_micro":
            from pa4.task3 import bench

            rows = bench.microbench(cfg, {"target": self.target(), "original": self.original()}, tok, self.P["train"], dev)
            p = root / "bench" / "s2_micro.jsonl"
            write_jsonl(p, rows)
            self.mark(j, time.time() - t0, [p])
        elif j.startswith("s2_bench_r"):
            from pa4.task3 import bench

            rep = int(j[-1])
            p = root / "bench" / f"s2_rep{rep}.jsonl"
            conds = [("original", self.original(), g) for g in cfg["bench"]["gammas"]]
            st = bench.run_benchmark(cfg, "s2", conds, self.target(), tok, self.subset(test, "bench_prompts"), rep,
                                     cfg["bench"]["max_new"], dev, p, self.P["train"], deadline=self.deadline)
            if st == "preempted":
                push([p], f"{self.tag}: {j} partial")
                return st
            self.mark(j, time.time() - t0, [p, p.parent / f"{p.stem}_warmup.json"])
        elif j in ("bank_teacher", "bank_original_draft", "bank_spec"):
            from pa4.task3 import banks

            prompts = self.subset(test, "bank_prompts")
            name = {"bank_teacher": "teacher", "bank_original_draft": "original_draft", "bank_spec": "exact_spec_original_gamma4"}[j]
            p = root / "banks" / f"{name}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            if j == "bank_spec":
                banks.spec_bank(cfg, self.target(), self.original(), tok, prompts, dev, p)
            else:
                m = self.target() if j == "bank_teacher" else self.original()
                prod = f"{cfg['model_repos']['target' if j == 'bank_teacher' else 'draft']}@{cfg['model_revisions']['target' if j == 'bank_teacher' else 'draft']}"
                banks.ancestral_bank(cfg, name, prod, m, tok, prompts, dev, p)
            self.mark(j, time.time() - t0, [p])
        elif j.startswith("train_"):
            from pa4.task3 import distill

            run = run_of(j)
            method = "off_policy" if run.startswith("off") else "on_policy"
            seed = int(run.split("_s")[1])
            out = root / "train" / run
            save_config(out / "config_resolved.yaml", {"distill": cfg["distill"], "subset": cfg["subset"], "method": method,
                                                       "seed": seed, "models": cfg["model_repos"], "revisions": cfg["model_revisions"]})
            res = distill.train_run(cfg, method, seed, self.target(), tok, self.P["train"], dev, out, self.scratch,
                                    deadline=self.deadline, guard_s=GUARD_S)
            paths = [out]
            if method == "off_policy":
                paths.append(root / "train" / f"pool_s{seed}.jsonl")
            if res.get("status") == "preempted":
                push(paths, f"{self.tag}: {j} partial")
                return "preempted"
            self.mark(j, time.time() - t0, paths)
        elif j.startswith("merge_"):
            run = run_of(j)
            st = self.adapter_state(run)
            merged, info = M.merge_into_fresh(cfg, dev, st)
            d = self.scratch / "merged" / run
            ts = time.time()
            merged.save_pretrained(d)
            tok.save_pretrained(d)
            info["save_seconds"] = time.time() - ts
            # unmerged reference: fresh backbone + PEFT wrapper with the same adapter tensors
            from peft import get_peft_model

            base, _ = M.load_model(cfg, "draft", dev)
            peft_m = get_peft_model(base, M.lora_config(cfg))
            M.load_adapter_into(peft_m, st)
            peft_m.eval()
            batch = [D.chat_ids(tok, p["text"]) for p in self.P["train"][:4] + self.P["train"][500:504]]
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                cmp_amp = M.compare_logits(merged, peft_m, batch, dev)
            cmp_plain = M.compare_logits(merged, peft_m, batch, dev)
            cmp_orig = M.compare_logits(merged, self.original(), batch, dev)
            info.update(run=run, merged_vs_unmerged_autocast=cmp_amp, merged_vs_unmerged=cmp_plain,
                        merged_vs_original=cmp_orig, batch_prompt_ids=[p["id"] for p in self.P["train"][:4] + self.P["train"][500:504]],
                        merged_params=M.param_counts(merged), adapter_params=sum(v.numel() for v in st.values()),
                        checkpoint_bytes=sum(f.stat().st_size for f in d.glob("*.safetensors")))
            from pa4.common import hub

            if not cfg["is_tiny_local"]:  # background uploads (merged drafts are not committed to git)
                pdir = self.scratch / "adapters" / run
                peft_m.save_pretrained(pdir)
                ups = [(pdir, f"task3/{self.tag}/adapters/{run}")]
                if not cfg["is_dry_run"] or run == "off_s6304":
                    ups.append((d, f"task3/{self.tag}/merged/{run}"))
                self.uploads += [hub.upload_async(a, b, message=f"task3 {b}") for a, b in ups]
                info["hub_paths"] = [b for _, b in ups]
            p = root / "merge" / f"{run}.json"
            write_json(p, info)
            self.free(merged, peft_m, base)
            self.mark(j, time.time() - t0, [p])
        elif j.startswith("bank_own_"):
            from pa4.task3 import banks

            run = run_of(j)
            m = self.merged(run)
            name = f"own_{run}"
            p = root / "banks" / f"{name}.jsonl"
            banks.ancestral_bank(cfg, name, f"{run} final adapter merged into FP16 Qwen2.5-0.5B-Instruct ({self.tag}/merged/{run})",
                                 m, tok, self.subset(test, "bank_prompts"), dev, p)
            self.free(m)
            self.mark(j, time.time() - t0, [p])
        elif j == "standalone":
            from pa4.task3 import standalone

            p = root / "standalone" / "standalone.jsonl"
            have = {(r["model"], r["rep"]) for r in read_jsonl(p)} if p.exists() else set()
            prompts = self.subset(test, "standalone_prompts")
            for name in cfg["standalone"]["models"]:
                m = self.target() if name == "target" else self.original() if name == "original" else None
                for rep in range(cfg["standalone"]["reps"]):
                    if (name, rep) in have:
                        continue
                    if m is None:
                        m = self.merged(name)
                    rows = standalone.evaluate(cfg, name, m, tok, prompts, dev, rep)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    with open(p, "a") as f:
                        for r in rows:
                            f.write(json.dumps(r) + "\n")
                    log(f"standalone {name} rep{rep}: acc {sum(r['correct'] for r in rows) / len(rows):.3f}")
                if name not in ("target", "original"):
                    self.free(m)
            self.mark(j, time.time() - t0, [p])
        elif j == "dist_eval":
            from pa4.task3 import dist_eval

            names = cfg["banks"]["names"]
            bk = {n: read_jsonl(root / "banks" / f"{n}.jsonl") for n in names}
            drafts = self.drafts()
            per, tpre, pit = dist_eval.evaluate_banks(cfg, bk, self.target(), drafts, tok, test, dev)
            d = root / "dist"
            d.mkdir(parents=True, exist_ok=True)
            per.to_parquet(d / "per_prefix.parquet", index=False)
            tpre.to_parquet(d / "prefixes.parquet", index=False)
            pit.to_parquet(d / "pit.parquet", index=False)
            self.free(*[m for k, m in drafts.items() if k != "original"])
            self.mark(j, time.time() - t0, [d])
        elif j.startswith("s6_r") or j.startswith("s6f_r"):
            from pa4.task3 import bench

            rep = int(j[-1])
            fixed = j.startswith("s6f")
            drafts = self.drafts()
            conds = [(dn, drafts[dn], g) for dn in DRAFTS for g in cfg["bench"]["gammas"]]
            if fixed:
                prompts = [p for p in test if p["domain"] == "math"][: cfg["bench"]["fixed64_math_prompts"]]
            else:
                prompts = self.subset(test, "bench_prompts")
            p = root / "bench" / (f"s6_fixed64_rep{rep}.jsonl" if fixed else f"s6_rep{rep}.jsonl")
            st = bench.run_benchmark(cfg, "s6f" if fixed else "s6", conds, self.target(), tok, prompts, rep,
                                     cfg["bench"]["max_new"], dev, p, self.P["train"], ignore_eos=fixed, deadline=self.deadline)
            self.free(*[m for k, m in drafts.items() if k != "original"])
            if st == "preempted":
                push([p], f"{self.tag}: {j} partial")
                return st
            self.mark(j, time.time() - t0, [p, p.parent / f"{p.stem}_warmup.json"])
        elif j == "s6_unmerged":
            from peft import get_peft_model

            from pa4.task3 import bench

            run = cfg["bench"]["unmerged_adapter"]
            base, _ = M.load_model(cfg, "draft", dev)
            um = get_peft_model(base, M.lora_config(cfg))
            M.load_adapter_into(um, self.adapter_state(run))
            um.eval()
            mg = self.merged(run)
            conds = [(f"{run}_unmerged", um, g) for g in cfg["bench"]["gammas"]] + [(run, mg, g) for g in cfg["bench"]["gammas"]]
            prompts = [p for p in test if p["domain"] == "math"][: cfg["bench"]["fixed64_math_prompts"]]
            p = root / "bench" / "s6_unmerged.jsonl"
            st = bench.run_benchmark(cfg, "s6_unmerged", conds, self.target(), tok, prompts, 0, cfg["bench"]["max_new"], dev, p,
                                     self.P["train"], ignore_eos=True, deadline=self.deadline)
            micro = bench.microbench(cfg, {f"{run}_unmerged": um, f"{run}_merged": mg}, tok, self.P["train"], dev)
            pm = root / "bench" / "s6_unmerged_micro.jsonl"
            write_jsonl(pm, micro)
            self.free(um, mg)
            if st == "preempted":
                return st
            self.mark(j, time.time() - t0, [p, pm, p.parent / f"{p.stem}_warmup.json"])
        else:
            raise ValueError(j)
        return "done"

    def subset(self, test, key):
        idx = self.cfg["subset"].get(key)
        return [test[i] for i in idx] if idx else list(test)


# ============================================================================= parent
def cpu_checks(cfg, root: Path) -> list[Path]:
    from pa4.task3 import sampler_tests

    out = []
    P = D.load_prompts(cfg)
    dc = D.data_checks(P)
    write_json(root / "checks" / "data_check.json", dc)
    out.append(root / "checks" / "data_check.json")
    tt, td = M.load_tok(cfg, "target"), M.load_tok(cfg, "draft")
    ta = M.tokenizer_agreement(tt, td, P["train"] + P["test"])
    write_json(root / "checks" / "tokenizer_check.json", ta)
    out.append(root / "checks" / "tokenizer_check.json")
    log("data checks pass:", dc["pass"], "| tokenizer agreement pass:", ta["pass"])
    if not (dc["pass"] and ta["pass"]):
        raise RuntimeError("data / tokenizer checks failed")
    sd_dir = root / "sampler"
    if not (sd_dir / "toy_chi2.json").exists():
        torch.set_num_threads(1)
        r = sampler_tests.toy(100_000 if not cfg["is_tiny_local"] else 20_000, sd_dir)
        torch.set_num_threads(os.cpu_count() or 4)
        log("toy chi-square sampler validation pass:", r["pass"])
        if not r["pass"]:
            raise RuntimeError("toy sampler validation failed")
    out.append(sd_dir)
    return out


def run():
    cfg = config.load()
    root = config.results_root()
    tag = root.name
    logs = WORK / "task3_logs"
    logs.mkdir(parents=True, exist_ok=True)
    save_config(root / "config_resolved.yaml", cfg)
    if not cfg["local_dirs"]["target"]:
        from huggingface_hub import snapshot_download

        for role in ("target", "draft"):
            snapshot_download(cfg["model_repos"][role], revision=cfg["model_revisions"][role])
    paths = cpu_checks(cfg, root)
    from pa4.common.paths import RESULTS

    probe = RESULTS / "task3" / "checks" / "supplied_prefix_bank_script.json"
    if torch.cuda.is_available() and not probe.exists():
        subprocess.run([sys.executable, str(REPO / "scripts" / "probe_prefix_bank_script.py")], cwd=REPO)
        paths.append(probe)
    push([*paths, root / "config_resolved.yaml"], f"{tag}: checks (data, tokenizer, toy chi-square, bank-script probe)")
    ngpu = torch.cuda.device_count()
    if ngpu >= 2:
        procs = []
        for i in range(2):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i))
            f = open(logs / f"worker{i}.log", "a")
            procs.append(subprocess.Popen([sys.executable, "-u", "-m", "pa4.task3.pipeline", "worker", "--role", str(i)],
                                          env=env, stdout=f, stderr=subprocess.STDOUT, cwd=REPO))
        while any(p.poll() is None for p in procs):
            time.sleep(60)
            log("done:", sorted(x.stem for x in (root / "_status").glob("*.done")),
                "| running:", sorted(x.stem for x in (root / "_status").glob("*.claim")))
        codes = [p.returncode for p in procs]
    else:
        codes = [subprocess.run([sys.executable, "-u", "-m", "pa4.task3.pipeline", "worker", "--role", str(i)], cwd=REPO).returncode
                 for i in range(2)]
    log("worker exit codes:", codes)
    try:
        from pa4.task3 import aggregate

        aggregate.main()
        push([root / "summary", REPO / "figures" / tag], f"{tag}: summary and figures")
    except Exception:
        traceback.print_exc()
    jobs = job_table(cfg)
    missing = [j for j in jobs if not (root / "_status" / f"{j}.done").exists()]
    if not missing:
        write_json(root / "_status" / "all.done", {"finished": time.strftime("%Y-%m-%d %H:%M:%S")})
        push([root / "_status"], f"{tag}: all done")
        log("Task 3 all done")
    else:
        log("NOT finished (rerun the notebook to continue):", missing)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "worker", "aggregate"])
    ap.add_argument("--role", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "run":
        run()
    elif a.cmd == "worker":
        w = Worker(a.role)
        code = w.loop()
        for t in w.uploads:  # wait for background Hub uploads before exiting
            t.join()
        sys.exit(code)
    else:
        from pa4.task3 import aggregate

        aggregate.main()


if __name__ == "__main__":
    main()
