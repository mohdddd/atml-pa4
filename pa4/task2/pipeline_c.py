"""Task 2 Part C pipeline (Kaggle notebooks 22 / 23).

    python -m pa4.task2.pipeline_c run           # model download, one worker per GPU, aggregate + push
    python -m pa4.task2.pipeline_c worker --role 0|1

Worker 1: C1 validation on 18 prompts (case 00 of every cell), then the odd-indexed prompts, then the three Part B
B3 curriculum runs (chosen after the A+B run; prediction fixed in the config before this run).
Worker 0: the C5 encode/decode benchmark first (while worker 1 runs the light C1 checks), then the even prompts.
The CPU-heavy B3 training-stream generation runs in the parent before the workers start, so it cannot disturb timings.
Every prompt row (FP16 reference + all policies) is appended to results/task2/c/prompts_worker<r>.jsonl and
pushed every 10 prompts; a rerun skips prompts already present. Deadline guard: 15 min.
"""
from __future__ import annotations

import argparse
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
from pa4.common.runlog import read_jsonl, save_config, write_json, write_jsonl
from pa4.common.seed import set_seed
from pa4.task2 import config, part_c

GUARD_S = 15 * 60


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def qualitative_ids(cases):
    """Rule: case index 00 of every (length, position) cell with 2 distractors."""
    return [c["id"] for c in cases if c["distractors"] == 2 and c["id"].endswith("-00")]


def c1_indices(cases):
    return [i for i, c in enumerate(cases) if c["id"].endswith("-00")]


def worker(role: int) -> int:
    cfg = config.load()
    set_seed(cfg["seed"])
    root = config.results_root()
    d = root / "c"
    st = root / "_status"
    d.mkdir(parents=True, exist_ok=True)
    st.mkdir(parents=True, exist_ok=True)
    tag = "task2" + ("_dryrun" if cfg["is_dry_run"] else "")
    deadline = float(os.environ.get("PA4_DEADLINE", "inf"))
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, tok, load_s = part_c.load_model(cfg, dev)
    cases = part_c.load_cases()
    n = cfg["part_c"]["n_prompts"]
    if n:  # dry run / local test: the qualitative prompts (both lengths, all positions), then the first others
        q = set(qualitative_ids(cases))
        sel = ([i for i, c in enumerate(cases) if c["id"] in q] + [i for i, c in enumerate(cases) if c["id"] not in q])[:n]
    else:
        sel = list(range(len(cases)))
    info = {"env": env_report(), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
            "model": cfg["part_c"]["repo"], "revision": cfg["part_c"]["revision"], "dtype": "float16",
            "attn_implementation": model.config._attn_implementation, "load_seconds": load_s,
            "config": {k: getattr(model.config, k) for k in ("num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                                                             "hidden_size", "max_position_embeddings", "rope_theta")},
            "head_dim": getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads),
            "generation_config_defaults_not_used": model.generation_config.to_dict(),
            "tokenizer": tok.name_or_path, "eos": ["<|im_end|>", "<|endoftext|>"]}
    write_json(root / f"run_info_c_worker{role}.json", info)
    if role == 1 and not (st / "c1.done").exists():
        t0 = time.time()
        idx = c1_indices(cases) if not n else sel[:2]
        rows = part_c.c1_checks(model, tok, cases, cfg, idx)
        write_jsonl(d / "c1_checks.jsonl", rows)
        write_json(st / "c1.done", {"seconds": time.time() - t0, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
        push([d / "c1_checks.jsonl", st / "c1.done", root / f"run_info_c_worker{role}.json"], f"{tag}: C1 cache validation")
    if role == 0 and not (st / "c_bench.done").exists():
        if time.time() > deadline - GUARD_S:
            return 3
        t0 = time.time()
        rows = part_c.benchmark(model, tok, cases, cfg)
        write_jsonl(d / "bench.jsonl", rows)
        write_json(st / "c_bench.done", {"seconds": time.time() - t0, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
        push([d / "bench.jsonl", st / "c_bench.done"], f"{tag}: C5 encode/decode benchmark")
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    ngpu = int(os.environ.get("PA4_T2_C_WORKERS", "2"))
    mine = [i for i in sel if i % ngpu == role] if ngpu > 1 else sel
    out = d / f"prompts_worker{role}.jsonl"
    have = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    qual = set(qualitative_ids(cases))
    (d / "qualitative").mkdir(exist_ok=True)
    k = 0
    for i in mine:
        case = cases[i]
        if case["id"] in have:
            continue
        if time.time() > deadline - GUARD_S:
            log("deadline close: stopping prompts")
            push([out], f"{tag}: C prompts worker {role} (partial)")
            return 3
        keep = case["id"] in qual
        row = part_c.evaluate_prompt(model, tok, case, cfg, i, keep_masks=keep)
        if keep:
            q = {"id": case["id"], "evidence_tokens": row["evidence_tokens"], "context_tokens": row["context_tokens"],
                 "selection_share_per_token": {p: row[p].pop("selection_share_per_token") for p in ("sink_recent", "question_aware", "hybrid")},
                 "generations": {p: {"text": row[p]["text"], "pred": row[p]["pred"], "correct": row[p]["correct"]}
                                 for p in ["fp16", *part_c.POLICIES]},
                 "code": case["code"], "evidence_text": case["evidence_text"]}
            write_json(d / "qualitative" / f"{case['id']}.json", q)
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        k += 1
        log(f"{case['id']} L={row['context_tokens']} {row['seconds_total']:.1f}s fp16 {row['fp16']['correct']} | " +
            " ".join(f"{p}:{int(row[p]['correct'])}" for p in part_c.POLICIES))
        if k % 10 == 0:
            push([out, d / "qualitative"], f"{tag}: C prompts worker {role} ({len(have) + k})")
    push([out, d / "qualitative"], f"{tag}: C prompts worker {role} done")
    write_json(st / f"c_prompts_w{role}.done", {"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "n": len(mine)})
    push([st / f"c_prompts_w{role}.done", root / f"run_info_c_worker{role}.json"], f"{tag}: C prompts worker {role} marker")
    if role == 1:  # B3 curriculum intervention (Part B), chosen after the A+B run; same code path as every MQAR run
        from pa4.task2 import mqar, part_b

        b3 = cfg["part_b"]["b3"]["name"]
        jobs = [(f"b_{b3}_s{s}", s) for s in cfg["part_b"]["train"]["seeds"] if not (st / f"b_{b3}_s{s}.done").exists()]
        if jobs:
            del model
            torch.cuda.empty_cache() if dev.type == "cuda" else None
            test_cells = mqar.frozen_cells("test", cfg["part_b"]["eval"]["test_per_cell"])
            dev_cells = mqar.frozen_cells("development", cfg["part_b"]["eval"]["dev_per_cell"])
            (root / "b").mkdir(exist_ok=True)
            for job, seed in jobs:
                if time.time() > deadline - GUARD_S:
                    return 3
                t0 = time.time()
                log(f"=== {job} ===")
                part_b.train_job(cfg, b3, seed, root / "b", dev, test_cells, dev_cells, deadline=deadline)
                write_json(st / f"{job}.done", {"seconds": time.time() - t0, "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "worker": role})
                push([root / "b" / b3 / f"seed{seed}", st / f"{job}.done"], f"{tag}: {job}")
    return 0


def run():
    cfg = config.load()
    root = config.results_root()
    tag = "task2" + ("_dryrun" if cfg["is_dry_run"] else "")
    logs = WORK / "task2_logs"
    logs.mkdir(parents=True, exist_ok=True)
    save_config(root / "config_resolved_c.yaml", cfg)
    if not cfg["part_c"]["local_model_dir"]:
        from huggingface_hub import snapshot_download

        snapshot_download(cfg["part_c"]["repo"], revision=cfg["part_c"]["revision"])
    # B3 training streams (supplied generator, CPU-heavy) are generated here, before any GPU timing starts
    from pa4.task2 import part_b

    t0 = time.time()
    for seed in cfg["part_b"]["train"]["seeds"]:
        for reg in ("near", "mixed"):
            part_b.stream_for(cfg, cfg["part_b"]["runs"][cfg["part_b"]["b3"]["name"]][1], reg, seed)
    log(f"B3 training streams ready ({time.time() - t0:.0f} s)")
    ngpu = torch.cuda.device_count()
    if ngpu >= 2:
        procs = []
        for i in range(2):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), PA4_T2_C_WORKERS="2")
            f = open(logs / f"c_worker{i}.log", "a")
            procs.append(subprocess.Popen([sys.executable, "-u", "-m", "pa4.task2.pipeline_c", "worker", "--role", str(i)],
                                          env=env, stdout=f, stderr=subprocess.STDOUT, cwd=REPO))
        while any(p.poll() is None for p in procs):
            time.sleep(60)
            n = sum(len(read_jsonl(p)) for p in (root / "c").glob("prompts_worker*.jsonl"))
            log(f"C prompts done: {n}; markers:", sorted(x.stem for x in (root / "_status").glob("c*.done")))
        codes = [p.returncode for p in procs]
    else:  # single device: both roles in sequence on it
        codes = []
        for i in range(2):
            env = dict(os.environ, PA4_T2_C_WORKERS="2")
            codes.append(subprocess.run([sys.executable, "-u", "-m", "pa4.task2.pipeline_c", "worker", "--role", str(i)], env=env, cwd=REPO).returncode)
    log("worker exit codes:", codes)
    try:
        from pa4.task2 import aggregate

        aggregate.main(parts=("a", "b", "c"))
        push([root / "summary", REPO / "figures" / root.name, root / "config_resolved_c.yaml"], f"{tag}: summary and figures")
    except Exception:
        traceback.print_exc()
    need = ["c1", "c_prompts_w0", "c_prompts_w1", "c_bench"] + [f"b_{cfg['part_b']['b3']['name']}_s{s}" for s in cfg["part_b"]["train"]["seeds"]]
    done = all((root / "_status" / f"{m}.done").exists() for m in need)
    if done:
        write_json(root / "_status" / "c_all.done", {"finished": time.strftime("%Y-%m-%d %H:%M:%S")})
        push([root / "_status"], f"{tag}: Part C all done")
    log("Part C done" if done else "NOT all Part C work finished - rerun the notebook to continue")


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

        aggregate.main(parts=("c",))


if __name__ == "__main__":
    main()
