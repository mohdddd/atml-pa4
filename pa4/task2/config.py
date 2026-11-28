"""Task 2 configuration: configs/task2/task2.yaml plus dry-run overrides.

PA4_DRY_RUN=1          tiny settings from the yaml's dry_run block; results -> results/task2_dryrun
Local-test-only knobs (never set on Kaggle):
PA4_T2_TINY=1          shrink every part further so the whole pipeline runs on a laptop CPU in ~1-2 min
PA4_T2_MODEL_DIR       Part C: load a local (tiny, random) Qwen2 model + tokenizer instead of the pinned checkpoint
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

from pa4.common.paths import CONFIGS, RESULTS, SOURCE_REVISIONS
from pa4.common.runlog import load_config

CFG_PATH = CONFIGS / "task2" / "task2.yaml"


def dry_run() -> bool:
    return os.environ.get("PA4_DRY_RUN", "0") == "1"


def tiny() -> bool:
    return os.environ.get("PA4_T2_TINY", "0") == "1"


def load() -> dict:
    cfg = load_config(CFG_PATH)
    cfg["is_dry_run"] = dry_run()
    cfg["is_tiny_local"] = tiny()
    if cfg["is_dry_run"]:
        d = cfg["dry_run"]
        cfg["part_a"].update(d["part_a"])
        b = cfg["part_b"]
        b["train"]["updates"] = d["part_b"]["updates"]
        b["train"]["eval_updates"] = d["part_b"]["eval_updates"]
        b["train"]["seeds"] = d["part_b"]["seeds"]
        b["train"]["stream_per_seed"] = d["part_b"]["stream_per_seed"]
        b["train"]["warmup"] = min(b["train"]["warmup"], d["part_b"]["updates"] // 4)
        b["eval"]["test_per_cell"] = d["part_b"]["test_per_cell"]
        b["eval"]["dev_per_cell"] = d["part_b"]["dev_per_cell"]
        b["runs"] = {k: v for k, v in b["runs"].items() if k in d["part_b"]["runs"]}
        b["sweep_T"] = d["part_b"]["sweep_T"]
        c = cfg["part_c"]
        c["n_prompts"] = d["part_c"]["n_prompts"]
        c["bootstrap"] = d["part_c"]["bootstrap"]
        c["bench"]["reps"] = d["part_c"]["bench_reps"]
        c["bench"]["warmup"] = 1
    cfg["part_b"].setdefault("sweep_T", [256, 1024, 4096, 8192])
    cfg["part_c"].setdefault("n_prompts", None)
    if cfg["is_tiny_local"]:
        a = cfg["part_a"]
        a.update(lengths=[64, 128], reps=2, warmup=1, tile_sizes=[[16, 16], [32, 32], [64, 32]], bench_tile=[32, 32])
        b = cfg["part_b"]
        b["train"].update(updates=12, eval_updates=[6, 12], warmup=3, seeds=[6304], stream_per_seed=400, batch=8)
        b["eval"].update(test_per_cell=8, dev_per_cell=8, batch=64)
        b["sweep_T"] = [256, 512]
        c = cfg["part_c"]
        c.update(n_prompts=int(os.environ.get("PA4_T2_TINY_PROMPTS", "4")), bootstrap=100)
        c["bench"].update(reps=2, warmup=1, batches=[1, 2], lengths=[128, 256])
    cfg["part_c"]["local_model_dir"] = os.environ.get("PA4_T2_MODEL_DIR")
    cfg["part_c"]["revision"] = model_revision(cfg)
    cfg["part_c"]["repo"] = None if cfg["part_c"]["local_model_dir"] else model_repo(cfg)
    return cfg


def model_revision(cfg: dict) -> str | None:
    if os.environ.get("PA4_T2_MODEL_DIR"):
        return None
    if not SOURCE_REVISIONS.exists():
        raise FileNotFoundError(f"{SOURCE_REVISIONS} missing - run kaggle/01_fetch_data.ipynb first")
    return json.loads(SOURCE_REVISIONS.read_text())["revisions"][cfg["part_c"]["model_key"]]


def model_repo(cfg: dict) -> str:
    return json.loads(SOURCE_REVISIONS.read_text())["repos"][cfg["part_c"]["model_key"]]


def results_root() -> Path:
    p = RESULTS / ("task2_dryrun" if dry_run() else "task2")
    if tiny():
        p = RESULTS / "task2_tinylocal"
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolved(cfg: dict) -> dict:
    return copy.deepcopy(cfg)
