"""Task 3 configuration: configs/task3/task3.yaml plus dry-run overrides.

PA4_DRY_RUN=1          tiny settings from the yaml's dry_run block; results -> results/task3_dryrun
Local-test-only knobs (never set on Kaggle):
PA4_T3_TARGET_DIR / PA4_T3_DRAFT_DIR   load local tiny random Qwen2 models (scripts/make_tiny_local_t3.py)
PA4_T3_TINY=1          shrink further (results -> results/task3_tinylocal)
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

from pa4.common.paths import CONFIGS, RESULTS, SOURCE_REVISIONS
from pa4.common.runlog import load_config

CFG_PATH = CONFIGS / "task3" / "task3.yaml"
RUNS = ["off_s6304", "off_s6305", "on_s6304", "on_s6305"]


def dry_run() -> bool:
    return os.environ.get("PA4_DRY_RUN", "0") == "1"


def tiny() -> bool:
    return os.environ.get("PA4_T3_TINY", "0") == "1"


def load() -> dict:
    cfg = load_config(CFG_PATH)
    cfg["is_dry_run"] = dry_run()
    cfg["is_tiny_local"] = tiny()
    d = cfg["dry_run"]
    cfg["subset"] = {"train_prompts": None, "bank_prompts": None, "bench_prompts": None, "standalone_prompts": None}
    if cfg["is_dry_run"] or cfg["is_tiny_local"]:
        cfg["distill"]["quota"] = dict(d["quota"])
        cfg["distill"]["recovery_every_updates"] = d["recovery_every_updates"]
        cfg["subset"] = {k: d[k] for k in ("train_prompts", "bank_prompts", "bench_prompts", "standalone_prompts")}
        cfg["bench"]["fixed64_math_prompts"] = d["fixed64_math_prompts"]
        cfg["bench"]["micro"].update(d["micro"])
        cfg["standalone"]["reps"] = d["standalone_reps"]
        cfg["stats"]["bootstrap"] = d["bootstrap"]
    if cfg["is_tiny_local"]:
        cfg["distill"]["quota"] = {"math": 300, "short": 100}
        cfg["distill"]["caps"] = {"math": 24, "short": 8}
        cfg["banks"]["max_new"] = 40
        cfg["banks"]["position_bins"] = [[1, 4, 2], [5, 8, 2], [9, 16, 4], [17, 40, 4]]
        cfg["bench"]["max_new"] = 12
        cfg["bench"]["warmup_prompts"] = 1
        cfg["bench"]["micro"].update(prompt_lengths=[16, 64], steps=4, reps=2)
        cfg["standalone"]["caps"] = {"math": 24, "short": 8}
        cfg["subset"]["bench_prompts"] = [0, 1, 60, 90]
        cfg["subset"]["standalone_prompts"] = [0, 1, 60, 90]
        cfg["subset"]["bank_prompts"] = [0, 1, 60, 90]
    cfg["local_dirs"] = {"target": os.environ.get("PA4_T3_TARGET_DIR"), "draft": os.environ.get("PA4_T3_DRAFT_DIR")}
    cfg["model_repos"], cfg["model_revisions"] = {}, {}
    for role, key in (("target", cfg["models"]["target_key"]), ("draft", cfg["models"]["draft_key"])):
        if cfg["local_dirs"][role]:
            cfg["model_repos"][role], cfg["model_revisions"][role] = cfg["local_dirs"][role], None
        else:
            lock = json.loads(SOURCE_REVISIONS.read_text())
            cfg["model_repos"][role], cfg["model_revisions"][role] = lock["repos"][key], lock["revisions"][key]
    return cfg


def results_root() -> Path:
    p = RESULTS / ("task3_dryrun" if dry_run() else "task3")
    if tiny():
        p = RESULTS / "task3_tinylocal"
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolved(cfg: dict) -> dict:
    return copy.deepcopy(cfg)
