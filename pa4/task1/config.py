"""Task 1 configuration: configs/task1/task1.yaml plus dry-run overrides.

PA4_DRY_RUN=1          tiny settings from the yaml's dry_run block; results -> results/task1_dryrun
Local-test-only knobs (never set on Kaggle):
PA4_T1_MODEL_DIR       load a local (tiny, random) model + tokenizer instead of the pinned Qwen checkpoint
PA4_T1_DATA_DIR        read locked data files from this directory instead of splits/common/public_locked
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

from pa4.common.paths import CONFIGS, LOCKED, RESULTS, SOURCE_REVISIONS
from pa4.common.runlog import load_config

CFG_PATH = CONFIGS / "task1" / "task1.yaml"


def dry_run() -> bool:
    return os.environ.get("PA4_DRY_RUN", "0") == "1"


def load() -> dict:
    cfg = load_config(CFG_PATH)
    cfg["is_dry_run"] = dry_run()
    if cfg["is_dry_run"]:
        d = cfg["dry_run"]
        cfg["quantization"]["awq"]["alpha_grid"] = d["alpha_grid"]
        cfg["p3"]["sensitivity_candidates"]["owl"]["M"] = d["owl_M"]
        cfg["p3"]["lambda"] = d["lambda"]
        cfg["resources"]["reps"] = d["reps"]
        cfg["resources"]["warmup"] = d["warmup"]
        cfg["data"]["hellaswag_diag_n"] = d["hellaswag_diag_n"]
    cfg["model"]["local_dir"] = os.environ.get("PA4_T1_MODEL_DIR")
    cfg["model"]["revision"] = model_revision(cfg)
    return cfg


def model_revision(cfg: dict) -> str | None:
    if os.environ.get("PA4_T1_MODEL_DIR"):
        return None
    if not SOURCE_REVISIONS.exists():
        raise FileNotFoundError(f"{SOURCE_REVISIONS} missing - run kaggle/01_fetch_data.ipynb first")
    return json.loads(SOURCE_REVISIONS.read_text())["revisions"][cfg["model"]["revision_key"]]


def data_dir() -> Path:
    return Path(os.environ.get("PA4_T1_DATA_DIR", LOCKED))


def results_root() -> Path:
    p = RESULTS / ("task1_dryrun" if dry_run() else "task1")
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolved(cfg: dict) -> dict:
    return copy.deepcopy(cfg)
