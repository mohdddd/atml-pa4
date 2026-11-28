"""Run the course data repo's prefix-bank script unmodified (2 prompts) and record what happens.

    python scripts/probe_prefix_bank_script.py      # Kaggle GPU; writes results/task3/checks/supplied_prefix_bank_script.json

The data repo is untrusted: its script is run as a separate process with `python -s -E` from cwd /tmp, after copying
our locked revisions (splits/common/local_source_revisions.json) into its data/ directory so it uses the same model
revisions. Also records the sampling settings left in effect by the script's generate() arguments on each model's own
generation_config (question (b): repetition_penalty is not overridden).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time

from pa4.common.paths import DATA_REPO, RESULTS, SOURCE_REVISIONS


def main():
    out = RESULTS / "task3" / "checks"
    out.mkdir(parents=True, exist_ok=True)
    lock = DATA_REPO / "data" / "local_source_revisions.json"
    shutil.copy2(SOURCE_REVISIONS, lock)
    cmd = [sys.executable, "-s", "-E", str(DATA_REPO / "scripts" / "setup_data.py"), "--prefix-banks",
           "--limit-prefix-prompts", "2", "--force"]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd="/tmp", capture_output=True, text=True, timeout=1200)
        rc, so, se = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        rc, so, se = "timeout", str(e.stdout), str(e.stderr)
    res = {"command": " ".join(cmd[1:]), "cwd": "/tmp", "returncode": rc, "seconds": time.time() - t0,
           "stdout_tail": so.splitlines()[-30:], "stderr_tail": se.splitlines()[-40:],
           "bank_file_written": (DATA_REPO / "data" / "prefix_banks" / "prefix_banks_locked.jsonl.gz").exists()}
    # (b) the script overrides temperature / top_p / top_k only; what remains of the models' generation_config?
    try:
        import copy

        from transformers import GenerationConfig

        rev = json.loads(SOURCE_REVISIONS.read_text())
        info = {}
        for key in ("model_target", "model_draft"):
            gc = GenerationConfig.from_pretrained(rev["repos"][key], revision=rev["revisions"][key])
            g2 = copy.deepcopy(gc)
            g2.update(do_sample=True, temperature=1.0, top_p=1.0, top_k=0)
            info[key] = {"generation_config": gc.to_dict(),
                         "effective_with_script_arguments": {k: getattr(g2, k) for k in
                                                             ("do_sample", "temperature", "top_p", "top_k", "repetition_penalty")}}
        res["generation_settings"] = info
    except Exception as e:  # informational only
        res["generation_settings_error"] = repr(e)
    (out / "supplied_prefix_bank_script.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "generation_settings"}, indent=2, default=str))
    print(json.dumps(res.get("generation_settings", {}), indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
