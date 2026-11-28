"""Generates the Kaggle driver notebooks in kaggle/ from plain-Python cell sources.

Every notebook starts with the same BOOTSTRAP cell (secrets -> git credentials -> clone this repo and the
course data repo into /tmp -> pip install). Edit here, then run:  python kaggle/make_notebooks.py
"""
import json
from pathlib import Path

GH_OWNER = "mohdddd"
GH_REPO = "atml-pa4"
DATA_REPO_URL = "https://github.com/AbDu11aHHH/atml-pa4-datasets"
DATA_REPO_COMMIT = "6a0a9ec9da7ef3d313ee3036cfec493886723644"

BOOTSTRAP = f'''# ==== PA4 bootstrap (identical in every notebook) ====
# Needs: Internet ON, secrets GH_TOKEN (+ HF_TOKEN) attached.
import os, subprocess, sys, time
os.environ.setdefault("PA4_SESSION_START", str(time.time()))   # Kaggle sessions end 12 h after start
from kaggle_secrets import UserSecretsClient

GH_OWNER, GH_REPO = "{GH_OWNER}", "{GH_REPO}"
REPO_DIR = "/tmp/" + GH_REPO          # outside /kaggle/working -> never saved to notebook output
DATA_DIR = "/tmp/atml-pa4-datasets"   # course data repository, pinned commit
BRANCH = "main"

_s = UserSecretsClient()
_gh = _s.get_secret("GH_TOKEN")
try:
    os.environ["HF_TOKEN"] = _s.get_secret("HF_TOKEN")
except Exception:
    print("HF_TOKEN secret not attached (public models/datasets still download)")
os.environ.setdefault("HF_HOME", "/tmp/hf_home")   # big caches stay out of /kaggle/working

cred = os.path.expanduser("~/.git-credentials")
with open(cred, "w") as f:
    f.write(f"https://{{GH_OWNER}}:{{_gh}}@github.com\\n")
os.chmod(cred, 0o600)
del _gh
for k, v in [("credential.helper", "store"), ("user.name", GH_OWNER),
             ("user.email", "203875678+mohdddd@users.noreply.github.com"), ("pull.rebase", "true")]:
    subprocess.run(["git", "config", "--global", k, v], check=True)
os.environ["GIT_TERMINAL_PROMPT"] = "0"

if os.path.isdir(REPO_DIR):
    subprocess.run(["git", "-C", REPO_DIR, "fetch", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "reset", "--hard", "origin/" + BRANCH], check=True)
else:
    subprocess.run(["git", "clone", "-b", BRANCH, f"https://github.com/{{GH_OWNER}}/{{GH_REPO}}.git", REPO_DIR], check=True)
if not os.path.isdir(DATA_DIR):
    subprocess.run(["git", "clone", "-q", "{DATA_REPO_URL}", DATA_DIR], check=True)
subprocess.run(["git", "-C", DATA_DIR, "checkout", "-q", "{DATA_REPO_COMMIT}"], check=True)
os.environ["PA4_REPO"], os.environ["PA4_DATA_REPO"] = REPO_DIR, DATA_DIR
os.chdir(REPO_DIR)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".", "--no-deps"], check=True)
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
print(subprocess.run(["git", "log", "-1", "--oneline"], capture_output=True, text=True).stdout)
!nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv 2>/dev/null || echo "no GPU (CPU session)"
'''


def nb(cells, gpu=True):
    out = []
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    kaggle = {"isInternetEnabled": True, "isGpuEnabled": gpu}
    if gpu:
        kaggle["accelerator"] = "nvidiaTeslaT4"
    return {
        "cells": out,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": kaggle,
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


NOTEBOOKS = {}
GPU = {}

NOTEBOOKS["01_fetch_data.ipynb"] = [
    ("markdown", """# PA4 · 01 · Prepare the fixed public data selections (CPU only, ~10-20 min)
Settings: **Accelerator = None** (uses no GPU quota), **Internet = On**, secrets `GH_TOKEN` (+ `HF_TOKEN`).
Plain **Run All** is fine. Runs the course data repo's `scripts/setup_data.py --public` (C4 calibration /
development, WikiText-2 and C4 validation windows, HellaSwag and GSM8K rows), its checks, and pushes the locked
selections and the Hugging Face revision lock to `splits/common/`."""),
    ("code", BOOTSTRAP),
    ("code", "!python scripts/fetch_data.py"),
    ("code", '''from pa4.common.gitsync import push
push(["splits/common"], "data: locked public selections and source revisions")
!ls -la splits/common/public_locked'''),
]
GPU["01_fetch_data.ipynb"] = False

RUN = '''import os, time
DRY_RUN = {dry}
os.environ["PA4_DRY_RUN"] = "1" if DRY_RUN else "0"
# stop starting new work before Kaggle's 12 h limit (counted from session start)
os.environ["PA4_DEADLINE"] = str(float(os.environ["PA4_SESSION_START"]) + {hours} * 3600)
print("deadline in %.2f h" % ((float(os.environ["PA4_DEADLINE"]) - time.time()) / 3600))
!python -m pa4.task{k}.pipeline run 2>&1 | tee -a /kaggle/working/task{k}_pipeline.log'''

TASK1_STATUS = '''# What finished (also pushed to GitHub under results/{res}/), timings and the summary
import json, glob
!ls results/{res}/_status/
for f in sorted(glob.glob("results/{res}/_status/*.done")):
    d = json.load(open(f)); print(os.path.basename(f), "%.0f s" % d.get("seconds", 0))
!head -c 6000 results/{res}/summary/summary.md
!tail -n 3 /kaggle/working/task1_logs/*.log'''

NOTEBOOKS["10_task1_check.ipynb"] = [
    ("markdown", """# PA4 · Task 1 · quick check (~15-25 min, interactive)
**GPU T4 x2**, Internet On, secrets `GH_TOKEN` + `HF_TOKEN`. Plain **Run All**, then stop the session.
Saves the GPU environment report, then runs the whole Task 1 pipeline in miniature (`PA4_DRY_RUN=1`: 8
calibration sequences, a few evaluation windows / HellaSwag items, 3-point AWQ grid, 2 timing repetitions) on
both GPUs, so errors surface before the long run and the full-run time can be estimated. Results go to
`results/task1_dryrun/` (never used in the report)."""),
    ("code", BOOTSTRAP),
    ("code", '''!python scripts/env_report.py kaggle_t4
from pa4.common.gitsync import push
push(["results/env"], "env: Kaggle T4 environment report")'''),
    ("code", RUN.format(dry=True, hours=1.0, k=1)),
    ("code", TASK1_STATUS.format(res="task1_dryrun")),
]
NOTEBOOKS["11_task1_full.ipynb"] = [
    ("markdown", """# PA4 · Task 1 · full run (unattended, ~3-4 h)
**GPU T4 x2**, Internet On, secrets `GH_TOKEN` + `HF_TOKEN`.
Start with **Save Version → Save & Run All (Commit)** and close the tab.
GPU 0 runs the FP16 baseline and all pruning conditions (P1, P2, 2:4, P3 incl. its development-set
selection); GPU 1 runs all quantization conditions (Q1, Q2, the INT2 sensitivity pass, Fisher traces, Q3 incl.
its development-set selection). Every condition is evaluated, timed and pushed to GitHub as it finishes; the
summary tables/figures and the done marker `results/task1/_status/all.done` are pushed at the end.
If the session stops early, run this notebook again: finished conditions are skipped."""),
    ("code", BOOTSTRAP),
    ("code", RUN.format(dry=False, hours=11.4, k=1)),
    ("code", TASK1_STATUS.format(res="task1")),
]

# ------------------------------------------------------------------ Task 2
T2_RUN = """import os, time
DRY_RUN = {dry}
os.environ["PA4_DRY_RUN"] = "1" if DRY_RUN else "0"
# stop starting new work before Kaggle's 12 h limit (counted from session start)
os.environ["PA4_DEADLINE"] = str(float(os.environ["PA4_SESSION_START"]) + {hours} * 3600)
print("deadline in %.2f h" % ((float(os.environ["PA4_DEADLINE"]) - time.time()) / 3600))
!python -m pa4.task2.{mod} run 2>&1 | tee -a /kaggle/working/task2{part}_pipeline.log"""

T2_STATUS = """# What finished (also pushed to GitHub under results/{res}/), timings, estimate, logs
!ls results/{res}/_status/
!python -m pa4.task2.estimate {part} {res}
!head -c 5000 results/{res}/summary/summary_{part}.md 2>/dev/null || true
!tail -n 25 /kaggle/working/task2_logs/{logs}*.log"""

NOTEBOOKS["20_task2ab_check.ipynb"] = [
    ("markdown", """# PA4 · Task 2 · Parts A + B · quick check (~15-20 min, interactive)
**GPU T4 x2**, Internet On, secrets `GH_TOKEN` + `HF_TOKEN`. Plain **Run All**, then stop the session.
Runs the MQAR data checks (supplied generator self-check + validator), then the whole A+B pipeline in miniature
(`PA4_DRY_RUN=1`): Part A at L = 256 / 1024 / 8192 with 2 timed repetitions, the Part B forward sweep and
runtime table (GPU 0), and 6 MQAR runs of 1,000 updates (both GPUs). Measures speed and memory for the full-run
estimate. Results go to `results/task2_dryrun/` (never used in the report)."""),
    ("code", BOOTSTRAP),
    ("code", T2_RUN.format(dry=True, hours=1.0, mod="pipeline_ab", part="ab")),
    ("code", T2_STATUS.format(res="task2_dryrun", part="ab", logs="ab_")),
]
NOTEBOOKS["21_task2ab_full.ipynb"] = [
    ("markdown", """# PA4 · Task 2 · Parts A + B · full run (unattended)
**GPU T4 x2**, Internet On, secrets `GH_TOKEN` + `HF_TOKEN`.
Start with **Save Version → Save & Run All (Commit)** and close the tab.
GPU 0 first runs Part A (all lengths, both dtypes, 10 timed repetitions), the Part B forward-only sweep and the
runtime table alone and in sequence; then both GPUs train the 42 MQAR runs (14 configurations x 3 seeds) from one
shared queue. Every finished job is pushed to GitHub with a done marker in `results/task2/_status/`; the summary
and figures and `ab_all.done` are pushed at the end. If the session stops early, run this notebook again:
finished jobs are skipped."""),
    ("code", BOOTSTRAP),
    ("code", T2_RUN.format(dry=False, hours=11.4, mod="pipeline_ab", part="ab")),
    ("code", T2_STATUS.format(res="task2", part="ab", logs="ab_")),
]

NOTEBOOKS["22_task2c_check.ipynb"] = [
    ("markdown", """# PA4 · Task 2 · Part C · quick check (~10-15 min, interactive)
**GPU T4 x2**, Internet On, secrets `GH_TOKEN` + `HF_TOKEN`. Plain **Run All**, then stop the session.
Downloads Qwen2.5-1.5B-Instruct at the locked revision, then runs Part C in miniature (`PA4_DRY_RUN=1`): C1 cache
validation on 2 prompts (GPU 1), the 6 qualitative prompts with all policies (both GPUs), the C5 encode/decode
benchmark with 2 repetitions (GPU 0), and one 1,000-update run of the Part B B3 curriculum intervention (GPU 1).
Measures seconds per prompt for the full-run estimate. Results go to
`results/task2_dryrun/` (never used in the report)."""),
    ("code", BOOTSTRAP),
    ("code", T2_RUN.format(dry=True, hours=1.0, mod="pipeline_c", part="c")),
    ("code", T2_STATUS.format(res="task2_dryrun", part="c", logs="c_")),
]
NOTEBOOKS["23_task2c_full.ipynb"] = [
    ("markdown", """# PA4 · Task 2 · Part C · full run (unattended)
**GPU T4 x2**, Internet On, secrets `GH_TOKEN` + `HF_TOKEN`.
Start with **Save Version → Save & Run All (Commit)** and close the tab.
GPU 1 runs the C1 cache validation (18 prompts), the odd-indexed prompts and then the three Part B B3 curriculum
runs (dense K=16, seeds 6304-6306, 4,500 updates); GPU 0 first runs the C5 encode/decode benchmark (batch 1 and 8,
2,048 and 4,096 tokens, 10 repetitions) and then the even-indexed prompts. The B3 training streams are generated
before any GPU work starts.
All 180 prompts are evaluated with the FP16 reference and every cache policy; rows are pushed to GitHub every 10
prompts. The summary, figures and `c_all.done` are pushed at the end. If the session stops early, run this
notebook again: finished prompts are skipped."""),
    ("code", BOOTSTRAP),
    ("code", T2_RUN.format(dry=False, hours=11.4, mod="pipeline_c", part="c")),
    ("code", T2_STATUS.format(res="task2", part="c", logs="c_")),
]

# ------------------------------------------------------------------ Task 3
T3_STATUS = """# What finished (also pushed to GitHub under results/{res}/), checks, estimate, logs
import json, glob, os
!ls results/{res}/_status/
for f in ["results/{res}/sampler/toy_chi2.json", "results/{res}/checks/real_model_checks.json",
          "results/task3/checks/supplied_prefix_bank_script.json", "results/{res}/checks/tokenizer_check.json"]:
    if os.path.exists(f):
        d = json.load(open(f)); print(f, "pass:", d.get("pass"), "| returncode:", d.get("returncode"))
for f in sorted(glob.glob("results/{res}/_status/*.failed")):
    print("FAILED", f); print(open(f).read()[-1500:])
!python -m pa4.task3.estimate results/{res}
!head -c 4000 results/{res}/summary/summary.md 2>/dev/null || true
!tail -n 15 /kaggle/working/task3_logs/worker*.log"""

NOTEBOOKS["30_task3_check.ipynb"] = [
    ("markdown", """# PA4 · Task 3 · quick check (~20 min, interactive)
**GPU T4 x2**, Internet On, secrets `GH_TOKEN` + `HF_TOKEN`. Plain **Run All**, then stop the session.
Downloads Qwen2.5-1.5B-Instruct and Qwen2.5-0.5B-Instruct at the locked revisions, runs the CPU checks (data,
tokenizer / chat-template agreement, the 100,000-sequence toy chi-square sampler validation), probes the supplied
prefix-bank script (2 prompts, unmodified), then the whole Task 3 pipeline in miniature (`PA4_DRY_RUN=1`):
real-model sampler checks, microbenchmarks, 7-prompt banks, the 4 distillation runs with 800 scored tokens each,
merges, own-student banks, distribution evaluation, standalone accuracy and a mini speculative benchmark on both
GPUs. Prints a full-run time estimate. Results go to `results/task3_dryrun/` (never used in the report)."""),
    ("code", BOOTSTRAP),
    ("code", RUN.format(dry=True, hours=1.0, k=3)),
    ("code", T3_STATUS.format(res="task3_dryrun")),
]
NOTEBOOKS["31_task3_full.ipynb"] = [
    ("markdown", """# PA4 · Task 3 · full run (unattended, ~4 h)
**GPU T4 x2**, Internet On, secrets `GH_TOKEN` + `HF_TOKEN`.
Start with **Save Version → Save & Run All (Commit)** and close the tab.
CPU checks and the toy chi-square validation first; then two GPU workers share one job queue: real-model sampler
checks, Step 2 baseline (original draft, gamma 2 / 4, 2 repetitions, 120 prompts) and microbenchmarks, the teacher /
original-draft / exact-speculative prefix banks, the four distillation runs (off/on-policy x seeds 6304/6305,
40,000 teacher-scored tokens each), merges (HF Hub), own-student banks, the distribution comparison, standalone
accuracy, and the Step 6 benchmark (repetition r on GPU r: 5 drafts x gamma 2 / 4, 120 prompts, counterbalanced, plus
the fixed-64-token diagnostic and the unmerged-adapter timing). Every job is pushed to GitHub with a done marker in
`results/task3/_status/`; the summary, figures and `all.done` are pushed at the end. If the session stops early, run
this notebook again: finished jobs are skipped and training resumes from its recovery checkpoint."""),
    ("code", BOOTSTRAP),
    ("code", RUN.format(dry=False, hours=11.4, k=3)),
    ("code", T3_STATUS.format(res="task3")),
]

if __name__ == "__main__":
    here = Path(__file__).parent
    for name, cells in NOTEBOOKS.items():
        (here / name).write_text(json.dumps(nb(cells, gpu=GPU.get(name, True)), indent=1))
        print("wrote", here / name)
