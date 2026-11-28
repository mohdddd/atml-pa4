"""Write the environment report (GPU, versions, disks) and pip freeze to results/env/."""
from __future__ import annotations

import subprocess
import sys

from pa4.common.envinfo import env_report
from pa4.common.paths import results_dir
from pa4.common.runlog import write_json

if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "kaggle"
    d = results_dir("env")
    rep = env_report()
    write_json(d / f"{tag}_env.json", rep)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (d / f"{tag}_pip_freeze.txt").write_text(freeze)
    print(rep)
