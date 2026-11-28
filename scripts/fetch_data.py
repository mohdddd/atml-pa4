"""Materialise the fixed public PA4 data selections and copy them into this repo.

Clones the course data repository (atml-pa4-datasets) at a pinned commit, runs its own
`scripts/setup_data.py --public` (fixed row selections; resolves and locks the HF dataset/model
commits), runs its checks, then copies the locked selections + revision lock into splits/common/
and writes splits/common/data_manifest.json (sha256 + counts of every file).

    python scripts/fetch_data.py            # needs Internet + Hugging Face access (run on Kaggle)
"""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from pa4.common.paths import DATA_REPO, DATA_REPO_COMMIT, DATA_REPO_URL, LOCKED, SOURCE_REVISIONS, SPLITS


def sh(*cmd, cwd=None):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), cwd=cwd, check=True)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def clone_data_repo() -> None:
    if not (DATA_REPO / ".git").exists():
        DATA_REPO.parent.mkdir(parents=True, exist_ok=True)
        sh("git", "clone", DATA_REPO_URL, DATA_REPO)
    sh("git", "-C", DATA_REPO, "checkout", "-q", DATA_REPO_COMMIT)
    head = subprocess.run(["git", "-C", str(DATA_REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert head == DATA_REPO_COMMIT, head


def main() -> None:
    clone_data_repo()
    lock_src = DATA_REPO / "data" / "local_source_revisions.json"
    if SOURCE_REVISIONS.exists() and not lock_src.exists():  # reuse revisions locked on an earlier run
        shutil.copy2(SOURCE_REVISIONS, lock_src)
    py = sys.executable
    # The data repo's SHA256SUMS.json lists one staff-only script that is not in the public repo
    # (scripts/check_release_STAFF_LEGACY.py); every other listed file (all data files) must match.
    r = subprocess.run([py, "scripts/verify_checksums.py"], cwd=DATA_REPO, capture_output=True, text=True)
    print(r.stdout, r.stderr)
    failed = [ln.strip()[2:].strip() for ln in r.stdout.splitlines() if ln.strip().startswith("- ")]
    if r.returncode != 0 and set(failed) - {"scripts/check_release_STAFF_LEGACY.py"}:
        raise RuntimeError(f"data repo checksum failures: {failed}")
    checksum_note = {"returncode": r.returncode, "failed": failed}
    sh(py, "scripts/validate_assets.py", cwd=DATA_REPO)
    sh(py, "scripts/setup_data.py", "--public", cwd=DATA_REPO)
    sh(py, "scripts/check_setup.py", cwd=DATA_REPO)

    LOCKED.mkdir(parents=True, exist_ok=True)
    manifest = {"data_repo": DATA_REPO_URL, "data_repo_commit": DATA_REPO_COMMIT,
                "data_repo_checksums": checksum_note, "files": {}}
    for src in sorted((DATA_REPO / "data" / "public_locked").glob("*.jsonl.gz")):
        dst = LOCKED / src.name
        shutil.copy2(src, dst)
        with gzip.open(dst, "rt", encoding="utf8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        info = {"sha256": sha256(dst), "bytes": dst.stat().st_size, "records": len(rows)}
        if rows and "scored_tokens" in rows[0]:
            info["scored_tokens"] = sum(r["scored_tokens"] for r in rows)
            info["source_docs"] = len({r["source_row"] for r in rows})
        manifest["files"][f"public_locked/{src.name}"] = info
    shutil.copy2(lock_src, SOURCE_REVISIONS)
    manifest["source_revisions"] = json.loads(SOURCE_REVISIONS.read_text())
    # bundled (git-tracked) data-repo files used by later tasks: record their hashes too
    for rel in ["data/mqar/mqar_test.jsonl.gz", "data/mqar/mqar_development.jsonl.gz",
                "data/kv_retrieval/kv_retrieval_cases.jsonl.gz", "data/short_form/short_train.jsonl",
                "data/short_form/short_test.jsonl"]:
        manifest["files"][f"data_repo/{rel}"] = {"sha256": sha256(DATA_REPO / rel), "bytes": (DATA_REPO / rel).stat().st_size}
    (SPLITS / "common" / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
