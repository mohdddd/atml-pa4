# ATML (EE-5102/CS-6304) Fall 2026 — Programming Assignment 4

Code, configurations, data selections and machine-readable results for PA4 (model compression, efficient
attention and KV-cache memory, draft-model distillation for speculative decoding).

| Task | Status |
|---|---|
| Data: fixed public selections (`scripts/fetch_data.py`) | in progress |
| 1 — Pruning and quantization of Qwen2.5-1.5B | in progress |
| 2 — Attention and context memory | not started |
| 3 — Draft distillation and speculative decoding | not started |

## Layout
```
pa4/common/            paths, git sync from Kaggle, seeds, logging, environment report
pa4/task1/             Task 1 package (config, data, compression methods, evaluation, pipeline, aggregation)
configs/task1/         every setting used for reported numbers
splits/common/         locked public selections from the course data repo + HF revision lock + manifest
results/<task>/        per-condition results (JSON / JSONL.gz / CSV); results/env/ = Kaggle environment
figures/<task>/        figures generated from saved results
kaggle/                generated Kaggle notebooks (python kaggle/make_notebooks.py)
scripts/               data preparation and environment report
tests/                 unit tests
```

## Data
Course data repository: https://github.com/AbDu11aHHH/atml-pa4-datasets, pinned at commit
`6a0a9ec9da7ef3d313ee3036cfec493886723644` (`pa4/common/paths.py`). `scripts/fetch_data.py` runs its
`scripts/setup_data.py --public` and checks, then copies the locked selections and
`local_source_revisions.json` (resolved Hugging Face commits of datasets and models) into `splits/common/`.

## Running on Kaggle
Import a notebook from `kaggle/` (File → Import Notebook → GitHub `mohdddd/atml-pa4`), set the accelerator
(GPU T4 x2, or None for `01_fetch_data`), Internet On, and attach the secrets `GH_TOKEN` (fine-grained PAT,
Contents read/write on this repo) and `HF_TOKEN`. The bootstrap cell clones this repo and the data repo into
`/tmp`, installs `requirements.txt` and the package; results are pushed back to `results/`.
