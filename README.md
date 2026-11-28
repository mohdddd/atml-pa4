# ATML (EE-5102/CS-6304) Fall 2026 — Programming Assignment 4

Code, configurations, data selections and machine-readable results for PA4: model compression (Task 1),
efficient attention and KV-cache memory (Task 2), draft-model distillation for speculative decoding (Task 3).

| Task | Status | Results |
|---|---|---|
| Data: fixed public selections (`scripts/fetch_data.py`) | done | `splits/common/` |
| 1 — Pruning and quantization of Qwen2.5-1.5B | done (full run, all 22 conditions) | `results/task1/`, `figures/task1/`, `docs/task1_notes.md` |
| 2 — Attention and context memory | in progress | |
| 3 — Draft distillation and speculative decoding | not started | |

## Layout
```
pa4/common/            paths, git sync from Kaggle, seeds, logging, environment report
pa4/task1/             Task 1 package: config, data, modeling, prune, quant (incl. AWQ-style scaling), alloc,
                       fisher, diagnostics, evaluate, resources, pipeline, aggregate
configs/task1/         every setting used for reported numbers (resolved copies next to each result folder)
splits/common/         locked public selections from the course data repo + HF revision lock + manifest
results/task1/<cond>/  metrics.json, resources.json, diag.json, extra.json, ppl_*.jsonl.gz, hellaswag.jsonl.gz
results/task1/summary/ summary.md + CSVs (conditions, bootstrap, per-projection / block errors, candidates)
results/env/           Kaggle environment report and pip freeze
figures/task1/         figures generated from saved results
docs/                  per-task notes: settings, design choices, evidence map, caveats
kaggle/                generated Kaggle notebooks (python kaggle/make_notebooks.py)
scripts/               data preparation, environment report, tiny local test model
tests/                 unit tests (python -m pytest tests -q)
```

## Environment
Kaggle GPU image (2× Tesla T4, Python 3.13, torch 2.11.0+cu130, CUDA 13.0) plus `requirements.txt`
(`transformers==4.57.1`, `huggingface_hub==0.36.2` as required by the manual's shared conventions). The exact
resolved environment of the runs is in `results/env/kaggle_t4_env.json` and `results/env/kaggle_t4_pip_freeze.txt`.
Model and dataset commits are locked in `splits/common/local_source_revisions.json`.

## Data
Course data repository: https://github.com/AbDu11aHHH/atml-pa4-datasets, pinned at commit
`6a0a9ec9da7ef3d313ee3036cfec493886723644` (`pa4/common/paths.py`). `scripts/fetch_data.py` runs its
`scripts/setup_data.py --public` and checks, then copies the locked selections and `local_source_revisions.json`
(resolved Hugging Face commits of datasets and models) into `splits/common/` with sha256 hashes
(`splits/common/data_manifest.json`). The data repo's `SHA256SUMS.json` lists one staff script that is not in the public
repository; every data file matches.

## Running on Kaggle
Import a notebook from `kaggle/` (File → Import Notebook → GitHub `mohdddd/atml-pa4`), set the accelerator
(GPU T4 x2, or None for `01_fetch_data`), Internet On, and attach the secrets `GH_TOKEN` (fine-grained PAT,
Contents read/write on this repo) and `HF_TOKEN`. The bootstrap cell clones this repo and the data repo into
`/tmp`, installs `requirements.txt` and the package; results are pushed back to `results/`.

| Notebook | Purpose | Time on 2× T4 |
|---|---|---|
| `01_fetch_data.ipynb` | `setup_data.py --public`, push `splits/common/` (CPU) | ~2 min |
| `10_task1_check.ipynb` | environment report + Task 1 pipeline in miniature (`results/task1_dryrun/`, not reported) | ~15 min |
| `11_task1_full.ipynb` | Task 1 full run (Save & Run All); resumable: finished conditions are skipped | ~1 h 55 min |

## Task 1 — Model compression (pruning and quantization)

**Reproduce:** `kaggle/11_task1_full.ipynb`, i.e. `python -m pa4.task1.pipeline run` on a 2-GPU machine (queue
`prune` on GPU 0, `quant` on GPU 1; or `python -m pa4.task1.pipeline worker --queue prune|quant`), then
`python -m pa4.task1.pipeline aggregate` (CPU; rebuilds `results/task1/summary/` and `figures/task1/` from the
saved files only, deterministically).

| Output | Content |
|---|---|
| `results/task1/summary/summary.md` | quality table with paired changes vs FP16, bootstrap intervals, resources, selection effort, matched-budget checks, development vs held-out, theoretical vs measured |
| `results/task1/summary/conditions.csv`, `bootstrap.csv`, `per_projection_errors.csv`, `block_errors.csv`, `p3_candidates.csv`, `q3_candidates.csv`, `qualitative.json` | machine-readable versions |
| `results/task1/<cond>/` | one folder per condition: `fp16`, `p1_s{25,50,75}`, `p2_s{25,50,75}`, `p2_24`, `p3_s{50,75}`, `q1_b{8,4,3}`, `q2_b{8,4,3}`, `q2_b2` (Q3 probe only), `q3_int4`, `q3_int3`; plus `p3_dev/`, `q3_dev/` (selection), `fisher/` |
| `figures/task1/*.png` | 8 figures (quality vs sparsity / packed bytes, P3 and Q3 sensitivity + maps, calibration vs held-out, per-projection and per-block errors, mask overlap) |

**Settings** (`configs/task1/task1.yaml`): `Qwen/Qwen2.5-1.5B` FP16 at revision `8faed761…`, SDPA; eligible =
q/k/v/o/gate/up/down of all 28 blocks (embedding/tied LM head, norms and biases uncompressed, tied weights counted once);
128 × 512 C4-train calibration sequences, 32 × 512 C4-train development sequences (selection only); WikiText-2 test and
C4 validation, 50,000 scored tokens each, independent ≤512-token windows, first token unscored; HellaSwag zero-shot
(lm-eval `hellaswag` v1.0 formatting) on the 2,000 supplied IDs for FP16, the three 50% pruning methods and the six
INT4/INT3 variants, first 512 IDs otherwise; latency at batch 1 with 2 warm-ups + 5 CUDA-synchronised repetitions
(prefill 512/2048, 64-token greedy decode); paired bootstrap 10,000 resamples, seed 6304.

**Choices the manual leaves open** (details in `docs/task1_notes.md`):
- Per-row masks with exactly round(s·d_in) zeros, stable tie-break (lower column pruned first); Wanda statistics
  collected sequentially through the already-pruned blocks; 2:4 keeps the top-2 Wanda scores of each 4 contiguous inputs.
- Sparse storage format: 1 mask bit per eligible weight + 2 bytes per nonzero (byte-padded per matrix).
- P3: allocation unit = block; sensitivity candidates = OWL outlier ratio (M ∈ {3,5,7,10}) and an isolated
  one-block-pruned calibration error; OWL linear rule with λ ∈ {0.04, 0.08, 0.12}, projection onto [0.10, 0.85]
  with the exact P1/P2 zero count; selected by development NLL (50%: OWL M = 7, λ = 0.08; 75%: isolated probe, λ = 0.12).
- Quantizer (Q1/Q2/Q3): asymmetric, group 128 along inputs, FP16 scale (≥1e-5), integer zero-point packed at b bits,
  round-half-to-even, no clipping; codes packed as one little-endian bitstream per matrix.
- Q2: AWQ-style scale search (llm-awq rule s = mean|x|^α normalised, 20-point α grid, module-output MSE), inverse scales
  folded into `input_layernorm`, `v_proj` (GQA-tied o_proj scales), `post_attention_layernorm` and `up_proj`.
  Reproduced from AWQ: activation-aware per-channel scale search and folding with group-wise INT-b weights.
  Not reproduced: AWQ's clipping search, real low-bit kernels and the optimised inference engine (weights are
  dequantized to FP16 for evaluation; packed bytes are calculated and verified by actual bit-packing).
- Q3: allocation unit = projection, bits {2,3,4,8}; sensitivity candidates = empirical-Fisher-weighted ‖ΔW‖²
  (HAWQ-V2 style) and relative output error; greedy knapsack under the Q2 INT4/INT3 packed-byte budgets; selected by
  development NLL (Fisher measure for both budgets).
- Every model is executed densely in FP16 (no sparse/low-bit kernels), so measured latency and memory do not change;
  the two queues ran concurrently on two GPUs (timing noise up to ~±8% between identical dense models).

**Known gaps / caveats:** see `docs/task1_notes.md` §5.

## Attribution of reused external code and methods
| What | Source | Used in |
|---|---|---|
| HellaSwag preprocessing, prompt format, `_encode_pair` tokenisation and acc_norm convention (re-implemented) | EleutherAI lm-evaluation-harness (MIT), `lm_eval/tasks/hellaswag`, `lm_eval/models/huggingface.py` | `pa4/task1/data.py`, `pa4/task1/evaluate.py` |
| Wanda score and sequential layer-wise calibration loop (re-implemented) | Sun et al. 2024, github.com/locuslab/wanda (MIT) | `pa4/task1/prune.py` |
| OWL outlier ratio and layerwise sparsity formula (re-implemented) | Yin et al. 2024, github.com/luuyin/OWL (MIT) | `pa4/task1/prune.py`, `pa4/task1/alloc.py` |
| AWQ scale rule, α grid and scale-group structure (re-implemented, simplified) | Lin et al. 2024, github.com/mit-han-lab/llm-awq (MIT) | `pa4/task1/quant.py` |
| Fisher-trace mixed-precision sensitivity (idea) | Dong et al. 2020 (HAWQ-V2) | `pa4/task1/fisher.py`, `pa4/task1/alloc.py` |
| Data selection scripts (run unmodified) | course data repository `atml-pa4-datasets` | `scripts/fetch_data.py` |
| Libraries | PyTorch, Hugging Face transformers / datasets / huggingface_hub, NumPy, pandas, SciPy, matplotlib | throughout |
