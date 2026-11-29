# ATML (EE-5102/CS-6304) Fall 2026 — Programming Assignment 4

Code, configurations, data selections and machine-readable results for PA4: model compression (Task 1),
efficient attention and KV-cache memory (Task 2), draft-model distillation for speculative decoding (Task 3).

| Task | Status | Results |
|---|---|---|
| Data: fixed public selections (`scripts/fetch_data.py`) | done | `splits/common/` |
| 1 — Pruning and quantization of Qwen2.5-1.5B | done (full run, all 22 conditions) | `results/task1/`, `figures/task1/`, `docs/task1_notes.md` |
| 2 — Attention and context memory | done (A: 96 benchmark conditions; B: 45 MQAR runs; C: 180 prompts × 6 cache policies; audit 44/44) | `results/task2/`, `figures/task2/`, `docs/task2_notes.md` |
| 3 — Draft distillation and speculative decoding | done (4 distillation runs, 7 prefix banks, 120 prompts × 5 drafts × γ 2/4 × 2 reps; audit 106/106) | `results/task3/`, `figures/task3/`, `docs/task3_notes.md` |

## Layout
```
pa4/common/            paths, git sync from Kaggle, seeds, logging, environment report
pa4/task1/             Task 1 package: config, data, modeling, prune, quant (incl. AWQ-style scaling), alloc,
                       fisher, diagnostics, evaluate, resources, pipeline, aggregate
pa4/task2/             Task 2 package: attention (Part A operators), part_a, mqar_ops / mqar / part_b (MQAR),
                       kvcache / part_c (KV cache), pipeline_ab, pipeline_c, aggregate, estimate
pa4/task3/             Task 3 package: specdec (exact speculative sampler, target-only and batched samplers, toy
                       Markov LM), sampler_tests, data, models, distill, banks, dist_eval, bench, standalone, costmodel,
                       pipeline, aggregate, estimate
configs/task1/, configs/task2/, configs/task3/  every setting used for reported numbers (resolved copies next to each result folder)
splits/common/         locked public selections from the course data repo + HF revision lock + manifest
splits/task3/          Task 3 prompt IDs (800-prompt distillation pool, 120 held-out prompts, template families)
results/task1/<cond>/  metrics.json, resources.json, diag.json, extra.json, ppl_*.jsonl.gz, hellaswag.jsonl.gz
results/task1/summary/ summary.md + CSVs (conditions, bootstrap, per-projection / block errors, candidates)
results/env/           Kaggle environment report and pip freeze
figures/task1/         figures generated from saved results
docs/                  per-task notes: settings, design choices, evidence map, caveats
kaggle/                generated Kaggle notebooks (python kaggle/make_notebooks.py)
scripts/               data preparation, environment report, tiny local test models, supplied bank-script probe,
                       per-task audits against the manual (task1_audit.py, task2_audit.py, task3_audit.py)
tests/                 unit tests (python -m pytest tests -q)
```

## Environment
Kaggle GPU image (2× Tesla T4, Python 3.13, torch 2.11.0+cu130, CUDA 13.0) plus `requirements.txt`
(`transformers==4.57.1`, `huggingface_hub==0.36.2` as required by the manual's shared conventions; `peft==0.17.1` for
Task 3). `requirements-lock.txt` pins the exact versions of every package used in the reported runs; the full resolved
environment is in `results/env/kaggle_t4_env.json` and `results/env/kaggle_t4_pip_freeze.txt`.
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
| `20_task2ab_check.ipynb` | Task 2 Parts A + B in miniature (`results/task2_dryrun/`, not reported) | ~15 min |
| `21_task2ab_full.ipynb` | Task 2 Parts A + B full run; resumable (finished jobs skipped) | ~1-1.5 h |
| `22_task2c_check.ipynb` | Task 2 Part C in miniature (`results/task2_dryrun/`, not reported) | ~10-15 min |
| `23_task2c_full.ipynb` | Task 2 Part C full run; resumable (finished prompts skipped) | ~45-60 min |
| `30_task3_check.ipynb` | Task 3 pipeline in miniature (`results/task3_dryrun/`, not reported) + full-run estimate | ~25 min |
| `31_task3_full.ipynb` | Task 3 full run (Save & Run All); resumable (finished jobs skipped, training from recovery checkpoints) | ~2.9 h |

## Task 1 — Model compression (pruning and quantization)

**Reproduce:** `kaggle/11_task1_full.ipynb`, i.e. `python -m pa4.task1.pipeline run` on a 2-GPU machine (queue
`prune` on GPU 0, `quant` on GPU 1; or `python -m pa4.task1.pipeline worker --queue prune|quant`), then
`python -m pa4.task1.pipeline aggregate` (CPU; rebuilds `results/task1/summary/` and `figures/task1/` from the
saved files only, deterministically). Audit against the manual from the result files:
`python scripts/task1_audit.py` (→ `results/task1/summary/audit.json`, 73 checks).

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

## Task 2 — Attention and context memory

**Reproduce:** `kaggle/21_task2ab_full.ipynb` = `python -m pa4.task2.pipeline_ab run` (MQAR data checks, then
worker 0 runs Part A, the Part B forward sweep and runtime table alone on its GPU, and both workers share the 42 MQAR
training runs) and `kaggle/23_task2c_full.ipynb` = `python -m pa4.task2.pipeline_c run` (C1 checks + odd prompts on
GPU 1, even prompts + C5 benchmark on GPU 0). Tables and figures: `python -m pa4.task2.aggregate a b c` (CPU, reads
only saved files). Unit tests: `python -m pytest tests/test_task2_core.py -q` (~5 s, CPU; tiny random models).
Audit against the manual from the result files: `python scripts/task2_audit.py` (→ `results/task2/summary/audit.json`).
Local CPU dry run: `PA4_T2_TINY=1 PA4_NO_PUSH=1 python -m pa4.task2.pipeline_ab run`, and for Part C
`python scripts/make_tiny_local_t2.py /tmp/t && PA4_T2_TINY=1 PA4_T2_MODEL_DIR=/tmp/t PA4_NO_PUSH=1 python -m pa4.task2.pipeline_c run`.

| Output | Content |
|---|---|
| `results/task2/summary/summary_ab.md`, `summary_c.md` | every table of Parts A, B, C (with the CSVs next to them) |
| `results/task2/a/` | `correctness.jsonl`, `tiles.jsonl`, `causality.json`, `edge_cases.json`, `bench.jsonl`, `backends.json` |
| `results/task2/b/<run>/seed<s>/` | `curve.jsonl` (train every 10 updates, dev at 500…4500), `metrics.json` (all 9 test cells, test-time masks), `resources.json`, `test_per_query*.parquet`, `final.safetensors` (FP32, ~1.8 MB) |
| `results/task2/b/` | `data_check.json`, `theory.json`, `sweep.jsonl`, `runtime.jsonl` |
| `results/task2/c/` | `prompts_worker{0,1}.jsonl` (one row per prompt: FP16 reference + every policy), `c1_checks.jsonl`, `bench.jsonl`, `qualitative/*.json` |
| `figures/task2/*.png` | error / latency / memory vs length; learning curves, accuracy by load, distance × load heatmap, forward sweep; accuracy breakdowns, encode/decode benchmark, selection masks |

**Settings** (`configs/task2/task2.yaml`):
- **A:** B=2, H=4, d=64, L ∈ {256…8192}, FP16 and FP32, N(0,1) inputs (seed 6304); 3 warm-ups + 10
  CUDA-synchronised repetitions, forward-only and forward+backward separately; peak allocated/reserved memory; SDPA
  backend from the profiler plus forced flash / efficient / math / cuDNN.
- **B:** 2 pre-LN blocks, d=128, 4×32 heads, MLP 512, LayerNorm, GELU, learned embeddings ×√128 + sinusoidal
  positions, vocab 256, 64-way value head; AdamW 8e-4, wd 0.01, batch 32, 4,500 updates, 200 warm-up then linear to
  15%, clip 1.0, FP32; seeds 6304/6305/6306; supplied generator (T=256) for training, frozen dev/test files for
  evaluation.
- **C:** `Qwen/Qwen2.5-1.5B-Instruct` FP16 at revision `989aa798…`, SDPA, Qwen chat template (default system
  prompt), greedy, ≤12 new tokens, answer = first standalone 5-digit run; per-prompt budget = serialized bytes of
  uniform INT4 channel-K/token-V (group 64, FP16 scale + FP16 offset, trailing L mod 64 tokens FP16) at the
  pre-question compression point; 10,000 paired bootstrap resamples.

**Choices the manual leaves open** (details and justification in `docs/task2_notes.md`):
- A: dense FP16 = FP16 matmuls with FP32 mask/softmax; rows without any visible key output 0; two tiled backward
  variants (plain autograd, labelled as storing all tile intermediates, and a hand-written recompute backward);
  neither is a fused FlashAttention kernel.
- B: 64-way value classifier (chance 1/64); seed-specific index ranges of the supplied training stream (identical
  across architectures at a seed); every model evaluated on all 9 (K, regime) test cells; dev curves at the 6
  checkpoints, test at update 4,500 only; GPT-2-style N(0, 0.02) init; embedding scale √d chosen from training loss
  only in a CPU pilot (no dev/test data); training uses explicit dense boolean masks for window / dilated heads
  (correctness implementation), structured O(T·64) versions are timed in the sweep; a test-time-only top-64
  content-selected diagnostic on the dense models (not a required condition).
- B3 (reported): a near→mixed training curriculum for dense attention at K=16 (batches all-near until update 2,000,
  linear to all-mixed by 3,500, pure mixed afterwards), 0 extra parameters; chosen after the A+B results from the
  training / dev curves (dense K=16 mixed stuck at the 1/K plateau while near-only training learns), prediction fixed
  in the config before its run (Part C notebooks, GPU 1). The first pre-registered design (delta-rule selective state
  updates vs ELU+1, state matched exactly at 4,224 elements, +0.24 % parameters) is retained as an unsuccessful design.
- C: prefill context → question-aware scoring with the reference's suffix queries (forward pre-hooks, FP32 masked
  attention on the cached rotary keys; SDPA kept for generation) → compress → suffix + decode on the compressed cache
  (logical rotary positions, physical cache positions); selection per (layer, KV head), equal count, GQA group sum, no
  pooling (simplified SnapKV-inspired policy, not full SnapKV); uint16 indices counted for question-aware and hybrid;
  INT4 layouts quantize every complete 64-token block of new FP16 tokens before the next step; hybrid keeps new tokens
  FP16; no development prompts (the manual fixes all retention parameters).

**Known gaps / caveats:** see `docs/task2_notes.md` §5 (Python tiled reference, gradient reference only up to
L = 4096, B3 changed after the A+B results, training plateaus within the fixed budget, dense-mask training cost,
encoded prompt lengths above the nominal targets, packed storage vs allocated memory).

## Task 3 — Draft-model distillation and speculative decoding

**Reproduce:** `kaggle/31_task3_full.ipynb` = `python -m pa4.task3.pipeline run` (2× T4, one session of about 2.9 h).
The parent runs the CPU checks (data disjointness and template families, tokenizer / chat-template agreement on 920
prompts, the 100,000-sequence toy chi-square sampler validation) and probes the supplied prefix-bank script
(`scripts/probe_prefix_bank_script.py`). Then two GPU workers share one claim-based job queue (`_status/*.done`):
real-model sampler checks, the Step 2 baseline and microbenchmarks, the prefix banks, the four distillation runs,
merges, own-student banks, the distribution evaluation, standalone accuracy, and the Step 6 benchmark (repetition r on
GPU r), the fixed-64 diagnostic and the unmerged-adapter timing. The run is resumable: finished jobs are skipped, and
training resumes from recovery checkpoints. `kaggle/30_task3_check.ipynb` is the same pipeline in miniature
(`PA4_DRY_RUN=1` → `results/task3_dryrun/`, never reported).
- Tables and figures: `python -m pa4.task3.aggregate` (CPU, reads only saved files; a rerun reproduces every CSV).
- Audit against the manual from the result files: `python scripts/task3_audit.py` (→ `results/task3/summary/audit.json`).
- Unit tests: `PA4_DATA_REPO=<data repo clone> python -m pytest tests/test_task3_core.py -q` (~40 s, CPU, tiny random
  models).
- Toy validation alone: `python -m pa4.task3.sampler_tests toy`.
- Local CPU pipeline: `python scripts/make_tiny_local_t3.py /tmp/t3 && PA4_T3_TINY=1 PA4_T3_TARGET_DIR=/tmp/t3/target
  PA4_T3_DRAFT_DIR=/tmp/t3/draft PA4_NO_PUSH=1 python -m pa4.task3.pipeline run`.

| Output | Content |
|---|---|
| `results/task3/summary/summary.md` + CSVs | every table: sampler checks, distillation costs, distribution alignment, benchmarks, cost model, bootstrap CIs, standalone accuracy, amortisation, qualitative continuations |
| `results/task3/sampler/`, `checks/` | toy chi-square + joint table; data, tokenizer and real-model checks; supplied-script probe (`results/task3/checks/supplied_prefix_bank_script.json`) |
| `results/task3/train/<run>/` | `train_log.jsonl` (per update), `presentations.jsonl` (source ID, rollout seed, response IDs, termination, scored tokens), `resources.json`, `config_resolved.yaml`, `adapter.pt` (FP32 LoRA, 4.4 MB); `train/pool_s<seed>.jsonl` (off-policy teacher pools) |
| `results/task3/merge/`, `banks/`, `dist/` | merge checks; 7 prefix banks; per-prefix metrics, teacher top tokens, PIT values |
| `results/task3/bench/`, `standalone/` | per (prompt, draft, γ, repetition) speculative + adjacent target-only rows with per-round timings; microbenchmarks; standalone outputs and scores |
| `figures/task3/*.png` | toy joint probabilities, distillation curves, expected acceptance by position / bank × draft, PIT consistency, time decomposition, measured vs projected speedup, expected vs measured acceptance |

Merged FP16 drafts and PEFT adapters are on the private HF Hub repo `<user>/atml-pa4-ckpts` (`task3/task3/{merged,adapters}/<run>`).
They are not committed; `adapter.pt` re-merges deterministically.

**Settings** (`configs/task3/task3.yaml`): target `Qwen/Qwen2.5-1.5B-Instruct` and draft `Qwen/Qwen2.5-0.5B-Instruct`
at the locked revisions, FP16, SDPA, frozen; Qwen chat template with the default system prompt; T = 1, top-p 1, no
top-k, no repetition penalty (own sampler, never `model.generate`). Distillation: 40,000 teacher-scored tokens
(30,000 math + 10,000 short), caps 192 / 32, one AdamW update (LR 3e-4, wd 0.01) per 256 scored tokens, FP16 autocast +
dynamic GradScaler, clip 1.0, LoRA r 8 / α 16 / dropout 0 on q/k/v/o, forward KL over the full vocabulary, seeds 6304 /
6305. Evaluation: 120 held-out prompts, γ ∈ {2, 4}, two paired repetitions, 64-token EOS-aware cap, 24-prompt fixed-64
diagnostic, standalone caps 512 / 32; 10,000 paired bootstrap resamples over prompts.

**Choices the manual leaves open** (details in `docs/task3_notes.md` §2):
- Prefix banks are generated with our own sampler instead of the supplied script. The script crashes in transformers
  4.57.1 (`generate(generator=...)` raises a ValueError), and it would keep the models' repetition penalty of 1.1. Our
  banks use the same prompts, seeds, position rule, 192-token cap and chat template, with repetition penalty 1.0.
  Bank (iii) uses our exact speculative sampler (γ = 4) with the teacher bank's seeds.
- Prompt schedule: a seeded permutation per category, traversed cyclically. The next prompt comes from the category
  with the smaller fraction of its quota used. Off- and on-policy runs share the same per-category sequences at a seed.
- Every update has exactly 256 scored tokens: a response that crosses a boundary is split, and its remainder is
  re-forwarded with the updated student. The EOS position counts as a scored token. LR is constant.
- Off-policy pool: one T = 1 teacher response per training prompt for each seed (800). A re-presented prompt reuses its
  pool response.
- Sampler: proposal length min(γ, remaining − 1). The verification pass covers γ + 1 tokens, and v_γ is defined on that
  pass. α = accepted / examined. Uniforms come from a host-side generator and draws use the inverse CDF.
- Benchmark: repetition r runs on GPU r. Each condition gets an adjacent target-only run with the same seed. Condition
  order rotates by prompt, and the spec / target-only order alternates.
- Consistency check between banks (i) and (iii): randomised PIT under the teacher, plus paired bootstrap tests.
- Standalone scorer (fixed before any run): math = last `\boxed{}` / last number; short form = exact match after light
  normalisation; format compliance and contains-answer are reported separately. Sampling at T = 1, 2 repetitions.
- Amortisation uses a length-normalised per-request saving.

**Known gaps / caveats:** see `docs/task3_notes.md` §5. The main ones:
- The prefix banks were regenerated (deviation from "use the supplied banks").
- No measured speedup on this setup: HF eager decoding on the T4 is launch-bound, c ≈ 0.83 and v_γ ≈ 0.98.
- Merged FP16 rounding of the adapters.
- Short-form exact match is low because answers add words.

## Attribution of reused external code and methods
| What | Source | Used in |
|---|---|---|
| HellaSwag preprocessing, prompt format, `_encode_pair` tokenisation and acc_norm convention (re-implemented) | EleutherAI lm-evaluation-harness (MIT), `lm_eval/tasks/hellaswag`, `lm_eval/models/huggingface.py` | `pa4/task1/data.py`, `pa4/task1/evaluate.py` |
| Wanda score and sequential layer-wise calibration loop (re-implemented) | Sun et al. 2024, github.com/locuslab/wanda (MIT) | `pa4/task1/prune.py` |
| OWL outlier ratio and layerwise sparsity formula (re-implemented) | Yin et al. 2024, github.com/luuyin/OWL (MIT) | `pa4/task1/prune.py`, `pa4/task1/alloc.py` |
| AWQ scale rule, α grid and scale-group structure (re-implemented, simplified) | Lin et al. 2024, github.com/mit-han-lab/llm-awq (MIT) | `pa4/task1/quant.py` |
| Fisher-trace mixed-precision sensitivity (idea) | Dong et al. 2020 (HAWQ-V2) | `pa4/task1/fisher.py`, `pa4/task1/alloc.py` |
| Online-softmax tiled attention and its recompute backward (algorithm, re-implemented in PyTorch) | Dao et al. 2022 (FlashAttention) | `pa4/task2/attention.py` |
| Causal linear attention with ELU+1 features (re-implemented) | Katharopoulos et al. 2020 | `pa4/task2/mqar_ops.py` |
| Delta-rule state update (idea; parallel form via a triangular solve, re-implemented) | Schlag et al. 2021; Yang et al. 2024 (DeltaNet) | `pa4/task2/mqar_ops.py` |
| MQAR task definition | Arora et al. 2024 (Zoology); supplied generator run unmodified | `pa4/task2/mqar.py` |
| Question-aware KV selection (simplified, SnapKV-inspired) and channel-K / token-V grouping (KIVI-style) | Li et al. 2024 (SnapKV); Liu et al. 2024 (KIVI) | `pa4/task2/part_c.py`, `pa4/task2/kvcache.py` |
| Exact speculative sampling: stochastic acceptance, positive residual, bonus token (algorithm, re-implemented) | Leviathan et al. 2023 | `pa4/task3/specdec.py` |
| On-policy / off-policy forward-KL distillation setup (idea) | Agarwal et al. 2024 (GKD); Zhou et al. 2024 (DistillSpec) | `pa4/task3/distill.py` |
| LoRA adapters (PEFT library; merge re-implemented) | Hu et al. 2022; Hugging Face peft 0.17.1 | `pa4/task3/models.py`, `pa4/task3/distill.py` |
| Prefix-bank position rule and seed formula (re-implemented from the supplied script) | course data repository `atml-pa4-datasets`, `scripts/setup_data.py --prefix-banks` | `pa4/task3/data.py`, `pa4/task3/banks.py` |
| Data selection scripts and MQAR generator / validator (run unmodified) | course data repository `atml-pa4-datasets` | `scripts/fetch_data.py`, `pa4/task2/part_b.py` |
| Libraries | PyTorch, Hugging Face transformers / datasets / huggingface_hub / peft, NumPy, pandas, SciPy, matplotlib | throughout |
