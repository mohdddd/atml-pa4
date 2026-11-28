# Task 1 — design choices, settings, evidence map and caveats

Reference notes for Task 1 (model compression of Qwen/Qwen2.5-1.5B). Every number below is copied from a file
under `results/task1/` (regenerate the tables with `python -m pa4.task1.pipeline aggregate`); the full tables
are in `results/task1/summary/summary.md` and `results/task1/summary/*.csv`.

## 1. Setup actually used

| Item | Value | Where recorded |
|---|---|---|
| Model | `Qwen/Qwen2.5-1.5B` (base), revision `8faed761d45a263340a0528343f099c05c9a4323`, tokenizer from the same revision | `results/task1/*/config_resolved.yaml`, `run_info_*.json` |
| Precision / backend | FP16 weights, FP32 log-softmax, PyTorch SDPA (`attn_implementation=sdpa`) | `config_resolved.yaml`, `resources.json → latency` |
| Hardware / software | Kaggle 2× Tesla T4 (sm_75, 14.56 GB), Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0, transformers 4.57.1, huggingface_hub 0.36.2, datasets 4.8.5 | `results/env/kaggle_t4_env.json`, `kaggle_t4_pip_freeze.txt` |
| Data | course data repo `AbDu11aHHH/atml-pa4-datasets` @ `6a0a9ec9…`, `setup_data.py --public`; HF dataset revisions locked | `splits/common/` (`data_manifest.json`, `local_source_revisions.json`, `public_locked/`) |
| Calibration | 128 × 512 C4-train sequences (supplied manifest, seed 6304) — Wanda, AWQ, all probes, Fisher | `splits/common/public_locked/c4_calibration_locked.jsonl.gz`; source rows in `run_info_*.json` |
| Development | 32 × 512 C4-train sequences, disjoint from calibration — only for P3/Q3 selection | `c4_development_locked.jsonl.gz` |
| Perplexity | WikiText-2 test: 437 windows, N = 50,000 scored tokens; C4 validation: 177 windows, N = 50,000. Each window independent, ≤512 tokens, first token never scored | `metrics.json`, `ppl_*.jsonl.gz` (per-window NLL sums) |
| HellaSwag | 2,000 supplied validation IDs; full set for FP16, P1/P2/P3 at 50%, Q1/Q2/Q3 at INT4 and INT3; first 512 IDs for every other condition | `hellaswag.jsonl.gz` (4 log-likelihoods, char lengths, predictions, gold per example) |
| Seed | 6304 everywhere (latency token ids, bootstrap) | `configs/task1/task1.yaml` |
| Run | one unattended Kaggle session, prune queue on GPU 0 (60 min), quantization queue on GPU 1 (113 min) | `results/task1/_status/*.done` |

HellaSwag formatting (lm-evaluation-harness `hellaswag`, version 1.0, re-implemented in `pa4/task1/data.py`):
context = `preprocess(activity_label + ": " + ctx_a + " " + ctx_b.capitalize())`, continuation = `" " + preprocess(ending)`;
`preprocess` strips, replaces `" [title]"` by `". "`, removes `[...]`, collapses double spaces. Tokenisation follows
lm-eval `_encode_pair` (no special tokens; continuation tokens = joint tokens after the context tokens).
acc = argmax of summed log-likelihood; acc_norm = argmax of log-likelihood / number of characters of the ending.
Example context: "Clean and jerk: A lady walks to a barbell. She bends down and grabs the pole. The lady".

Checks (`results/task1/fp16/checks.json`): 196 eligible matrices (28 blocks × 7), tied embedding/LM head counted once
(1,543,714,304 unique parameters = 1,310,195,712 eligible + 233,518,592 FP16 uncompressed: embedding 233,373,696,
biases 57,344, norms 87,552); our window NLL equals the Hugging Face loss on window 0 (7.0601006 vs 7.0601006).

## 2. Design choices (where the manual leaves a choice open)

**Shared**
- Every condition starts by copying the saved unchanged FP16 state dict back onto the GPU and checking a weight
  fingerprint (`modeling.restore/fingerprint`).
- Calibration-error diagnostics (`pa4/task1/diagnostics.py`), identical for all conditions:
  per projection, relative output error ‖(W_eff − W)X‖²/‖WX‖² on the unchanged model's calibration inputs
  (via the Gram matrix XXᵀ, so exact); per block, relative block-output error of the compressed model's own path
  against the FP16 path (includes interactions between blocks); calibration NLL (128 seqs) and development NLL (32 seqs).
- Everything is executed densely in FP16: pruned weights are zeros, quantized weights are dequantized FP16
  ("fake-quant"). Storage is calculated from the specified formats (below) and, for quantization, verified by actually
  bit-packing every matrix (`quant.pack_bits`, round trip checked).

**Pruning (P1, P2, 2:4, P3)**
- Per output row, prune exactly k = round(s·d_in) weights (exact at 25/50/75% for d_in ∈ {1536, 8960}).
  Ties: stable sort, the lower input-column index is pruned first.
- Wanda statistics ‖X_j‖₂ are collected **sequentially**: block l is scored with the calibration inputs that reach it
  through the already-pruned blocks < l (as in the Wanda reference implementation).
- 2:4: in each group of 4 contiguous input columns keep the 2 highest Wanda scores (ties: lower column kept);
  same sequential statistics; exactly 50%.
- Sparse storage format: 1 mask bit per eligible weight (bytes rounded up per matrix) + 2 bytes per nonzero.
- **P3 allocation unit = Transformer block** (all 7 projections of a block share s_l).
- **P3 sensitivity candidates** (all computed on the calibration set, unchanged-model inputs, saved in the P2 runs):
  (a) OWL layerwise outlier ratio (Yin et al. 2024): share of a block's Wanda scores > M × the block mean,
  M ∈ {3, 5, 7, 10}; (b) isolated block probe: log relative block-output error when only that block is Wanda-pruned
  at the target sparsity (ShortGPT-style block influence, but measured under the actual pruning operation).
- **P3 allocation rule** (OWL): density_l = (1 − S) + 2λ·(minmax(score)_l − mean); s_l = 1 − density_l; then a common shift
  (bisection) projects onto {0.10 ≤ s_l ≤ 0.85, Σ n_l s_l = S Σ n_l}; integer per-row counts by largest-remainder
  rounding over matrices and then rows, so the total zeroed eligible weights equal P1/P2 exactly.
  λ ∈ {0.04, 0.08, 0.12}. Higher sensitivity → lower sparsity.
- **P3 selection**: minimum development-set NLL over all 15 candidates per target (5 sensitivity variants × 3 λ);
  frozen to `results/task1/p3_dev/selection.json` before the P3 models were built and evaluated on test data.
  Selected: 50% → OWL M = 7, λ = 0.08 (dev NLL 2.8149 vs P2 2.8387); 75% → isolated-block probe, λ = 0.12
  (dev NLL 5.1335 vs P2 7.1159). All 30 candidates (including the unsuccessful ones) are in `summary/p3_candidates.csv`.

**Quantization (Q1, Q2, Q3)** — one quantizer for all three:
- Asymmetric, group size 128 along input columns, per output row. s = max((w_max − w_min)/(2^b − 1), 1e-5) stored as
  FP16 (quantization uses the FP16 value); z = clamp(round(−w_min/s), 0, 2^b − 1); q = clamp(round(w/s) + z, 0, 2^b − 1);
  ŵ = s(q − z). Rounding = round-half-to-even. No clipping search. Short last group allowed (not needed here).
- Packing: codes of a matrix row-major as one little-endian bitstream, zero-padded to a byte at the end of the matrix;
  zero-points packed at b bits; scales FP16. Bytes per matrix = ⌈n·b/8⌉ + 2G + ⌈G·b/8⌉, G = d_out·⌈d_in/128⌉.
- **Q2 (AWQ-style)**, `quant.awq_scale`: per block, on the unquantized model's calibration activations (as llm-awq):
  s = mean|x|^α normalised by √(max s · min s); α grid {0, 0.05, …, 0.95} (20 values; α = 0 is plain RTN), chosen by
  minimum MSE of the inspected module output with the linears fake-quantized as Q(W·s)/s.
  Groups and folds (all algebraically exact, so no extra FP16 scale tensors are stored and Q2 bytes = Q1 bytes):
  q/k/v → `input_layernorm` (inspect: attention output); o_proj → `v_proj` rows and bias with one scale per KV channel
  (GQA: 12 query heads share 2 KV heads, so the scale is averaged over the 6 heads of a group; llm-awq skips this
  group when shapes differ); gate/up → `post_attention_layernorm` (inspect: MLP output); down → `up_proj` rows.
  Mean selected α ≈ 0.33–0.39 for every group and bit width (`q2_b*/extra.json`).
  FP check before rounding (`extra.json → fp_rescale_check`): block-output relative error ≤ 9.4e-7 for every block;
  last hidden state relative error ≈ 1.8e-6; NLL on 2 calibration sequences 2.09239 → 2.09244–2.09267 (FP16 rounding of
  the folded weights).
  Reproduced from published AWQ: activation-magnitude scale search per group, grid over α, scale normalisation,
  folding into preceding ops, group-wise asymmetric INT-b weights. **Not reproduced**: AWQ's weight-clipping search
  (left out so the quantizer stays identical to Q1), real INT4/INT3 GEMM kernels / TinyChat inference engine, and the
  packed weight layout of the AWQ kernels. This is a simplified scale search, not the optimised AWQ engine.
- **Q3 allocation unit = projection** (196 units); allowed bits {2, 3, 4, 8}; same AWQ-style quantizer (scales are
  searched again with each linear quantized at its assigned width).
- **Q3 sensitivity candidates** (calibration set): (a) HAWQ-V2-style Ω_p(b) = mean empirical-Fisher diagonal of p ×
  ‖W_eff,b − W‖²_F, Fisher from per-sequence gradients of the 128 calibration sequences (FP16, static loss scale 4096,
  0 overflow retries, 70 s) and ΔW from uniform-b Q2 runs (b = 2 run only as a probe, `q2_b2`); (b) relative calibration
  output error of p at width b.
- **Q3 allocation rule**: greedy knapsack — start at 2 bits everywhere, repeatedly take the upgrade with the largest
  sensitivity reduction per extra packed byte that keeps the total within the budget (budget = Q2 uniform INT4 / INT3
  eligible packed bytes incl. metadata; FP16 parameters are identical so totals are also within budget).
- **Q3 selection**: minimum development-set NLL between the 2 measures per budget, frozen to `q3_dev/selection.json`.
  Fisher-trace was selected for both budgets (dev NLL 2.5819 / 2.8840 vs output-error 2.7000 / 3.0763; Q2 uniform 2.5742 / 2.8327).
  Uniform allocation was not a Q3 candidate (Q3 must assign different precisions).

## 3. Headline numbers (from `summary/summary.md`)

| condition | WT2 PPL | C4 PPL | HellaSwag acc / acc_norm | n | storage (MB) |
|---|---|---|---|---|---|
| FP16 | 16.107 | 14.962 | 0.5045 / 0.6940 | 2000 | 3087.4 dense |
| P1 magnitude 25 / 50 / 75% | 21.33 / 127.80 / 1.58e6 | 17.99 / 102.45 / 1.22e6 | 50%: 0.3240 / 0.4005 | 2000 | 2596.1 / 1941.0 / 1285.9 (bitmap) |
| P2 Wanda 25 / 50 / 75% | 16.54 / 25.42 / 2954.4 | 15.39 / 21.12 / 1441.1 | 50%: 0.4240 / 0.5790 | 2000 | same as P1 |
| P3 nonuniform 50 / 75% | 24.32 / 263.56 | 20.51 / 186.30 | 50%: 0.4190 / 0.5780 | 2000 | same as P1 |
| Wanda 2:4 (50%) | 67.18 | 51.34 | 512: 0.3457 / 0.4297 | 512 | 1941.0 |
| Q1 RTN INT8 / 4 / 3 | 16.08 / 18.90 / 40.54 | 14.97 / 16.73 / 30.57 | INT4 0.4890 / 0.6700, INT3 0.4075 / 0.5610 | 2000 | 1807.9 / 1147.7 / 982.7 (packed) |
| Q2 AWQ INT8 / 4 / 3 | 16.12 / 17.61 / 25.70 | 14.97 / 15.95 / 21.30 | INT4 0.4930 / 0.6810, INT3 0.4440 / 0.6195 | 2000 | same as Q1 |
| Q3 ≤INT4 / ≤INT3 budget | 17.53 / 27.28 | 16.01 / 22.57 | 0.4865 / 0.6650, 0.4245 / 0.5880 | 2000 | 1147.6 / 982.5 |

Paired 95% bootstrap (10,000 resamples; windows resampled whole and pooled NLL recomputed; HellaSwag examples):

| comparison | ΔWT2 PPL | ΔC4 PPL | Δacc (pp) | Δacc_norm (pp) |
|---|---|---|---|---|
| P3−P2 50% | −1.10 [−1.26, −0.96] | −0.61 [−0.76, −0.49] | −0.50 [−1.20, +0.20] | −0.10 [−0.90, +0.65] (n = 2000) |
| P3−P2 75% | −2690.8 [−2914.9, −2489.0] | −1254.8 [−1426.7, −1094.0] | +2.73 [+0.59, +5.08] | +5.86 [+1.95, +9.77] (n = 512) |
| Q3−Q2 INT4 | −0.08 [−0.19, +0.02] | +0.06 [−0.02, +0.15] | −0.65 [−1.40, +0.10] | −1.60 [−2.60, −0.60] (n = 2000) |
| Q3−Q2 INT3 | +1.58 [+1.23, +1.96] | +1.27 [+1.03, +1.54] | −1.95 [−3.10, −0.80] | −3.15 [−4.60, −1.70] (n = 2000) |

Development criterion vs held-out (`summary.md`, adaptive − uniform): Δ dev NLL P3 50% −0.024, 75% −1.982;
Q3 INT4 +0.008, INT3 +0.051 — the sign of the dev change matches the held-out NLL change in every case except
Q3 INT4 on WikiText-2 (−0.005).

Resources: compression time — magnitude 1.1 s, Wanda ≈ 30 s (≈ 65 s for the P2 runs that also compute the P3
probes), 2:4 37 s, RTN 2–5 s, AWQ search + quantize 423–437 s; selection effort P3 30 candidates = 16.7 GPU-min,
Q3 4 candidates = 29.2 GPU-min, Fisher 1.2 min. Peak allocated memory 3.47 GB at prefill 2048 for every condition
(dense FP16); compression peak 2.9–6.8 GB. Prefill 512: 96–113 ms, prefill 2048: 421–491 ms, 64-token decode:
2.26–2.56 s (5 reps after 2 warm-ups, batch 1, CUDA-synchronised).

## 4. Required evidence → files

| Manual item | File(s) |
|---|---|
| Quality: two PPL suites (N, mean NLL, PPL) + HellaSwag acc/acc_norm for all conditions, paired changes vs FP16 | `summary/summary.md` (Quality table), `summary/conditions.csv` |
| Per-example candidate scores | `results/task1/<cond>/hellaswag.jsonl.gz`, `ppl_*.jsonl.gz` |
| Sensitivity visualisation per adaptive method | `figures/task1/p3_sensitivity_and_allocation.png`, `figures/task1/q3_sensitivity_and_bits.png` |
| Final sparsity / bit maps | same figures; `p3_dev/selection.json`, `q3_dev/selection.json`, `q3_int*/extra.json → bits` |
| Matched-budget checks | `summary.md → Matched-budget checks` (zero counts equal; Q3 bytes ≤ Q2) |
| Calibration error vs held-out quality | `figures/task1/calibration_vs_heldout.png`, `summary.md → Development-set criterion vs held-out`, `summary/per_projection_errors.csv`, `summary/block_errors.csv`, `figures/task1/per_projection_errors.png`, `figures/task1/block_error_depth.png` |
| Paired 95% bootstrap P3−P2, Q3−Q2 | `summary/bootstrap.csv` |
| Resource accounting (sparsity, packed bytes + metadata, FP16/sparse representation, compression time, peak memory, prefill/decode latency, theoretical vs measured) | `summary.md → Resources`, `Theoretical vs measured savings`, `Theoretical reductions…`; `<cond>/resources.json` |
| Quality vs sparsity / packed bytes plots (pruning separate from quantization) | `figures/task1/pruning_quality_vs_sparsity.png`, `figures/task1/quant_quality_vs_bytes.png` |
| Magnitude vs activation (RQ1) | `figures/task1/mask_overlap.png` (83–94% of Wanda-pruned weights are also magnitude-pruned, by projection type and sparsity), `figures/task1/per_projection_errors.png`, `p2_s*/extra.json → dense_path` (score / |W| / activation-norm quantiles per projection) |
| Unsuccessful designs retained | `summary/p3_candidates.csv`, `summary/q3_candidates.csv` |
| Qualitative cases | `summary/qualitative.json` (rule: first 6 of the first 512 IDs where FP16 is right and ≥1 of {p1_s50, p2_s50, p3_s50, p2_24, q1_b3, q2_b3, q3_int3} is wrong, plus first 2 where FP16 is wrong and ≥1 is right; same input, all 4 candidate log-likelihoods per configuration) |
| Reproducibility | `configs/task1/task1.yaml`, `<cond>/config_resolved.yaml`, `kaggle/11_task1_full.ipynb`, `python -m pa4.task1.pipeline run` |

## 5. Caveats and deviations to state

1. **No sparse or low-bit kernels.** All models run as dense FP16. Measured prefill/decode time and peak memory are the
   same for every condition within noise (time ratios 0.91–1.08, memory ratio 1.00); storage reductions are format
   calculations, not measured GPU memory. The 2:4 mask is a representation study (no T4 sparse tensor cores).
2. **Latency noise.** Both queues ran concurrently on the two GPUs of one machine, so timings of identical dense models
   differ by up to ~±8% between conditions; these differences are not method effects.
3. **AWQ is simplified** (see §2): no clipping search, fake-quant execution, GQA-tied o_proj scales.
4. **Wanda vs AWQ calibration paths differ by design**: Wanda uses inputs through the already-pruned blocks, AWQ uses
   unquantized-model inputs (each follows its reference implementation).
5. **Sensitivity probes are isolated**: the block probe prunes one block at a time; Q3's Fisher/ΔW estimates assume
   additivity across projections and use ΔW from uniform-width AWQ scales. Interactions after many blocks are compressed
   are not captured (the manual's "What to Watch For").
6. **Q3 is worse than uniform Q2** at both budgets on HellaSwag and at the INT3 budget on perplexity; the development set
   predicted this (dev NLL above Q2 for both selected allocations). A uniform allocation was not a Q3 candidate.
7. **P3 at 50%** improves perplexity (significant) but not HellaSwag (CI includes 0); at 75% it improves both.
   P3−P2 at 75% uses the 512-ID HellaSwag subset (P2/P3 at 75% are not in the manual's full-HellaSwag list).
8. **HellaSwag** uses the 2,000 supplied validation IDs (not all 10,042), so numbers are not directly comparable to
   published full-validation scores. **WikiText-2** windows follow the supplied manifest (each dataset row is a separate
   document, so contexts are short and perplexity is higher than for concatenated-text evaluations).
9. Quantization creates exactly-zero dequantized weights; this is not sparsity (`summary/conditions.csv →
   exact_zero_fraction`; reported sparsity for quantized rows is 0).
10. The dry-run outputs in `results/task1_dryrun/` (8 calibration sequences, tiny subsets) are pipeline tests only and are
    never reported.
