# Task 2 — design choices, settings, evidence map and caveats

Reference notes for Task 2 (attention operators, MQAR, KV-cache compression). Every number below is copied from a
file under `results/task2/` (regenerate the tables and figures with `python -m pa4.task2.aggregate a b c`; the full
tables are in `results/task2/summary/summary_ab.md`, `summary_c.md` and the CSVs next to them). The audit against the
manual (44 checks on the result files) is `results/task2/summary/audit.json` (`python scripts/task2_audit.py`).

## 1. Setup actually used

| Item | Value | Where recorded |
|---|---|---|
| Hardware / software | Kaggle 2× Tesla T4 (sm_75, 14.56 GB), torch 2.11.0+cu130, CUDA 13.0, transformers 4.57.1, huggingface_hub 0.36.2 | `results/task2/run_info_*.json`, `a/resources.json`, `results/env/` |
| Part A | B=2, H=4, d=64, L ∈ {256, 512, 1024, 2048, 4096, 8192}, FP16 + FP32, Q/K/V/dO ~ N(0,1) (seed 6304 + L); 3 warm-ups + 10 CUDA-synchronised timed reps; tiled benchmark tile 128×128 | `configs/task2/task2.yaml → part_a`, `a/config_resolved.yaml` |
| Part B model | 2 pre-LN blocks, d=128, 4 heads × 32, MLP 512 (GELU), LayerNorm, biases, learned embeddings × √128 + sinusoidal positions, vocab 256, 64-way value head; 437,824 parameters (delta rule 438,856) | `part_b.model`, `b/*/seed*/resources.json` |
| Part B training | AdamW 8e-4, wd 0.01 (all parameters), betas (0.9, 0.999), batch 32, 4,500 updates, 200 linear warm-up then linear to 15 % of peak, clip 1.0, FP32; seeds 6304/6305/6306 | `part_b.train` |
| Part B data | supplied generator (`generate_mqar.py --split train`, run unmodified as an isolated process) at T=256; stream for (K, regime, seed) = indices [(seed−6304)·144,000, +144,000); frozen dev (256 per cell) and test (1,024 per cell) files; every model evaluated on all 9 (K, regime) test cells | `b/data_check.json`, `resources.json → stream_ids` |
| Part C model | `Qwen/Qwen2.5-1.5B-Instruct` revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, FP16, SDPA; 28 layers, 12 query / 2 KV heads, head_dim 128 | `run_info_c_worker*.json` |
| Part C prompts | the 180 supplied prompts (2 lengths × 3 positions × 3 distractor counts × 10), unmodified; Qwen chat template, default system prompt, `add_generation_prompt=True`; encoded context 2,605–5,243 tokens, question suffix 33–34, total 2,639–5,277 | `c/prompts_worker*.jsonl`, `summary/c_per_prompt.csv` |
| Part C decoding | greedy (argmax), ≤ 12 new tokens, stop at `<|im_end|>` / `<|endoftext|>`; the model's generation_config defaults (sampling, repetition_penalty 1.1) are not used; answer = first standalone 5-digit run (`(?<![0-9])[0-9]{5}(?![0-9])`) | `part_c` |
| Runs | A+B: one session (Part A + sweep + runtime alone on GPU 0, then 42 MQAR runs over both GPUs, ≈74 min). C: one session (C1 + odd prompts + 3 B3 curriculum runs on GPU 1; C5 benchmark then even prompts on GPU 0, ≈30 min) | `_status/*.done` |

## 2. Design choices (where the manual leaves a choice open)

**Part A**
- Dense: explicit S = QKᵀ/√d (matmul in the input dtype), causal mask, softmax in FP32 with max subtraction, P cast
  back to the input dtype, PV. FP32 inputs = the numerical reference. Rows with no visible key (only possible with an
  extra key-padding mask) are defined to output 0 with finite gradients.
- Tiled: exact online-softmax forward over (block_q × block_k) tiles, FP32 running max / normaliser / accumulator,
  tiles above the diagonal skipped. Largest intermediate = one score tile per (batch, head). Two backward variants:
  `tiled_autograd` (PyTorch autograd through the Python loop; stores every tile's intermediates) and `tiled_recompute`
  (hand-written FlashAttention-style backward: saves O, row log-sum-exp and inputs, recomputes each probability tile).
  Both are Python loops of separate kernels, not a fused IO-aware FlashAttention kernel.
- Reference: dense FP32 on the dtype-rounded inputs (errors measure computation, not input rounding). The full
  FP32 forward+backward reference is used when its estimated memory < 80 % of free GPU memory (L ≤ 4096); at L = 8192
  only outputs are compared (forward-only reference).
- SDPA backend: the dispatched op is read from the profiler (`aten::_scaled_dot_product_*`); flash, efficient, math
  and cuDNN are also forced. Dense / math attempts at a length whose estimated forward memory exceeds 90 % of free
  memory are logged as `skipped_infeasible`; real OOMs are caught and logged as `oom`.
- Edge cases: key-padding mask hiding keys 0–15 (all-masked rows 0–15); Q and K scaled ×30 and ×300 (FP64 CPU
  reference); causality: keys/values at positions > t replaced by 10·N(0,1), rows ≤ t compared.

**Part B**
- Output: linear head to the 64 value classes (label = value ID − 128) at the K marked query positions; cross-entropy
  averaged over supervised queries; no loss anywhere else. Chance 1/64; 1/K baseline reported.
- Initialisation N(0, 0.02) for linear and embedding weights, zero biases. Token embeddings are multiplied by √d_model
  before adding the sinusoids (Vaswani et al.). This was chosen before the full run from **training loss only**
  (600-update CPU pilot, dense K=4 mixed, seed-6304 training stream: loss 1.82 with vs 3.73 without at update 600);
  no development or test data were used.
- Window W = 64: query i sees j ∈ [i−63, i]. Dilated heads: j = i − o, o ∈ {0, 4, …, 252}, j ≥ 0. Local/dilated model:
  heads 0–1 local, heads 2–3 dilated, in both blocks. Training uses explicit dense boolean masks passed to SDPA
  (correctness implementation); exact structured versions (blocked window, gathered dilated keys) are verified equal
  in the unit tests and timed in the sweep.
- Linear attention: ELU+1 features, exact chunked causal form (chunk 64), ε = 1e-6; verified equal to the token
  recurrence and the prefix-tensor form.
- Test-time controls on every dense model: the W=64 window mask, and a content-selected top-64 (all causal scores,
  keep the 64 largest per query, ties by position, renormalise) — the top-64 one is an extra diagnostic, not a required
  condition.
- Learning curves: training loss / accuracy every 10 updates; development accuracy and loss on all 9 cells at updates
  500, 1,000, 1,500, 2,000, 3,000, 4,500. Test sets are evaluated once, at update 4,500 (the reported checkpoint for
  every model); nothing is selected on them.
- Distance bins pool the near, far and mixed test sets of each K (known source positions, not inferred).
- Forward sweep: B=4, H=4, d=32, FP32, fixed random Q/K/V, 3 warm-ups + 10 reps (recurrent forms: 2 reps above T=1024).
  Runtime table: one training step (fwd + bwd + AdamW) and one inference forward per mechanism at B=32, T=256 on GPU 0
  alone.

**B3 intervention**
- First design (run in the A+B session, retained): delta-rule selective updates of the linear-attention state at K=16
  mixed vs ELU+1 linear attention, state elements matched exactly (4 heads × 33 × 32 = 4,224, a constant-1 key
  feature replacing the 32-element normaliser), +0.24 % parameters. Prediction (recorded before it ran): higher mixed
  accuracy than ELU+1. Outcome: both at chance — not confirmed and not interpretable, because dense attention also
  stayed at the 1/K plateau at K=16 mixed.
- Reported intervention (chosen after the A+B results, from the training and dev curves, as the manual asks;
  prediction fixed in `configs/task2/task2.yaml` before it ran): a near→mixed curriculum for dense attention at K=16.
  Batch u holds round(32·f(u)) examples from the supplied near training stream and the rest from the mixed stream,
  f = 1 for u ≤ 2,000, linear to 0 at u = 3,500, 0 afterwards (last 1,000 updates pure mixed). Same model (0 extra
  parameters, no extra persistent state), 4,500 updates, 3 seeds, unchanged test sets; single pre-specified schedule
  (no development selection). Ran in the Part C session on GPU 1 (same code path).

**Part C**
- Split: context = chat-templated tokens before the token that starts `QUESTION_BEGIN` (asserted to be a token
  boundary; one tokenisation for the whole prompt); question suffix = `QUESTION_BEGIN …` + assistant header.
- Order per prompt (identical for every policy): FP16 context prefill (compression point) → reference suffix pass on
  the full cache, whose rotary-embedded queries are captured with forward pre-hooks (q_proj + the model's
  `apply_rotary_pos_emb`) → masked FP32 attention against the cached rotary keys gives the importance → each policy
  compresses a copy of the context cache → suffix pass and greedy decoding on the compressed cache. New tokens use the
  original (logical) rotary positions and the physical cache length as cache position.
- Importance: softmax over context keys + causal suffix keys in FP32, attention mass on each context key summed over
  the suffix queries and over the 6 query heads of each KV group; no pooling / observation-window clustering. This is a
  simplified SnapKV-inspired fixed policy, not the published SnapKV algorithm. Gold code and evidence offsets are never
  given to any policy (evidence offsets are used only to score retention).
- Retention is selected independently per (layer, KV head) with the same count everywhere; stored elements and uint16
  indices are counted per (layer, KV head). Sink+recent keeps the same contiguous positions everywhere (no indices).
  Ties: lower position first.
- Quantizer (all layouts): group 64, asymmetric min/max, scale = (max − min)/(2^b − 1) stored FP16 (0 → 1.0),
  offset = min stored FP16 (the zero point is this FP16 offset), round-half-to-even, clamp; codes bit-packed
  little-endian (INT4 2/byte, INT2 4/byte). Bytes are the actual `nbytes` of the stored tensors.
- Budget: per prompt, the serialized bytes of uniform INT4 channel-K/token-V of the pre-question context cache
  (= the manual's formula, asserted equal for all 180 prompts). Eviction: largest N with N·28,672 (+ 112 index bytes
  per position for question-aware) ≤ budget. Hybrid: largest number of FP16 positions (≥ 72) whose FP16 payload +
  uint16 indices + INT2 complete 64-token groups (channel K / token V) + FP16 remainder fit the budget.
- Trailing rule (both INT4 layouts): last L mod 64 tokens FP16 for K and V; new tokens (suffix, generated) appended in
  FP16 and every complete 64-token FP16 block is quantized before the next step. Hybrid and eviction keep new tokens FP16.
- Packed caches are dequantized one layer at a time inside the cache `update()` and then attended with ordinary SDPA.
- Teacher forcing: KL(P_FP16 ‖ P_policy) over the full vocabulary at the post-prefill position and averaged over
  the 5 gold-code positions; "reference-answer NLL" = NLL of the gold code (the NLL of the FP16 model's own answer is
  saved too; FP16 is correct on all 180, so they coincide).
- Policy order rotated by prompt index (counterbalancing). No development prompts: the manual fixes all retention
  parameters (8 sink, 64 recent, fill rules).
- Qualitative rule: case index 00 of every (length, position) cell with 2 distractors (6 prompts).

## 3. Headline numbers

**Part A** (`summary_ab.md`, `a_bench.csv`, `a_correctness.csv`)

| | FP16 | FP32 |
|---|---|---|
| max abs output / gradient error vs dense FP32, L ≤ 4096 (dense, tiled, SDPA) | ≤ 1.9e-3 / ≤ 3.8e-3 | ≤ 1.0e-6 / ≤ 1.3e-5 |
| L = 8192 output error (forward-only reference) | ≤ 1.5e-3 | ≤ 9.5e-7 |
| causality: max change of rows ≤ t | 0 | 0 |

| L = 8192, FP16 | forward ms | fwd+bwd ms | peak alloc fwd / fwd+bwd GB |
|---|---|---|---|
| dense (explicit) | 202.7 | OOM | 10.13 / – |
| tiled, autograd backward | 1,857.8 | 3,793.4 | 0.087 / 3.197 |
| tiled, recompute backward | 1,138.7 | 2,512.1 | 0.081 / 0.172 |
| SDPA default (= efficient) | 7.7 | 25.0 | 0.078 / 0.126 |
| SDPA math (forced) | 135.8 | 270.9 | 4.88 / 8.13 |

SDPA dispatches the memory-efficient kernel for every FP16/FP32 condition; forced flash and cuDNN: "No available
kernel" on sm_75. All-masked rows: 0 output for dense/tiled (by definition) and for SDPA (no NaN) in torch 2.11.
Extreme scores ×300 in FP16: dense and tiled overflow in the FP16 QKᵀ matmul (99.9 % NaN outputs); SDPA stays finite
(max error 4.27); FP32 stays accurate (≤ 1.4e-4).

**Part B** (test accuracy at the training K, mean ± sd over 3 seeds; `b_summary.csv`)

| run | near | far | mixed |
|---|---|---|---|
| dense K=4 / K=8 mixed | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| dense K=16 mixed | 0.062 ± 0.001 | 0.063 ± 0.001 | 0.063 ± 0.002 |
| dense K=16 near (control) | 1.000 | 0.502 ± 0.128 | 0.692 ± 0.077 |
| window W=64, K=4 / 8 / 16 near | 1.000 / 1.000 / 1.000 | 0.015 / 0.015 / 0.016 | 0.262 / 0.244 / 0.224 |
| window W=64, K=16 mixed | 0.068 | 0.014 | 0.043 |
| ELU+1 linear K=4 / 8 / 16 mixed | 0.993 / 0.652 ± 0.211 / 0.063 | 0.994 / 0.650 / 0.062 | 0.994 / 0.656 / 0.061 |
| local/dilated K=4 / 16 mixed | 0.253 / 0.065 | 0.248 / 0.063 | 0.252 / 0.062 |
| B3 curriculum (dense K=16) | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| retained: delta rule K=16 mixed | 0.062 | 0.062 | 0.061 |

- Test-time W=64 mask on dense K=4 / K=8 mixed models: far 0.016 / 0.016 (vs 1.000 unmasked), near 1.000 — same as the
  separately trained window models (far 0.015). Test-time top-64: unchanged (K=4 mixed 1.000, K=8 far 0.999).
- B3 prediction (> 0.9 mixed in ≥ 2 of 3 seeds, far within a few points of near): confirmed in 3/3 seeds
  (mixed 1.000 vs 0.061–0.066 for dense_K16_mixed).
- Training plateaus at the 1/K level: dense K=16 mixed (loss 2.83 ≈ ln 16 for all 4,500 updates), linear K=16, delta
  K=16, local/dilated K=4 (1/K = 0.25) and K=16; linear K=8 still improving at 4,500 (seed spread 0.41–0.93).
- Cost at T=256 (`b_resources.csv`): attended pairs per head dense 32,896, window 14,368, local/dilated mean 11,344;
  persistent state per layer dense 65,536 elements (full KV cache), window 16,128, local/dilated 40,320, linear and
  delta 4,224. Measured training ms/update (2-GPU runs): dense 13.5, window 15.9, local/dilated 15.8, linear 23.7,
  delta 30.7 — the masked variants are slower than dense because training uses explicit dense masks.
- Forward sweep T=8192 (ms, `b_sweep.csv`): dense SDPA causal 36.4, window dense-mask 87.0 vs blocked 62.5,
  local/dilated dense-mask 295.4 vs structured 43.6, linear chunked 64.4 / prefix-tensor 15.1 / recurrent 1,942.7,
  top-64 and delta parallel OOM.

**Part C** (matched INT4 budget, 180 prompts; `c_main.csv`, `c_bootstrap.csv`)

| policy | accuracy | gold-code NLL (nats) | post-prefill KL | evidence retained | bytes / FP16 (mean, range) |
|---|---|---|---|---|---|
| FP16 reference | 1.000 | 0.005 | 0 | – | 1 |
| sink + recent FP16 eviction | 0.333 | 9.163 | 2.098 | 0.333 | 0.2869 (0.2812–0.2977) |
| question-aware FP16 eviction | 0.983 | 0.038 | 0.0006 | 0.936 | 0.2869 |
| INT4 token-wise K + V | 0.000 | 22.06 | 5.591 | – | 0.2869 |
| INT4 channel-K / token-V | 1.000 | 0.008 | 0.0024 | – | 0.2869 |
| hybrid FP16 + INT2 | 0.994 | 0.020 | 0.0040 | 0.880 | 0.2786 (0.2726–0.2871) |

Paired bootstrap (10,000 resamples over prompts, 95 % percentile CI, accuracy in pp): sink+recent − FP16 −66.7
[−73.3, −60.0]; question-aware − FP16 −1.7 [−3.9, 0.0]; INT4 token-wise − FP16 −100; INT4 channel-K − FP16 0.0 [0, 0];
hybrid − FP16 −0.6 [−1.7, 0.0]; question-aware − sink+recent +65.0 [+57.8, +71.7]; channel-K − token-wise INT4 +100;
hybrid − question-aware +1.1 [0.0, +2.8]; hybrid − INT4 channel-K −0.6 [−1.7, 0.0]. FP16 is correct on 180/180, so
accuracy given FP16 correct equals unconditional accuracy.

- Breakdowns (`c_breakdowns.csv`): sink+recent is correct only for evidence at the end (1.000 end, 0.000 start and
  middle); question-aware 0.950 at middle positions, 0.967 with 8 distractors; hybrid 0.983 at middle / 8 distractors.
- Reconstruction (relative Frobenius): K 0.148 token-wise vs 0.0068 channel-wise INT4; V 0.099 both; hybrid INT2 part
  K 0.034, V 0.495.
- Hybrid allocation: 365–763 FP16 positions (mean 562) incl. 8 sink + 64 recent; the rest INT2 in complete 64-token
  groups; question-aware eviction keeps 1,119 FP16 positions on average.
- Systems (means per prompt): shared context prefill 2.78 s (peak allocated 4.93 GB, unchanged by any policy);
  question-aware scoring 0.078 s; compression 0.002–0.040 s; decode 31.8 ms/token for eviction, 51–60 ms/token for
  packed caches, 38.3 ms/token FP16; serialized context cache 30.7 MB (FP16 107.3 MB) vs peak allocated 3.22–3.27 GB
  during a policy (model weights + kept FP16 context copy + one dequantized layer).
- C5 benchmark (median of 10 reps): decode step FP16 vs INT4 channel-K packed — 37.4 vs 52.9 ms (L=2048, B=1),
  43.7 vs 53.6 (4096, 1), 106.9 vs 148.8 (2048, 8), 219.2 vs 304.6 (4096, 8); pack 22–134 ms and unpack 11–85 ms for
  the whole 28-layer cache; serialized 15.75 / 31.5 MB (B=1) vs FP16 56 / 112 MB.

## 4. Required evidence → files

| Manual item | File(s) |
|---|---|
| Exact attention: output and gradient error by dtype / length | `summary_ab.md` (A1–A3 tables), `summary/a_correctness.csv`, `summary/a_tiles.csv`, `figures/task2/a_error_vs_length.png`; raw `a/correctness.jsonl`, `a/tiles.jsonl` |
| Latency vs length (forward-only and forward+backward separately), allocated-memory curves | `figures/task2/a_latency_vs_length.png`, `figures/task2/a_memory_vs_length.png`, `summary/a_bench.csv`, `a/bench.jsonl` |
| Backend / unsupported-operation table | `summary_ab.md → A3 SDPA backend table`, `a/backends.json`, status columns of `a_bench.csv` |
| Causality, edge cases, tiled limitations | `a/causality.json`, `a/edge_cases.json`, `summary_ab.md` |
| MQAR learning curves for every trained mechanism | `figures/task2/b_learning_curves.png`, `b/<run>/seed<s>/curve.jsonl` |
| Near / far / mixed accuracy by number of pairs | `summary/b_summary.csv`, `summary/b_accuracy_by_load.csv`, `figures/task2/b_accuracy_by_load.png` |
| Distance-by-load heatmap (training K marked) | `figures/task2/b_distance_load_heatmap.png`, `summary/b_distance_bins.csv`, per-query `b/<run>/seed<s>/test_per_query*.parquet` |
| Train-time vs test-time mask controls | `summary/b_mask_controls.csv`, `summary_ab.md`, `test_per_query_window64.parquet`, `test_per_query_topk64.parquet` |
| Theoretical vs measured resource costs | `summary/b_resources.csv`, `b/theory.json`, `b/runtime.jsonl`, `summary/b_sweep.csv`, `figures/task2/b_forward_sweep.png` |
| B3 intervention (prediction, state, attended positions, dev rule, parameters) | `summary/b3.csv`, `summary/b3_retained.csv`, `summary_ab.md`, `configs/task2/task2.yaml → part_b.b3, b3_retained` |
| Data checks (generator invariants, regimes, overlap) | `b/data_check.json`, `resources.json → stream_test_sequence_overlap` |
| Final checkpoints | `b/<run>/seed<s>/final.safetensors` (FP32, 1.7 MB each) |
| C1 cache validation + full-cache accuracy per cell | `summary/c1_checks.csv`, `c/c1_checks.jsonl`, `summary_c.md → C1` |
| Single matched-INT4-budget table (accuracy, reference NLL, KL, retained evidence, packed bytes) | `summary/c_main.csv`, `summary_c.md` |
| Breakdowns by length, evidence position, distractors | `summary/c_breakdowns.csv`, `figures/task2/c_accuracy_breakdowns.png` |
| Paired CIs for principal differences | `summary/c_bootstrap.csv` |
| Per-prompt realised bytes / fraction, all per-prompt metrics | `summary/c_per_prompt.csv`, `c/prompts_worker{0,1}.jsonl` |
| KV systems: prefill / scoring / decode times, packed vs allocated | `summary/c_systems.csv`, `summary_c.md` |
| Packed encode / decode and decode-step timing at batch 1 and 8, both lengths | `summary/c_bench.csv`, `c/bench.jsonl`, `figures/task2/c_encode_decode_bench.png` |
| Aligned generations with evidence spans, FP16 selections and selection masks | `summary/c_qualitative.csv`, `c/qualitative/*.json`, `figures/task2/c_selection_masks.png` |
| Reproducibility | `configs/task2/task2.yaml`, `results/task2/config_resolved_{ab,c}.yaml`, `b/*/seed*/config_resolved.yaml`, `kaggle/21_task2ab_full.ipynb`, `kaggle/23_task2c_full.ipynb` |

## 5. Caveats and deviations to state

1. **Tiled attention is a Python reference.** Its latency (seconds at L = 8192) reflects one kernel launch per tile,
   not the tiled algorithm; the autograd backward stores all tile intermediates (3.2 GB at 8192), the recompute
   backward does not (0.17 GB). Neither is FlashAttention; PyTorch's FlashAttention backend is unavailable on the T4.
2. **Gradient reference only up to L = 4096**; at 8192 only outputs are compared (FP32 backward reference does not fit).
   Dense forward+backward at 8192 is OOM (recorded, not forced).
3. **B3 was changed after seeing the A+B results.** The first, pre-registered design (delta rule) is retained and
   reported as unsuccessful/inconclusive; the reported curriculum intervention was chosen from training/dev curves and
   its prediction was fixed before its run. The curriculum ran in a later Kaggle session (Part C notebook, GPU 1) with
   the same code and data streams.
4. **Embedding scale √d** was chosen from a training-loss pilot before the full run (no dev/test data); it is part of
   the shared model for every mechanism.
5. **Plateaus within the fixed budget**: dense K=16 mixed, linear K=16, delta K=16 and local/dilated (K=4 and 16) stay
   at the 1/K plateau for 4,500 updates; linear K=8 has not converged (seed spread 0.41–0.93). These are optimisation
   outcomes under the fixed protocol, not proofs of capacity limits (dense K=16 learns with near-only data or the
   curriculum). The window models' far failure is the architectural 2(W − 1) = 126 access limit.
6. **Masked training ≠ sparse kernels**: window / dilated heads were trained with dense boolean masks, so their
   measured training cost exceeds dense attention; the structured versions in the sweep are separate implementations
   (verified equal).
7. **Timing noise**: MQAR runs shared the machine (two GPUs in parallel); the per-mechanism runtime table and Part A ran
   alone on GPU 0. Part C prompts ran on both GPUs in parallel (paired policy timings per prompt, order rotated).
8. **Encoded lengths exceed the nominal targets** (2,605–2,649 and 5,193–5,243 context tokens for the "2,048" /
   "4,096" cells); the data repo documents `target_tokens` as nominal. All analyses use the actual lengths.
9. **Packed storage vs GPU memory**: quantized caches are dequantized layer by layer before SDPA, so decode is slower
   (≈52 vs 38 ms/token at batch 1) and peak allocated memory is dominated by the model weights and the FP16 context copy
   kept for compression; serialized bytes are not allocated memory. Eviction after prefill does not lower the prefill
   peak (4.93 GB mean).
10. **Question-aware scoring is simplified** (no pooling, per-(layer, KV head) top-k, GQA sum) and needs an extra suffix
    pass on the full cache (charged as scoring time, 0.078 s); it is SnapKV-inspired, not SnapKV.
11. **FP16 is correct on all 180 prompts**, so conditional and unconditional accuracies coincide; several differences
    sit at the 0/100 % boundary (bootstrap CIs of width 0).
12. The dry-run outputs in `results/task2_dryrun/` are pipeline tests only and are never reported.
