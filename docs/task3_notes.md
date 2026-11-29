# Task 3 — design choices, settings, evidence map and caveats

Reference notes for Task 3 (exact speculative sampling, off-/on-policy draft distillation, distribution alignment,
speculative execution). Every number below is copied from a file under `results/task3/`. Regenerate the tables and
figures with `python -m pa4.task3.aggregate`; the full tables are in `results/task3/summary/summary.md` and the CSVs next to it.
The audit against the manual (106 checks on the result files) is `results/task3/summary/audit.json`
(`python scripts/task3_audit.py`). Full run: one Kaggle session, 2× T4, 26 jobs, about 2.9 h (`results/task3/_status/`).

## 1. Setup actually used

| Item | Value | Where recorded |
|---|---|---|
| Hardware / software | Kaggle 2× Tesla T4 (sm_75, 14.56 GB), torch 2.11.0+cu130, transformers 4.57.1, huggingface_hub 0.36.2, peft 0.17.1, SDPA attention | `checks/real_model_checks.json → env`, `results/env/` |
| Target / teacher | `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, FP16, frozen; 1,543,714,304 parameters | `checks/real_model_checks.json`, `summary/param_counts.csv` |
| Draft / student | `Qwen/Qwen2.5-0.5B-Instruct` @ the locked revision (`splits/common/local_source_revisions.json`), FP16 frozen backbone; 494,032,768 parameters (tied embeddings once) | same |
| LoRA | r 8, α 16, dropout 0, q/k/v/o_proj, PEFT default init (A Kaiming, B 0) under `torch.manual_seed(training seed)`; 1,081,344 FP32 parameters (0.22 % of the draft) | `configs/task3/task3.yaml → distill.lora`, `train/<run>/resources.json` |
| Format | Qwen chat template, default system prompt, one user turn, `add_generation_prompt=True`; identical text and token IDs for both tokenizers on all 920 prompts; EOS = `<\|im_end\|>` or `<\|endoftext\|>` (emitted and counted as an output token) | `checks/tokenizer_check.json` |
| Sampling (everywhere) | own sampler: softmax over the full 151,936-logit vocabulary at T = 1, top-p 1, top-k off, repetition penalty 1.0; uniforms from numpy PCG64 per sequence, inverse-CDF draws (float64 cumulative sums). The models' generation_config defaults (T 0.7, top-p 0.8, top-k 20, repetition penalty 1.1) are never used | `pa4/task3/specdec.py`, `configs/task3/task3.yaml → sampling` |
| Data | 500 GSM8K training IDs + 300 short-form training prompts (800-prompt pool shared by both methods); 120 held-out prompts = 60 GSM8K test + 30 familiar-template + 30 shifted-template short-form. No test prompt in training; the training templates are exactly the 3 familiar templates, the 3 shifted templates never occur in training | `checks/data_check.json` |
| Distillation budget | per run 40,000 teacher-scored response tokens (30,000 math + 10,000 short), caps 192 / 32, microbatch 1, exactly 256 scored tokens per update (156 × 256 + 1 × 64 = 157 updates), AdamW (0.9, 0.999, ε 1e-8) LR 3e-4 constant, weight decay 0.01, FP16 autocast + dynamic GradScaler (unscale, clip 1.0), KL ÷ supervised tokens of the update | `configs/task3/task3.yaml → distill`, `train/<run>/config_resolved.yaml` |
| Runs | off_s6304, off_s6305, on_s6304, on_s6305, each from the original checkpoint | `results/task3/train/` |
| Evaluation | γ ∈ {2, 4}; 120 prompts; 2 paired repetitions (repetition r on GPU r); 64-token EOS-aware speed cap; fixed-64-token diagnostic on the first 24 GSM8K test prompts (EOS ignored for timing); standalone accuracy at caps 512 / 32 | `configs/task3/task3.yaml → bench, standalone` |
| Statistics | paired percentile bootstrap over prompts, 10,000 resamples, seed 6304, repetitions averaged per prompt first, training seeds separately and as seed means | `pa4/task3/costmodel.py` |

## 2. Design choices (where the manual leaves a choice open)

**Sampler (Step 1)**
- One generic implementation (`specdec.speculative`) over a runner interface used by both the toy Markov model and the
  real HF models. Round with proposal length g = min(γ, remaining − 1): g draft passes (the last proposal is sampled but
  not fed), one target pass over the last committed token + the g proposals (γ + 1 tokens), sequential acceptance
  u < p/q, positive residual on the first rejection, bonus token from p_{g+1} when all g are accepted. Rollback: target
  cache cropped to old length + k, draft cache to old length + min(k, g − 1); absolute position IDs = cache positions.
  A round with g = 0 is a plain target step; the output never exceeds the budget. The draft loop does not synchronise
  with the host, so proposals after a draft EOS are computed but never emitted; an accepted EOS ends generation. If the
  positive residual has zero mass numerically, p is used (counted as `residual_fallback`; 0 occurrences).
- Toy: 3 symbols, position-dependent transition matrices for 3 steps (target and a different draft), exact joint law of
  the 27 length-3 sequences by enumeration, 100,000 sequences per sampler (seeds 6304 + 1000·i), Pearson χ² df 26.
- Prefill = prompt[:-1] for both models and for target-only, so every decode step / round has the same structure.

**Prefix banks (deviation: regenerated, not supplied)**
- The course script `setup_data.py --prefix-banks` fails in transformers 4.57.1 at its first prompt:
  `generate(..., generator=gen)` raises `ValueError: The following model_kwargs are not used by the model: ['generator']`
  (return code 1, no bank written; `results/task3/checks/supplied_prefix_bank_script.json`). Its generate arguments also
  leave the models' repetition_penalty 1.1 in effect, which is not the T = 1 target law used by the speculative sampler.
- All seven banks were therefore generated with our sampler using the script's prompts (60 GSM8K + 60 short-form test
  prompts, index j), chat template, seed formula (teacher 6304 + 10007·j, draft + 123), 192-token cap and position rule
  (`random.Random(f'PA4-banks-v1:6304:{pid}:{bank}')`, 8 positions in [1, 16], 8 in [17, 32], 16 in [33, 64], 16 in
  [65, 192]; position p = predicting response token p), at repetition penalty 1.0. Bank (iii) uses the exact speculative
  sampler (original draft, γ = 4) with the teacher bank's seeds. Own-student banks: seed 6304 + 10007·j + 500 + k, produced
  by each run's merged FP16 checkpoint (named in every record). Banks (i), (ii) and the own-student banks use the batched
  sampler (left padding, batch 30); bank (iii) is batch 1.

**Distillation (Steps 3–4)**
- Schedule: per category, a seeded permutation of the prompt IDs (math PCG64(seed), short PCG64(seed + 1)), traversed
  cyclically; the next presentation comes from the category with the smaller fraction of its quota used (ties → math).
  Off- and on-policy at a seed see the same per-category prompt sequences (checked in the audit).
- Off-policy pool: one T = 1 teacher response for each of the 800 training prompts, generated per training seed
  (rollout seed = seed·100000 + prompt index, batches of 50 math / 100 short); a re-presented prompt reuses its pool
  response. On-policy: a fresh response from the current student (PEFT model under FP16 autocast, no gradient) for every
  presentation (rollout seed = seed·100000 + 20000 + presentation index); the producing update index is stored.
- Scored tokens = every response position including the EOS position. Teacher log-probabilities from one forward over
  prompt + response[:-1]; student KL over the full vocabulary. A response crossing an update boundary is split and its
  remainder re-forwarded with the updated student; a category quota ending mid-response scores only the permitted prefix.
- Recovery checkpoint every 25 updates (LoRA + AdamW + scaler + schedule + pending presentation) locally and to a private
  HF repo; a resumed run is bit-identical on CPU (unit test).

**Merging (Step 6)** — fresh FP16 backbone, W ← fp16(fp32(W) + (α/r)·B·A) for the 96 adapted projections (one
rounding), saved to scratch and the private HF Hub repo `<user>/atml-pa4-ckpts` under `task3/task3/merged/<run>` (PEFT
adapters under `task3/task3/adapters/<run>`); the FP32 adapter tensors are committed (`results/task3/train/<run>/adapter.pt`).
Merged-vs-unmerged check on the 8 prompts `GSM8K-train-0000…0003` + `SHORT-train-…` (the first 4 of each training category).

**Distribution evaluation (Step 5)** — every draft (original + 4 merged) on every bank, same saved positions; token-
weighted means. Target-vs-speculative check: randomised PIT u = F_p(x − 1) + V·p(x) of every bank token under the teacher
(token-ID order, V from PCG64(6304)); uniform under the teacher's law. Disagreement rule: teacher bank, per domain the 3
saved prefixes with the largest |TV(off_s6304) − TV(on_s6304)|.

**Benchmarks (Steps 2, 6)**
- Every (prompt, draft, γ) speculative run has its own adjacent target-only run with the same seed (6304 + 1000·rep + j);
  condition order rotated by prompt index (reversed in repetition 1), spec / target-only order alternated. Warm-up: 2
  training prompts per condition (durations in `bench/*_warmup.json`). All five drafts and the target are loaded together
  on the GPU of the repetition.
- Synchronised timers: draft proposal (draft passes + draft sampling), target verification, acceptance / residual / bonus
  sampling, cache rollback; prefill and host overhead (total − prefill − parts) separately.
- Cost model: target step = target-only per-step forward time of the adjacent runs; c = draft-proposal time per draft pass
  ÷ target step; v_γ = verification time per verification round ÷ target step (includes the few end-of-budget rounds with
  g < γ); α = accepted / examined; Ŝ_γ = (1 + Σα^j)/(γc + v_γ); measured S = speculative ÷ target-only steady-decode tokens/s
  (and end to end); break-even α by bisection (`costmodel.py`).
- Peak memory: measured peak allocated per call (reset before each call) and a derived "target + this draft" value =
  target weights + draft weights + incremental peak.

**Standalone accuracy (Step 7)** — scorer `t3-v1`, fixed before any run: math = last `\boxed{}` content (else the whole
response), last number, commas removed, numeric equality with the GSM8K `####` answer; unextractable = no number.
Short form: exact match after stripping whitespace, surrounding quotes / backticks / asterisks and one trailing period;
format_compliant = normalised output is exactly one month name / integer / two capital letters; contains_answer reported
separately. truncated = cap reached without EOS. T = 1 sampling, 2 seeded repetitions (seed 7304 + 1000·rep + j), batched.

## 3. Headline numbers

**Step 1** (`sampler/toy_chi2.json`, `summary/sampler_chi2.csv`)

| sampler | χ² (df 26) | p | rejected at 0.01 |
|---|---|---|---|
| target-only | 25.46 | 0.493 | no |
| speculative γ = 1 / 2 / 4 | 18.01 / 18.12 / 30.53 | 0.876 / 0.871 / 0.246 | no |
| wrong residual (→ p) γ = 1 / 2 | 9,577 / 17,052 | ≈ 0 | yes |

Minimum expected count 500. With length-3 outputs the budget rule caps g at 2, so γ = 4 behaves like γ = 2 in the toy.
Mechanics pass (one-token rounds, full acceptance + bonus, variable proposal length, EOS via acceptance / residual / bonus /
target step). Real models: max TV between split-prefill or rolled-back caches and a fresh full forward 4.3e-3 (FP16), same
argmax at every position, cache lengths as expected; target-as-draft acceptance 1.000.

**Distillation** (`summary/distill_costs.csv`, `distill_seed_variation.csv`, `merge_check.csv`)

| run | updates (skipped) | presentations | teacher pool s | student rollout s | teacher scoring s | fwd+bwd s | total incl. merge s | peak GB | KL first 5 / last 10 updates |
|---|---|---|---|---|---|---|---|---|---|
| off_s6304 | 157 (0) | 847 | 145.3 | 0 | 38.7 | 152.3 | 337.3 | 6.04 | 0.110 / 0.112 |
| off_s6305 | 157 (0) | 832 | 144.7 | 0 | 38.1 | 147.4 | 331.3 | 5.93 | 0.116 / 0.096 |
| on_s6304 | 157 (1) | 824 | 0 | 1,960 | 40.9 | 146.1 | 2,148 | 5.13 | 0.182 / 0.212 |
| on_s6305 | 157 (1) | 827 | 0 | 1,952 | 40.9 | 144.9 | 2,139 | 4.99 | 0.145 / 0.133 |

Mean response length math 182–184 / short 14.7–15.2 tokens; 2 quota-truncated and 153–156 boundary-split presentations
per run; merge 0.02 s each. Pool: 90,333 / 90,969 math and 4,464 / 4,489 short tokens (EOS fraction 0.23 math, 0.74–0.77
short). Merged vs unmerged: max |Δlogit| 0.28–0.52, mean KL 3–6e-5, argmax agreement 0.995–0.998.

**Distribution alignment** (`summary/dist_main.csv`; teacher bank, token-weighted)

| draft | forward KL | reverse KL | TV-based 1 − TV | greedy agreement |
|---|---|---|---|---|
| original | 0.180 | 0.213 | 0.883 | 0.890 |
| off_s6304 / off_s6305 | 0.158 / 0.157 | 0.206 / 0.206 | 0.888 / 0.888 | 0.897 / 0.895 |
| on_s6304 / on_s6305 | 0.156 / 0.157 | 0.238 / 0.226 | 0.881 / 0.884 | 0.898 / 0.899 |

Own-rollout banks give lower 1 − TV for every draft (0.838–0.865); familiar-template prefixes: original 0.830 vs
trained 0.887–0.895 (positions 1–64); shifted templates: original 0.820 vs trained 0.791–0.809. Seed dispersion of
1 − TV ≤ 0.004. Target vs speculative bank: PIT KS p = 0.739 (i) / 0.023 (iii) / 0.014 (original-draft bank ii);
two-sample KS (i) vs (iii) p = 0.34; paired (iii) − (i): teacher log-prob per token −0.012 [−0.064, 0.038], length
+3.4 [−0.6, +7.6] tokens, original-draft 1 − TV +0.0005 [−0.010, 0.011].

**Speculative decoding** (`summary/bench_conditions.csv`, `cost_model.csv`, `bench_bootstrap.csv`; Step 6, 120 prompts × 2 reps)

| draft | γ | accepted / examined | accepted / proposed | accepted per verification | target passes / token | mean per-prompt speedup [95 % CI] | steady-decode S | Ŝ_γ |
|---|---|---|---|---|---|---|---|---|
| original | 2 | 0.861 | 0.794 | 1.58 | 0.395 | 0.876 [0.850, 0.902] | 0.974 | 0.986 |
| original | 4 | 0.867 | 0.692 | 2.72 | 0.274 | 0.787 [0.754, 0.819] | 0.866 | 0.886 |
| off_s6304 | 2 / 4 | 0.876 / 0.870 | 0.819 / 0.697 | 1.63 / 2.74 | 0.388 / 0.272 | 0.906 [0.879, 0.932] / 0.807 [0.775, 0.838] | 0.992 / 0.873 | 0.998 / 0.893 |
| off_s6305 | 2 / 4 | 0.872 / 0.871 | 0.812 / 0.700 | 1.61 / 2.74 | 0.390 / 0.272 | 0.904 [0.878, 0.928] / 0.809 [0.777, 0.841] | 0.987 / 0.873 | 0.996 / 0.891 |
| on_s6304 | 2 / 4 | 0.868 / 0.870 | 0.808 / 0.701 | 1.61 / 2.75 | 0.391 / 0.271 | 0.897 [0.872, 0.922] / 0.810 [0.778, 0.840] | 0.986 / 0.874 | 0.992 / 0.888 |
| on_s6305 | 2 / 4 | 0.863 / 0.866 | 0.800 / 0.688 | 1.59 / 2.70 | 0.392 / 0.275 | 0.887 [0.862, 0.911] / 0.797 [0.766, 0.829] | 0.973 / 0.863 | 0.982 / 0.884 |

- c = 0.831–0.836 (γ 2) / 0.836–0.839 (γ 4), v_γ = 0.976–0.985, target step ≈ 35.1 ms; break-even α = 0.875–0.880 (γ 2),
  0.927–0.929 (γ 4); measured α is below both, so no condition is faster than target-only (fixed-64 diagnostic: γ 2 ratios
  0.988–1.005, γ 4 0.888–0.932). Microbenchmark: draft step / target step 0.83–0.88 at prompt lengths 64–1,024;
  verification of 2–5 tokens costs 0.94–0.99 of a target step.
- Per token (ms, γ 4, original): draft proposal 31.2, target verification 9.4, acceptance sampling 0.15, rollback 0.05,
  prefill 1.9 (total 42.7) vs target-only 36.4 total. Peak allocated (target + draft, derived) 3.81 GB.
- Paired differences vs original (seed means): off-policy acceptance +0.024 [0.009, 0.040] (γ 2) / +0.014 [0.002, 0.028]
  (γ 4), speedup +0.029 [0.012, 0.047] / +0.021 [0.003, 0.041]; on-policy acceptance +0.009 [−0.006, 0.024] / +0.008
  [−0.005, 0.022], speedup +0.016 [0.002, 0.031] / +0.016 [−0.003, 0.039]; on − off acceptance −0.015 [−0.025, −0.006] (γ 2)
  / −0.007 [−0.014, −0.0001] (γ 4). Per seed in `bench_bootstrap.csv` (on_s6305 − original not distinguishable from 0).
- Workload (γ 2 acceptance): math 0.869–0.885 for all drafts; familiar 0.793 original vs 0.854–0.888 trained; shifted 0.813
  original vs 0.799–0.822 trained. Speedup is lowest for short outputs (1–8 tokens: 0.62–0.72) and highest at 33–64 tokens
  (0.88–1.00). EOS within 64 tokens in about 45 % of speculative runs (math almost never).
- Unmerged PEFT adapter (off_s6304, fixed-64 prompts): c 1.27–1.29 vs 0.83–0.84 merged; speculative 20.7 / 17.9 tok/s vs
  27.8 / 25.6 merged (γ 2 / 4); no break-even α exists for the unmerged wrapper.

**Standalone accuracy** (`summary/standalone_accuracy.csv`, `standalone_bootstrap.csv`; 2 reps)

| model | math | familiar (exact / contains) | shifted (exact) | math truncated at 512 |
|---|---|---|---|---|
| target | 0.642 | 0.350 / 0.933 | 0.683 | 0.017 |
| original | 0.350 | 0.333 / 0.750 | 0.833 | 0.075 |
| off_s6304 / off_s6305 | 0.292 / 0.242 | 0.350 / 0.333 | 0.900 / 0.883 | 0.092 / 0.175 |
| on_s6304 / on_s6305 | 0.225 / 0.225 | 0.333 / 0.333 | 0.850 / 0.867 | 0.275 / 0.292 |

Math accuracy differences vs original: off_s6304 −5.8 pp [−13.3, +1.7], off_s6305 −10.8 [−18.3, −3.3], on_s6304 −12.5
[−20.0, −5.0], on_s6305 −12.5 [−21.7, −4.2]. Unextractable 0 everywhere.

**Amortisation** (`summary/amortisation.csv`; length-normalised saving per 64-token-cap request = tokens emitted ×
(target-only − speculative time per token))

| run | upfront s (incl. merge) | saving vs target-only, s per request, γ 2 / 4 | saving vs original draft, s per request, γ 2 / 4 | requests to break even vs original draft, γ 2 / 4 |
|---|---|---|---|---|
| off_s6304 | 337.3 | −0.036 / −0.236 | +0.064 / +0.052 | 5,314 / 6,439 |
| off_s6305 | 331.3 | −0.044 / −0.232 | +0.048 / +0.070 | 6,946 / 4,741 |
| on_s6304 | 2,147.9 | −0.045 / −0.223 | +0.040 / +0.049 | 54,209 / 43,916 |
| on_s6305 | 2,139.0 | −0.063 / −0.251 | +0.031 / +0.021 | 69,119 / 104,517 |

No draft (original included: −0.068 / −0.245 s per request) is faster than target-only, so nothing breaks even against
target-only decoding; against speculative decoding with the original draft, distillation pays back after the listed number
of requests. The raw paired request-time differences (different output lengths) are also in the CSV.

## 4. Required evidence → files

| Manual item | File(s) |
|---|---|
| Sampler correctness: 100,000-trial Markov χ², negative control, joint probabilities | `sampler/toy_chi2.json`, `sampler/toy_joint_table.csv`, `summary/sampler_chi2.csv`, `figures/task3/sampler_toy_joint.png` |
| Cache rollback, bonus token, EOS, one-token rounds, variable proposal length | `sampler/toy_chi2.json → mechanics`, `checks/real_model_checks.json`, `summary/real_model_checks.csv`, `tests/test_task3_core.py` |
| Same-condition target-only reference | `target_only` block of every row in `bench/s2_rep*.jsonl`, `bench/s6_*.jsonl` |
| Model / tokenizer agreement, data checks | `checks/tokenizer_check.json`, `checks/data_check.json` |
| Supplied bank-script behaviour (deviation) | `results/task3/checks/supplied_prefix_bank_script.json` |
| Distillation: loss / scored-token curves, costs, parameter counts, seed variation | `figures/task3/distill_curves.png`, `train/<run>/train_log.jsonl`, `train/<run>/resources.json`, `summary/distill_costs.csv`, `summary/param_counts.csv`, `summary/distill_seed_variation.csv` |
| Per-presentation records (source ID, rollout seed, response IDs, termination, scored tokens) | `train/<run>/presentations.jsonl`, `train/pool_s<seed>.jsonl` |
| Merging and merged-vs-unmerged error | `merge/<run>.json`, `summary/merge_check.csv` |
| Banks (teacher, original draft, exact speculative, own-student) | `banks/*.jsonl` |
| Distribution alignment (fKL, rKL, TV, 1 − TV, greedy) on common prefixes, cross-evaluation | `dist/per_prefix.parquet`, `summary/dist_main.csv`, `figures/task3/dist_bank_by_draft.png` |
| Breakdowns by workload and position; seed dispersion; aligned disagreements | `summary/dist_breakdown.csv`, `summary/dist_breakdown_short_long.csv`, `figures/task3/dist_expected_acceptance_by_position.png`, `summary/dist_seed_dispersion.csv`, `summary/dist_disagreements.csv`, `dist/prefixes.parquet` |
| Target-vs-speculative consistency | `summary/consistency_target_vs_spec.csv`, `summary/consistency_target_vs_spec.json`, `dist/pit.parquet`, `figures/task3/consistency_pit.png` |
| Step 2 baseline, warm setup, prefill, steady decode, isolated decode costs | `bench/s2_rep{0,1}.jsonl`, `bench/s2_micro.jsonl`, `bench/*_warmup.json`, `checks/real_model_checks.json → model_load_seconds`, `summary/microbench.csv`, `summary/bench_warmup.csv` |
| Acceptance fractions, accepted-prefix lengths, target passes, draft work, tokens/s, latency, memory, γ 2 / 4 | `summary/bench_conditions.csv`, `summary/bench_conditions_by_rep.csv`, `summary/bench_per_prompt.csv` |
| Four-part per-round time decomposition, prefill and host overhead | `summary/time_decomposition.csv`, `figures/task3/bench_time_decomposition.png` |
| c, v_γ, Ŝ_γ, measured S_γ, break-even α | `summary/cost_model.csv`, `figures/task3/bench_measured_vs_projected.png` |
| Paired bootstrap CIs (throughput, acceptance, per seed) | `summary/bench_bootstrap.csv` |
| Workload / output-length dependence, expected vs measured acceptance | `summary/bench_by_domain.csv`, `summary/bench_by_output_length.csv`, `summary/expected_vs_measured_acceptance.csv`, `figures/task3/expected_vs_measured_acceptance.png` |
| Fixed-64-token diagnostic; unmerged-adapter timing | `bench/s6_fixed64_rep{0,1}.jsonl`, `bench/s6_unmerged.jsonl`, `bench/s6_unmerged_micro.jsonl` (rows `s6f`, `s6_unmerged` in the summary CSVs) |
| EOS / truncation, standalone accuracy, extraction and format compliance | `standalone/standalone.jsonl`, `summary/standalone_accuracy.csv`, `summary/standalone_bootstrap.csv`, `eos_frac_*`, `truncated_frac_spec` in `bench_conditions.csv` |
| Amortised training cost | `summary/amortisation.csv` |
| Representative matched-prompt continuations (fixed rule) | `summary/qualitative.csv`, `summary/summary.md → Representative matched-prompt continuations` |
| Reproducibility | `configs/task3/task3.yaml`, `results/task3/config_resolved.yaml`, `train/<run>/config_resolved.yaml`, `kaggle/31_task3_full.ipynb`, `summary/audit.json` |

## 5. Caveats and deviations to state

1. **Prefix banks regenerated** with our sampler (supplied script crashes in transformers 4.57.1 and would keep
   repetition penalty 1.1); prompts, seeds, positions, cap and chat template follow the script. Banks (i), (ii) and the
   own-student banks were sampled in left-padded batches of 30, bank (iii) at batch 1 (same law, FP16-level probability
   differences).
2. **Consistency check**: PIT of bank (iii) under the teacher has KS p = 0.023 (not rejected at 0.01; bank (i) 0.739); the
   two-sample test and all paired differences include 0. The original-draft bank's PIT is only mildly non-uniform
   (p = 0.014) because draft and teacher are close (1 − TV ≈ 0.88), so this check has limited power.
3. **No speedup on this setup.** HF eager decoding on the T4 is launch-bound: the 0.5B draft (24 layers) costs 0.83–0.84 of a
   1.5B target step (28 layers) and a 3–5-token verification costs about one target step, so the break-even α (0.875–0.880 for γ 2, 0.927–0.929 for γ 4)
   exceeds the measured α (0.86–0.88). This is a property of the implementation and hardware (no CUDA graphs / fused
   kernels), not of the sampling method. Ŝ_γ tracks the measured steady-decode S within 0.01–0.02.
4. **Step 2 and the Step 6 original-draft condition use the same seeds**, so their token trajectories (and acceptance
   counts) are identical; their timings are separate measurements. Step 2 ran on GPU 0 while GPU 1 trained an on-policy
   student (shared host CPU); the Step 6 repetitions ran concurrently on the two GPUs (target-only 25.5 tok/s in both).
5. **Merged weights are FP16-rounded**: merged vs unmerged max |Δlogit| up to 0.52 (mean KL ≤ 6e-5). The unmerged PEFT
   wrapper raises the draft step to 1.27–1.29 target steps.
6. **Short-form exact match is low for every model** (familiar 0.33–0.35, even for the target) because answers often add
   words or units (e.g. "5638 crates"); contains-answer is 0.75–0.95. The scorer was fixed before any evaluation.
7. **Distillation changes are small and partly negative**: forward KL on the teacher bank falls (0.180 → 0.156–0.158), 1 − TV
   rises only for off-policy (+0.005); on-policy reverse KL rises; standalone math accuracy falls (−5.8 to −12.5 pp) and
   on-policy students truncate more at 512 tokens (0.28–0.29 vs 0.08).
8. **GradScaler** skipped 1 update in each on-policy run (0 off-policy); the skipped update's 256 tokens count toward the quota.
9. **Constant LR** (no schedule in the manual); one teacher pool per training seed (800 responses), short prompts re-presented
   about 2.2 times, about 165 of the 500 math prompts used per run.
10. **v_γ includes end-of-budget rounds with g < γ**; c includes the draft's sampling op inside the proposal timer.
11. **Amortisation uses a length-normalised per-request saving** (the paired speculative and target-only runs emit different
    numbers of tokens under EOS); this choice was made in the aggregation after the run (the raw differences are kept).
12. **64-token speed outputs are not math answers**; accuracy comes only from the separate standalone evaluation.
13. Merged checkpoints and PEFT adapters were uploaded to the private HF Hub repo asynchronously (paths in `merge/<run>.json`);
    the committed `adapter.pt` files are sufficient to re-merge deterministically.
14. `results/task3_dryrun/` holds the check-notebook outputs (pipeline test only, never reported).
