# Task 3 summary (task3_dryrun)

All numbers below are computed by `python -m pa4.task3.aggregate` from the files under `results/task3_dryrun/`; CSVs next to this file hold the complete tables.

## Step 1 - exact speculative sampling: validation

Toy: 3-symbol position-dependent Markov target vs a different draft, joint law of length-3 sequences (27 cells, exact by enumeration), 100,000 fixed-seed sequences per sampler, Pearson chi-square df 26. Overall pass: **True** (correct samplers not rejected at 0.01, the wrong-residual sampler rejected, all expected counts >= 10).

| sampler | n_sequences | chi2 | df | p_value | min_expected_count | rejected_at_0.01 | max_abs_freq_error | acc_per_examined | bonus_rounds | residual_rounds | one_token_rounds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| target_only | 100000 | 25.46 | 26 | 0.4933 | 500 | False | 0.00163 |  | 0 | 0 | 0 |
| spec_gamma1 | 100000 | 18.01 | 26 | 0.8755 | 500 | False | 0.00172 | 0.6999 | 91049 | 39038 | 78864 |
| spec_gamma2 | 100000 | 18.12 | 26 | 0.8714 | 500 | False | 0.00159 | 0.7095 | 71951 | 58096 | 28049 |
| spec_gamma4 | 100000 | 30.53 | 26 | 0.2462 | 500 | False | 0.00222 | 0.7085 | 71776 | 58310 | 28224 |
| wrong_gamma1 | 100000 | 9577 | 26 | 0 | 500 | True | 0.0643 | 0.7058 | 91654 | 38200 | 78492 |
| wrong_gamma2 | 100000 | 1.705e+04 | 26 | 0 | 500 | True | 0.07911 | 0.7124 | 72704 | 57520 | 27296 |

Mechanics: one_token_round pass, full_acceptance_bonus pass, variable_proposal_length pass, eos pass (EOS emitted via ['bonus', 'eos_accepted', 'residual', 'target']). Joint table: `summary/../sampler/toy_joint_table.csv`.

Figure: `sampler_toy_joint.png`.

Real models (Tesla T4, attention sdpa): max TV between split-prefill / rolled-back cache distributions and a fresh full forward = 4.31e-03; cache length after rollback always as expected: True; draft = target self-speculation acceptance 1.0000; invariant runs (gamma 2, 4, cache length asserted every round) 4; pass **True**.

Supplied prefix-bank script (`-s -E /tmp/atml-pa4-datasets/scripts/setup_data.py --prefix-banks --limit-prefix-prompts 2 --force`): return code 1; error: `ValueError: The following `model_kwargs` are not used by the model: ['generator'] (note: typos in the generate arguments will also show up in this list)`; bank written: False; settings left in effect by its arguments: {"model_target": {"do_sample": true, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.1}, "model_draft": {"do_sample": true, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.1}}.

## Steps 3-4 - distillation (40,000 teacher-scored tokens per run)

Cost components are separate synchronised wall-clock totals on one T4 (teacher generation = the off-policy pool, counted per response share of its batch; merge = merge into a fresh FP16 backbone).

| run | updates | skipped_updates | presentations | mean_len_math | mean_len_short | eos_frac_math | quota_truncated | split_across_updates | teacher_generation_s | student_rollout_s | teacher_scoring_s | student_fwd_bwd_s | optimizer_s | merge_s | total_with_merge_s | peak_alloc_gb | kl_first5 | kl_last10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| off_s6304 | 4 | 1 | 17 | 155 | 17.33 | 0.4 | 2 | 3 | 12.45 | 0 | 0.7674 | 2.953 | 0.02472 | 0.01856 | 16.22 | 4.978 | 0.2412 | 0.2412 |
| off_s6305 | 4 | 1 | 18 | 192 | 14.64 | 0 | 2 | 2 | 12.34 | 0 | 0.8262 | 2.883 | 0.02378 | 0.01874 | 16.09 | 5.006 | 0.1722 | 0.1722 |
| on_s6304 | 4 | 0 | 18 | 185.5 | 15.79 | 0.25 | 2 | 3 | 0 | 47.3 | 0.8981 | 3.47 | 0.3526 | 0.01905 | 52.04 | 4.999 | 0.2911 | 0.2911 |
| on_s6305 | 4 | 0 | 18 | 172 | 15 | 0.25 | 2 | 3 | 0 | 43.48 | 0.8936 | 3.103 | 0.02973 | 0.01806 | 47.52 | 5.015 | 0.1962 | 0.1962 |

Training-seed variation (final 10 updates):

| method | kl_last10_mean | kl_last10_abs_seed_diff | train_total_s_mean | train_total_s_abs_seed_diff |
|---|---|---|---|---|
| off | 0.2067 | 0.06901 | 16.14 | 0.1243 |
| on | 0.2436 | 0.09492 | 49.76 | 4.513 |

Parameter counts (tied embeddings counted once):

| model | parameters | fraction_of_draft |
|---|---|---|
| target Qwen2.5-1.5B-Instruct | 1543714304 | 3.125 |
| draft Qwen2.5-0.5B-Instruct | 494032768 | 1 |
| LoRA adapter (r 8, q/k/v/o) | 1081344 | 0.002189 |

Merged vs unmerged (PEFT wrapper, FP32 adapters) logits on the same 8 training prompts:

| run | max_abs_logit_diff | mean_kl | max_kl | argmax_agreement | max_abs_logit_diff_autocast | kl_merged_vs_original | positions | merge_s | checkpoint_mb |
|---|---|---|---|---|---|---|---|---|---|
| off_s6304 | 0.2344 | 8.762e-05 | 0.009409 | 0.9932 | 0.2812 | 0.01824 | 590 | 0.01856 | 942.3 |
| off_s6305 | 0.2461 | 7.498e-05 | 0.002869 | 1 | 0.3203 | 0.02007 | 590 | 0.01874 | 942.3 |
| on_s6304 | 0.2891 | 6.127e-05 | 0.002102 | 1 | 0.25 | 0.03499 | 590 | 0.01905 | 942.3 |
| on_s6305 | 0.1982 | 4.392e-05 | 0.0008914 | 0.9983 | 0.2734 | 0.04686 | 590 | 0.01806 | 942.3 |

Figure: `distill_curves.png` (off-policy orange, on-policy green; seed 6305 dashed).

## Step 5 - distribution comparison on common prefixes

Token-weighted means over the same saved prefixes (every draft on every bank; teacher = target distribution, full vocabulary, T = 1). Expected one-token acceptance = 1 - TV.

**exp_acc**

| bank | original | off_s6304 | off_s6305 | on_s6304 | on_s6305 |
|---|---|---|---|---|---|
| teacher | 0.8803 | 0.8795 | 0.8771 | 0.875 | 0.8671 |
| exact_spec_original_gamma4 | 0.8485 | 0.8537 | 0.8483 | 0.8456 | 0.842 |
| original_draft | 0.7947 | 0.7974 | 0.7967 | 0.797 | 0.7911 |
| own_off_s6304 | 0.8772 | 0.8807 | 0.8755 | 0.8752 | 0.8704 |
| own_off_s6305 | 0.8328 | 0.8392 | 0.837 | 0.8374 | 0.8351 |
| own_on_s6304 | 0.8679 | 0.8721 | 0.868 | 0.8657 | 0.8604 |
| own_on_s6305 | 0.8008 | 0.8069 | 0.8046 | 0.803 | 0.7996 |

**fkl**

| bank | original | off_s6304 | off_s6305 | on_s6304 | on_s6305 |
|---|---|---|---|---|---|
| teacher | 0.2002 | 0.1927 | 0.1921 | 0.1907 | 0.2001 |
| exact_spec_original_gamma4 | 0.2191 | 0.207 | 0.1986 | 0.2123 | 0.2054 |
| original_draft | 0.3876 | 0.3653 | 0.367 | 0.347 | 0.364 |
| own_off_s6304 | 0.2142 | 0.1935 | 0.1993 | 0.192 | 0.2036 |
| own_off_s6305 | 0.2854 | 0.2577 | 0.2536 | 0.2447 | 0.243 |
| own_on_s6304 | 0.2304 | 0.2142 | 0.2121 | 0.2142 | 0.2198 |
| own_on_s6305 | 0.3461 | 0.3207 | 0.3198 | 0.3129 | 0.3251 |

**rkl**

| bank | original | off_s6304 | off_s6305 | on_s6304 | on_s6305 |
|---|---|---|---|---|---|
| teacher | 0.2549 | 0.2581 | 0.2663 | 0.2838 | 0.3029 |
| exact_spec_original_gamma4 | 0.2369 | 0.2271 | 0.2424 | 0.2582 | 0.2668 |
| original_draft | 0.3781 | 0.3714 | 0.3815 | 0.388 | 0.4001 |
| own_off_s6304 | 0.2283 | 0.218 | 0.2318 | 0.2393 | 0.2526 |
| own_off_s6305 | 0.2515 | 0.2416 | 0.2534 | 0.2551 | 0.2623 |
| own_on_s6304 | 0.2416 | 0.2381 | 0.2401 | 0.2541 | 0.2667 |
| own_on_s6305 | 0.3201 | 0.3086 | 0.3133 | 0.322 | 0.3317 |

**greedy_agree**

| bank | original | off_s6304 | off_s6305 | on_s6304 | on_s6305 |
|---|---|---|---|---|---|
| teacher | 0.9031 | 0.898 | 0.898 | 0.8929 | 0.8878 |
| exact_spec_original_gamma4 | 0.8548 | 0.8495 | 0.8495 | 0.8495 | 0.8387 |
| original_draft | 0.8161 | 0.8161 | 0.8218 | 0.8161 | 0.8218 |
| own_off_s6304 | 0.913 | 0.913 | 0.9068 | 0.913 | 0.9068 |
| own_off_s6305 | 0.8557 | 0.8507 | 0.8408 | 0.8507 | 0.8408 |
| own_on_s6304 | 0.8649 | 0.8757 | 0.8757 | 0.8757 | 0.8703 |
| own_on_s6305 | 0.8109 | 0.8159 | 0.8109 | 0.801 | 0.801 |

Training-seed dispersion:

| bank | method | exp_acc_mean | exp_acc_abs_seed_diff | fkl_mean | fkl_abs_seed_diff |
|---|---|---|---|---|---|
| teacher | off | 0.8783 | 0.002367 | 0.1924 | 0.0006275 |
| teacher | on | 0.8711 | 0.007827 | 0.1954 | 0.009435 |
| exact_spec_original_gamma4 | off | 0.851 | 0.005366 | 0.2028 | 0.008396 |
| exact_spec_original_gamma4 | on | 0.8438 | 0.00362 | 0.2088 | 0.006956 |
| original_draft | off | 0.7971 | 0.0006917 | 0.3661 | 0.001695 |
| original_draft | on | 0.794 | 0.005906 | 0.3555 | 0.01709 |
| own_off_s6304 | off | 0.8781 | 0.00523 | 0.1964 | 0.005765 |
| own_off_s6304 | on | 0.8728 | 0.004812 | 0.1978 | 0.01153 |
| own_off_s6305 | off | 0.8381 | 0.002214 | 0.2557 | 0.004128 |
| own_off_s6305 | on | 0.8363 | 0.002281 | 0.2438 | 0.001757 |
| own_on_s6304 | off | 0.87 | 0.004139 | 0.2132 | 0.002104 |
| own_on_s6304 | on | 0.8631 | 0.00528 | 0.217 | 0.005591 |
| own_on_s6305 | off | 0.8058 | 0.002341 | 0.3202 | 0.000895 |
| own_on_s6305 | on | 0.8013 | 0.003412 | 0.319 | 0.01221 |

Expected acceptance on the teacher bank by workload and response position:

| domain | span | off_s6304 | off_s6305 | on_s6304 | on_s6305 | original |
|---|---|---|---|---|---|---|
| familiar | short_1-64 | 0.856 | 0.849 | 0.8438 | 0.8383 | 0.8506 |
| math | long_65-192 | 0.9017 | 0.9017 | 0.9026 | 0.8981 | 0.9017 |
| math | short_1-64 | 0.8563 | 0.8545 | 0.8522 | 0.8407 | 0.8602 |
| shifted | short_1-64 | 0.9881 | 0.9848 | 0.9819 | 0.9799 | 0.9868 |

Figures: `dist_expected_acceptance_by_position.png`, `dist_bank_by_draft.png`.

Aligned prefix-level disagreements (rule: teacher bank, per domain the 3 saved prefixes with the largest |TV(off_s6304) - TV(on_s6304)|):

| domain | prompt_id | position | prefix_tail | sampled_next | teacher_top3 | original_top3 | tv_original | off_s6304_top3 | tv_off_s6304 | on_s6304_top3 | tv_on_s6304 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| math | GSM8K-0000 | 110 |  Janet bakes for her friends:**\n   Janet bakes |  muff | ' muff':0.85, ' ':0.15, ' with':0.00 | ' ':0.63, ' muff':0.35, ' eggs':0.01 | 0.500 | ' ':0.67, ' muff':0.30, ' eggs':0.01 | 0.548 | ' ':0.50, ' muff':0.47, ' eggs':0.01 | 0.378 |
| math | GSM8K-0002 | 21 |  remaining 24 liters (10 liters + 1 | 5 | '5':0.91, '4':0.06, ' liter':0.02 | '5':0.73, ' liter':0.25, '0':0.01 | 0.245 | '5':0.54, ' liter':0.43, '0':0.02 | 0.441 | '5':0.63, ' liter':0.33, '0':0.02 | 0.346 |
| math | GSM8K-0000 | 24 | ' market, we need to follow these steps:\n\n1. |  ** | ' Calculate':0.76, ' **':0.22, ' Determine':0.01 | ' Calculate':0.73, ' **':0.25, ' Determine':0.02 | 0.034 | ' Calculate':0.71, ' **':0.25, ' Determine':0.03 | 0.046 | ' Calculate':0.64, ' **':0.31, ' Determine':0.03 | 0.117 |
| familiar | SHORT-familiar-0001 | 38 |  crates purchased is exactly 888. As requested, |  I | ' the':0.68, ' I':0.22, ' we':0.06 | ' the':0.52, ' I':0.38, ' we':0.02 | 0.211 | ' the':0.62, ' I':0.28, ' we':0.03 | 0.110 | ' the':0.50, ' I':0.38, ' we':0.02 | 0.236 |
| familiar | SHORT-familiar-0001 | 34 |  the actual number of crates purchased is exactly 888 | . | ',':0.45, '.':0.31, '.\n\n':0.19 | '.':0.58, ',':0.27, '.\n\n':0.08 | 0.296 | '.':0.64, ',':0.27, '.\n\n':0.07 | 0.337 | '.':0.51, ',':0.36, '.\n\n':0.09 | 0.218 |
| familiar | SHORT-familiar-0001 | 2 | The |  scenario | ' number':0.49, ' integer':0.21, ' question':0.09 | ' integer':0.27, ' number':0.16, ' problem':0.13 | 0.402 | ' integer':0.38, ' number':0.29, ' question':0.06 | 0.309 | ' integer':0.42, ' number':0.17, ' total':0.06 | 0.423 |
| shifted | SHORT-shifted-0001 | 1 |  | 9 | '9':1.00, '`':0.00, 'Digits':0.00 | '9':0.94, 'The':0.01, '0':0.01 | 0.061 | '9':0.97, '0':0.01, 'The':0.00 | 0.024 | '9':0.92, 'The':0.02, 'There':0.02 | 0.079 |
| shifted | SHORT-shifted-0000 | 21 |  2025-10-27. | <\|im_end\|> | '<\|im_end\|>':1.00, ' The':0.00, ' However':0.00 | '<\|im_end\|>':0.98, ' October':0.02, ' Therefore':0.00 | 0.024 | '<\|im_end\|>':0.98, ' October':0.02, ' Therefore':0.00 | 0.021 | '<\|im_end\|>':0.96, ' October':0.03, ' The':0.00 | 0.044 |
| shifted | SHORT-shifted-0000 | 20 | : 2025-10-27 | . | '.':0.99, '<\|im_end\|>':0.01, ',':0.01 | '.':0.99, ',':0.01, ' in':0.00 | 0.007 | '.':0.98, ',':0.01, ' as':0.00 | 0.008 | '.':0.97, ',':0.01, ' in':0.00 | 0.021 |

Target-vs-speculative distributional consistency (banks i vs iii; PIT under the teacher should be U(0, 1) for both, and fail for the original-draft bank; KS tests pool all response tokens):

| bank | tokens | prompts | ks_pit_teacher_p | mean_pit_teacher | ks_pit_original_p | mean_teacher_logp_token | mean_len | eos_fraction |
|---|---|---|---|---|---|---|---|---|
| teacher | 664 | 7 | 0.8885 | 0.4949 | 0.7194 | -0.3437 | 94.86 | 0.5714 |
| exact_spec_original_gamma4 | 636 | 7 | 0.797 | 0.5014 | 0.7501 | -0.3573 | 90.86 | 0.7143 |
| original_draft | 601 | 7 | 0.3091 | 0.5085 | 0.9256 | -1.278 | 85.86 | 0.7143 |

Paired over prompts (bootstrap 95 % CI): ks_two_sample_pit_teacher_vs_spec_p 0.673; diff_mean_teacher_logp_spec_minus_teacher -0.0827 [-0.3185, 0.0792]; diff_len_spec_minus_teacher -4.0000 [-9.1429, -0.5714]; diff_original_exp_acc_spec_minus_teacher -0.0254 [-0.0506, -0.0046]

Figure: `consistency_pit.png`.

## Steps 2 and 6 - speculative execution

Per condition (rows = prompt x repetition; adjacent target-only run per row; s2 = Step 2 pre-distillation baseline, s6 = Step 6 counterbalanced benchmark, s6f = fixed-64-token diagnostic with EOS ignored, s6_unmerged = PEFT wrapper timing). Peak memory = weights of target + this draft + measured incremental peak.

| bench | draft | gamma | prompts | acc_per_examined | acc_per_proposed | mean_accepted_per_verification | target_passes_per_token | draft_passes_per_token | spec_tok_s | target_only_tok_s | mean_prompt_speedup | decode_speedup_pooled | eos_frac_spec | truncated_frac_spec | peak_alloc_gb_pair_derived |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s2 | original | 2 | 8 | 0.84 | 0.7795 | 1.545 | 0.4037 | 0.7802 | 21.28 | 24.6 | 0.8459 | 0.9364 | 0.5 | 0.5 | 3.807 |
| s2 | original | 4 | 8 | 0.871 | 0.7002 | 2.769 | 0.2705 | 1.057 | 19.71 | 23.93 | 0.7984 | 0.8676 | 0.5 | 0.5 | 3.813 |
| s6 | off_s6304 | 2 | 8 | 0.8712 | 0.8248 | 1.639 | 0.3862 | 0.7605 | 22.08 | 24.68 | 0.8709 | 0.9888 | 0.5 | 0.5 | 3.805 |
| s6 | off_s6304 | 4 | 8 | 0.8694 | 0.6862 | 2.687 | 0.2759 | 1.067 | 19.95 | 24.88 | 0.7767 | 0.8493 | 0.4375 | 0.5625 | 3.813 |
| s6 | off_s6305 | 2 | 8 | 0.8922 | 0.8466 | 1.69 | 0.3796 | 0.7454 | 22.78 | 24.95 | 0.889 | 0.9964 | 0.4375 | 0.5625 | 3.807 |
| s6 | off_s6305 | 4 | 8 | 0.8661 | 0.6769 | 2.651 | 0.2791 | 1.08 | 19.84 | 24.91 | 0.7726 | 0.8538 | 0.5 | 0.5 | 3.812 |
| s6 | on_s6304 | 2 | 8 | 0.8542 | 0.7935 | 1.577 | 0.3953 | 0.7789 | 21.72 | 24.51 | 0.8658 | 0.9654 | 0.5 | 0.5 | 3.806 |
| s6 | on_s6304 | 4 | 8 | 0.871 | 0.7024 | 2.752 | 0.2726 | 1.048 | 20.07 | 24.97 | 0.778 | 0.8684 | 0.5 | 0.5 | 3.812 |
| s6 | on_s6305 | 2 | 8 | 0.8376 | 0.7612 | 1.514 | 0.4049 | 0.796 | 21.61 | 24.86 | 0.8498 | 0.9392 | 0.5 | 0.5 | 3.807 |
| s6 | on_s6305 | 4 | 8 | 0.8298 | 0.6317 | 2.466 | 0.2956 | 1.128 | 19.31 | 25.01 | 0.7507 | 0.81 | 0.4375 | 0.5625 | 3.813 |
| s6 | original | 2 | 8 | 0.84 | 0.7795 | 1.545 | 0.4037 | 0.7802 | 21.69 | 24.97 | 0.8497 | 0.9504 | 0.5 | 0.5 | 3.806 |
| s6 | original | 4 | 8 | 0.871 | 0.7002 | 2.769 | 0.2705 | 1.057 | 19.74 | 24.8 | 0.7687 | 0.8729 | 0.5 | 0.5 | 3.813 |
| s6_unmerged | off_s6304 | 2 | 2 | 0.9318 | 0.9011 | 1.783 | 0.3594 | 0.7109 | 29.34 | 27.97 | 1.049 | 1.067 | 0 | 1 | 3.805 |
| s6_unmerged | off_s6304 | 4 | 2 | 0.8598 | 0.6815 | 2.629 | 0.2812 | 1.055 | 24.14 | 28.04 | 0.8594 | 0.8532 | 0 | 1 | 3.812 |
| s6_unmerged | off_s6304_unmerged | 2 | 2 | 0.9318 | 0.9011 | 1.783 | 0.3594 | 0.7109 | 21.76 | 28.38 | 0.7668 | 0.7773 | 0 | 1 | 3.809 |
| s6_unmerged | off_s6304_unmerged | 4 | 2 | 0.8598 | 0.6815 | 2.629 | 0.2812 | 1.055 | 17.39 | 28.6 | 0.6086 | 0.6054 | 0 | 1 | 3.816 |
| s6f | off_s6304 | 2 | 2 | 0.9096 | 0.8656 | 1.713 | 0.3711 | 0.7266 | 28.41 | 27.93 | 1.017 | 1.029 | 0 | 1 | 3.805 |
| s6f | off_s6304 | 4 | 2 | 0.8387 | 0.6408 | 2.493 | 0.2891 | 1.109 | 23.26 | 27.74 | 0.8386 | 0.8313 | 0 | 1 | 3.812 |
| s6f | off_s6305 | 2 | 2 | 0.9148 | 0.8798 | 1.75 | 0.3711 | 0.7148 | 28.87 | 27.58 | 1.047 | 1.064 | 0 | 1 | 3.805 |
| s6f | off_s6305 | 4 | 2 | 0.8433 | 0.6512 | 2.542 | 0.2852 | 1.098 | 23 | 27.89 | 0.8249 | 0.8305 | 0 | 1 | 3.812 |
| s6f | on_s6304 | 2 | 2 | 0.8785 | 0.8281 | 1.639 | 0.3789 | 0.75 | 28.04 | 27.65 | 1.014 | 1.029 | 0 | 1 | 3.805 |
| s6f | on_s6304 | 4 | 2 | 0.8571 | 0.694 | 2.696 | 0.2734 | 1.047 | 24.49 | 27.99 | 0.8741 | 0.8705 | 0 | 1 | 3.812 |
| s6f | on_s6305 | 2 | 2 | 0.8361 | 0.765 | 1.515 | 0.4023 | 0.7812 | 26.78 | 27.71 | 0.9671 | 0.9739 | 0 | 1 | 3.805 |
| s6f | on_s6305 | 4 | 2 | 0.8565 | 0.6827 | 2.681 | 0.2773 | 1.059 | 23.98 | 28.14 | 0.8526 | 0.8545 | 0 | 1 | 3.812 |
| s6f | original | 2 | 2 | 0.8667 | 0.8041 | 1.592 | 0.3906 | 0.7578 | 27.03 | 27.8 | 0.9718 | 0.9776 | 0 | 1 | 3.805 |
| s6f | original | 4 | 2 | 0.8657 | 0.7004 | 2.75 | 0.2695 | 1.043 | 24.72 | 27.92 | 0.8855 | 0.8873 | 0 | 1 | 3.812 |

Cost model (c, v_gamma from the per-round timers and the adjacent target-only step; alpha = accepted / examined):

| bench | draft | gamma | target_step_ms | c | v_gamma | alpha | S_hat | S_measured_decode | S_measured_end_to_end | break_even_alpha | break_even_exists | accept_sampling_ms_per_round | cache_rollback_ms_per_round |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s2 | original | 2 | 35.38 | 0.8545 | 1.016 | 0.84 | 0.9343 | 0.9364 | 0.9127 | 0.9052 | True | 0.5278 | 0.1176 |
| s2 | original | 4 | 35.35 | 0.842 | 0.9872 | 0.871 | 0.8876 | 0.8676 | 0.853 | 0.9309 | True | 0.5531 | 0.1836 |
| s6 | off_s6304 | 2 | 35.38 | 0.8369 | 0.9762 | 0.8712 | 0.9925 | 0.9888 | 0.965 | 0.8784 | True | 0.5135 | 0.09884 |
| s6 | off_s6304 | 4 | 35.07 | 0.8489 | 0.9976 | 0.8694 | 0.8772 | 0.8493 | 0.8344 | 0.9353 | True | 0.545 | 0.1806 |
| s6 | off_s6305 | 2 | 34.8 | 0.8471 | 0.9939 | 0.8922 | 1 | 0.9964 | 0.9754 | 0.8922 | True | 0.4978 | 0.08511 |
| s6 | off_s6305 | 4 | 35.02 | 0.8356 | 0.9777 | 0.8661 | 0.8863 | 0.8538 | 0.8386 | 0.9269 | True | 0.5327 | 0.1849 |
| s6 | on_s6304 | 2 | 35.09 | 0.8367 | 0.9768 | 0.8542 | 0.975 | 0.9654 | 0.9412 | 0.8784 | True | 0.5101 | 0.1052 |
| s6 | on_s6304 | 4 | 34.87 | 0.8445 | 1.001 | 0.871 | 0.8829 | 0.8684 | 0.8506 | 0.9336 | True | 0.5276 | 0.1734 |
| s6 | on_s6305 | 2 | 35.12 | 0.8399 | 0.986 | 0.8376 | 0.9525 | 0.9392 | 0.9207 | 0.8842 | True | 0.5135 | 0.1178 |
| s6 | on_s6305 | 4 | 34.87 | 0.84 | 0.9943 | 0.8298 | 0.8185 | 0.81 | 0.7979 | 0.9308 | True | 0.5309 | 0.2103 |
| s6 | original | 2 | 34.81 | 0.8396 | 1.005 | 0.84 | 0.9483 | 0.9504 | 0.927 | 0.8909 | True | 0.5075 | 0.1135 |
| s6 | original | 4 | 35.2 | 0.8372 | 0.9802 | 0.871 | 0.893 | 0.8729 | 0.8538 | 0.9279 | True | 0.5332 | 0.1815 |
| s6_unmerged | off_s6304 | 2 | 34.95 | 0.8321 | 0.9609 | 0.9318 | 1.067 | 1.067 | 1.049 | 0.8693 | True | 0.4827 | 0.05472 |
| s6_unmerged | off_s6304 | 4 | 34.83 | 0.8529 | 1 | 0.8598 | 0.8571 | 0.8532 | 0.8453 | 0.9374 | True | 0.5218 | 0.1638 |
| s6_unmerged | off_s6304_unmerged | 2 | 34.44 | 1.314 | 0.9841 | 0.9318 | 0.7754 | 0.7773 | 0.7662 |  | False | 0.4973 | 0.05506 |
| s6_unmerged | off_s6304_unmerged | 4 | 34.17 | 1.306 | 1.014 | 0.8598 | 0.6062 | 0.6054 | 0.6012 |  | False | 0.5311 | 0.1672 |
| s6f | off_s6304 | 2 | 34.91 | 0.8386 | 0.9866 | 0.9096 | 1.028 | 1.029 | 1.015 | 0.8834 | True | 0.49 | 0.06864 |
| s6f | off_s6304 | 4 | 35.22 | 0.8338 | 0.9769 | 0.8387 | 0.8411 | 0.8313 | 0.8236 | 0.9259 | True | 0.5385 | 0.1882 |
| s6f | off_s6305 | 2 | 35.44 | 0.8215 | 0.9793 | 0.9148 | 1.049 | 1.064 | 1.047 | 0.8683 | True | 0.4903 | 0.0631 |
| s6f | off_s6305 | 4 | 35.03 | 0.8423 | 0.9958 | 0.8433 | 0.8385 | 0.8305 | 0.8226 | 0.932 | True | 0.5467 | 0.1937 |
| s6f | on_s6304 | 2 | 35.35 | 0.8179 | 0.9425 | 0.8785 | 1.028 | 1.029 | 1.014 | 0.8521 | True | 0.493 | 0.08678 |
| s6f | on_s6304 | 4 | 34.89 | 0.8409 | 0.9987 | 0.8571 | 0.8622 | 0.8705 | 0.8618 | 0.9318 | True | 0.5375 | 0.1798 |
| s6f | on_s6305 | 2 | 35.25 | 0.8232 | 0.9689 | 0.8361 | 0.9693 | 0.9739 | 0.9615 | 0.8658 | True | 0.5047 | 0.1057 |
| s6f | on_s6305 | 4 | 34.71 | 0.8465 | 1.02 | 0.8565 | 0.8525 | 0.8545 | 0.8456 | 0.9367 | True | 0.5397 | 0.1738 |
| s6f | original | 2 | 35.04 | 0.8453 | 0.9953 | 0.8667 | 0.9747 | 0.9776 | 0.9673 | 0.8913 | True | 0.5192 | 0.1024 |
| s6f | original | 4 | 35 | 0.831 | 0.9844 | 0.8657 | 0.888 | 0.8873 | 0.8777 | 0.9255 | True | 0.5232 | 0.1621 |

Time decomposition, ms per output token (target-only: target forward listed under target_verification, sampling under acceptance_sampling):

| bench | draft | gamma | path | prefill | draft_proposal | target_verification | acceptance_sampling | cache_rollback | host | total_ms_per_token |
|---|---|---|---|---|---|---|---|---|---|---|
| s2 | original | 2 | speculative | 2.098 | 23.59 | 14.14 | 0.2131 | 0.04749 | 0.004332 | 40.09 |
| s2 | original | 2 | target_only (adjacent) | 1.014 | 0 | 35.38 | 0.1881 | 0 | 0.01109 | 36.59 |
| s2 | original | 4 | speculative | 2.058 | 31.44 | 9.321 | 0.1496 | 0.04966 | 0.00307 | 43.03 |
| s2 | original | 4 | target_only (adjacent) | 1.157 | 0 | 35.35 | 0.187 | 0 | 0.01127 | 36.7 |
| s6 | off_s6304 | 2 | speculative | 1.999 | 22.52 | 13.22 | 0.1983 | 0.03817 | 0.003958 | 37.98 |
| s6 | off_s6304 | 2 | target_only (adjacent) | 1.073 | 0 | 35.38 | 0.1858 | 0 | 0.01126 | 36.65 |
| s6 | off_s6304 | 4 | speculative | 1.954 | 31.77 | 9.536 | 0.1503 | 0.04982 | 0.00308 | 43.47 |
| s6 | off_s6304 | 4 | target_only (adjacent) | 1.01 | 0 | 35.07 | 0.1786 | 0 | 0.01103 | 36.27 |
| s6 | off_s6305 | 2 | speculative | 1.807 | 21.97 | 12.92 | 0.189 | 0.03231 | 0.003922 | 36.92 |
| s6 | off_s6305 | 2 | target_only (adjacent) | 1.026 | 0 | 34.8 | 0.1793 | 0 | 0.01088 | 36.01 |
| s6 | off_s6305 | 4 | speculative | 1.959 | 31.6 | 9.441 | 0.1487 | 0.0516 | 0.003074 | 43.2 |
| s6 | off_s6305 | 4 | target_only (adjacent) | 1.018 | 0 | 35.02 | 0.1817 | 0 | 0.01082 | 36.23 |
| s6 | on_s6304 | 2 | speculative | 2.032 | 22.86 | 13.43 | 0.2017 | 0.04158 | 0.004069 | 38.58 |
| s6 | on_s6304 | 2 | target_only (adjacent) | 1.027 | 0 | 35.09 | 0.1842 | 0 | 0.01116 | 36.31 |
| s6 | on_s6304 | 4 | speculative | 2.034 | 30.85 | 9.331 | 0.1438 | 0.04728 | 0.003152 | 42.41 |
| s6 | on_s6304 | 4 | target_only (adjacent) | 1.013 | 0 | 34.87 | 0.1823 | 0 | 0.01079 | 36.08 |
| s6 | on_s6305 | 2 | speculative | 1.845 | 23.48 | 13.86 | 0.2079 | 0.04769 | 0.004335 | 39.45 |
| s6 | on_s6305 | 2 | target_only (adjacent) | 1.006 | 0 | 35.12 | 0.1842 | 0 | 0.0111 | 36.32 |
| s6 | on_s6305 | 4 | speculative | 1.925 | 33.04 | 10.02 | 0.1569 | 0.06215 | 0.003339 | 45.21 |
| s6 | on_s6305 | 4 | target_only (adjacent) | 1.015 | 0 | 34.87 | 0.1782 | 0 | 0.01053 | 36.07 |
| s6 | original | 2 | speculative | 2.029 | 22.8 | 13.77 | 0.2049 | 0.04582 | 0.004125 | 38.85 |
| s6 | original | 2 | target_only (adjacent) | 1.021 | 0 | 34.81 | 0.1803 | 0 | 0.01116 | 36.02 |
| s6 | original | 4 | speculative | 2.102 | 31.13 | 9.215 | 0.1443 | 0.0491 | 0.002997 | 42.64 |
| s6 | original | 4 | target_only (adjacent) | 1.017 | 0 | 35.2 | 0.1827 | 0 | 0.0113 | 36.41 |
| s6_unmerged | off_s6304 | 2 | speculative | 1.14 | 20.68 | 12.07 | 0.1735 | 0.01966 | 0.003367 | 34.08 |
| s6_unmerged | off_s6304 | 2 | target_only (adjacent) | 0.6127 | 0 | 34.95 | 0.1823 | 0 | 0.01117 | 35.76 |
| s6_unmerged | off_s6304 | 4 | speculative | 1.133 | 31.33 | 9.527 | 0.1468 | 0.04607 | 0.003037 | 42.19 |
| s6_unmerged | off_s6304 | 4 | target_only (adjacent) | 0.6359 | 0 | 34.83 | 0.1838 | 0 | 0.01064 | 35.66 |
| s6_unmerged | off_s6304_unmerged | 2 | speculative | 1.448 | 32.16 | 12.18 | 0.1787 | 0.01979 | 0.003689 | 46 |
| s6_unmerged | off_s6304_unmerged | 2 | target_only (adjacent) | 0.6146 | 0 | 34.44 | 0.1726 | 0 | 0.01074 | 35.24 |
| s6_unmerged | off_s6304_unmerged | 4 | speculative | 1.42 | 47.07 | 9.47 | 0.1494 | 0.04701 | 0.003205 | 58.16 |
| s6_unmerged | off_s6304_unmerged | 4 | target_only (adjacent) | 0.6157 | 0 | 34.17 | 0.1731 | 0 | 0.01078 | 34.97 |
| s6f | off_s6304 | 2 | speculative | 1.16 | 21.27 | 12.65 | 0.1819 | 0.02547 | 0.003893 | 35.28 |
| s6f | off_s6304 | 2 | target_only (adjacent) | 0.7031 | 0 | 34.91 | 0.1855 | 0 | 0.01087 | 35.8 |
| s6f | off_s6304 | 4 | speculative | 1.161 | 32.58 | 9.812 | 0.1557 | 0.05439 | 0.002983 | 43.77 |
| s6f | off_s6304 | 4 | target_only (adjacent) | 0.629 | 0 | 35.22 | 0.184 | 0 | 0.01056 | 36.05 |
| s6f | off_s6305 | 2 | speculative | 1.149 | 20.81 | 12.47 | 0.1819 | 0.02341 | 0.00355 | 34.64 |
| s6f | off_s6305 | 2 | target_only (adjacent) | 0.6186 | 0 | 35.44 | 0.1922 | 0 | 0.01108 | 36.26 |
| s6f | off_s6305 | 4 | speculative | 1.183 | 32.39 | 9.811 | 0.1559 | 0.05524 | 0.003051 | 43.59 |
| s6f | off_s6305 | 4 | target_only (adjacent) | 0.6371 | 0 | 35.03 | 0.1828 | 0 | 0.01092 | 35.86 |
| s6f | on_s6304 | 2 | speculative | 1.143 | 21.69 | 12.63 | 0.1868 | 0.03288 | 0.003639 | 35.68 |
| s6f | on_s6304 | 2 | target_only (adjacent) | 0.622 | 0 | 35.35 | 0.1864 | 0 | 0.01046 | 36.17 |
| s6f | on_s6304 | 4 | speculative | 1.157 | 30.72 | 9.393 | 0.147 | 0.04916 | 0.00337 | 41.47 |
| s6f | on_s6304 | 4 | target_only (adjacent) | 0.6456 | 0 | 34.89 | 0.1867 | 0 | 0.01079 | 35.74 |
| s6f | on_s6305 | 2 | speculative | 1.142 | 22.67 | 13.48 | 0.2031 | 0.04252 | 0.003979 | 37.54 |
| s6f | on_s6305 | 2 | target_only (adjacent) | 0.6435 | 0 | 35.25 | 0.1866 | 0 | 0.01081 | 36.09 |
| s6f | on_s6305 | 4 | speculative | 1.184 | 31.1 | 9.545 | 0.1497 | 0.04821 | 0.002863 | 42.03 |
| s6f | on_s6305 | 4 | target_only (adjacent) | 0.6378 | 0 | 34.71 | 0.1849 | 0 | 0.01097 | 35.54 |
| s6f | original | 2 | speculative | 1.149 | 22.45 | 13.35 | 0.2028 | 0.04001 | 0.004476 | 37.19 |
| s6f | original | 2 | target_only (adjacent) | 0.7394 | 0 | 35.04 | 0.1849 | 0 | 0.01104 | 35.98 |
| s6f | original | 4 | speculative | 1.142 | 30.33 | 9.15 | 0.141 | 0.04368 | 0.002796 | 40.81 |
| s6f | original | 4 | target_only (adjacent) | 0.6205 | 0 | 35 | 0.1927 | 0 | 0.01069 | 35.82 |

Figures: `bench_time_decomposition.png`, `bench_measured_vs_projected.png`.

Paired bootstrap over prompts (500 resamples, 95 % percentile CI, repetitions averaged per prompt):

| comparison | estimate | ci_low | ci_high | n_prompts |
|---|---|---|---|---|
| off_s6304 g2: speedup (mean per-prompt tokens/s ratio) | 0.8709 | 0.764 | 0.9703 | 8 |
| off_s6304 g2: acceptance accepted/examined (per-prompt mean) | 0.9153 | 0.8629 | 0.9648 | 8 |
| off_s6304 g4: speedup (mean per-prompt tokens/s ratio) | 0.7767 | 0.636 | 0.8972 | 8 |
| off_s6304 g4: acceptance accepted/examined (per-prompt mean) | 0.92 | 0.8571 | 0.9692 | 8 |
| off_s6305 g2: speedup (mean per-prompt tokens/s ratio) | 0.889 | 0.7857 | 0.9853 | 8 |
| off_s6305 g2: acceptance accepted/examined (per-prompt mean) | 0.9315 | 0.8865 | 0.9699 | 8 |
| off_s6305 g4: speedup (mean per-prompt tokens/s ratio) | 0.7726 | 0.6493 | 0.8812 | 8 |
| off_s6305 g4: acceptance accepted/examined (per-prompt mean) | 0.9164 | 0.8664 | 0.967 | 8 |
| on_s6304 g2: speedup (mean per-prompt tokens/s ratio) | 0.8658 | 0.774 | 0.951 | 8 |
| on_s6304 g2: acceptance accepted/examined (per-prompt mean) | 0.9026 | 0.8462 | 0.9572 | 8 |
| on_s6304 g4: speedup (mean per-prompt tokens/s ratio) | 0.778 | 0.6446 | 0.8976 | 8 |
| on_s6304 g4: acceptance accepted/examined (per-prompt mean) | 0.919 | 0.8692 | 0.9674 | 8 |
| on_s6305 g2: speedup (mean per-prompt tokens/s ratio) | 0.8498 | 0.7593 | 0.932 | 8 |
| on_s6305 g2: acceptance accepted/examined (per-prompt mean) | 0.895 | 0.8401 | 0.9545 | 8 |
| on_s6305 g4: speedup (mean per-prompt tokens/s ratio) | 0.7507 | 0.6269 | 0.8625 | 8 |
| on_s6305 g4: acceptance accepted/examined (per-prompt mean) | 0.8961 | 0.8362 | 0.953 | 8 |
| original g2: speedup (mean per-prompt tokens/s ratio) | 0.8497 | 0.7633 | 0.929 | 8 |
| original g2: acceptance accepted/examined (per-prompt mean) | 0.8993 | 0.8433 | 0.9573 | 8 |
| original g4: speedup (mean per-prompt tokens/s ratio) | 0.7687 | 0.6319 | 0.8886 | 8 |
| original g4: acceptance accepted/examined (per-prompt mean) | 0.9117 | 0.8585 | 0.9612 | 8 |
| off_s6304 - original, g2: speedup | 0.0212 | -0.004542 | 0.05059 | 8 |
| off_s6304 - original, g2: acceptance | 0.01601 | -0.002277 | 0.03873 | 8 |
| off_s6305 - original, g2: speedup | 0.03934 | 0.01703 | 0.06187 | 8 |
| off_s6305 - original, g2: acceptance | 0.0322 | 0.005408 | 0.06213 | 8 |
| on_s6304 - original, g2: speedup | 0.01613 | -0.00474 | 0.03955 | 8 |
| on_s6304 - original, g2: acceptance | 0.003266 | -0.01763 | 0.02406 | 8 |
| on_s6305 - original, g2: speedup | 0.00011 | -0.01422 | 0.01558 | 8 |
| on_s6305 - original, g2: acceptance | -0.004347 | -0.0248 | 0.01465 | 8 |
| off (seed mean) - original, g2: speedup | 0.03027 | 0.006264 | 0.05401 | 8 |
| off (seed mean) - original, g2: acceptance | 0.02411 | 0.003173 | 0.04727 | 8 |
| on (seed mean) - original, g2: speedup | 0.008121 | -0.004264 | 0.02253 | 8 |
| on (seed mean) - original, g2: acceptance | -0.0005409 | -0.01905 | 0.01713 | 8 |
| on - off (seed means), g2: speedup | -0.02215 | -0.04414 | 0.000707 | 8 |
| on - off (seed means), g2: acceptance | -0.02465 | -0.04216 | -0.009068 | 8 |
| off_s6304 - original, g4: speedup | 0.008026 | -0.03981 | 0.04484 | 8 |
| off_s6304 - original, g4: acceptance | 0.008237 | -0.0202 | 0.03036 | 8 |
| off_s6305 - original, g4: speedup | 0.003871 | -0.02877 | 0.03805 | 8 |
| off_s6305 - original, g4: acceptance | 0.004686 | -0.01221 | 0.02243 | 8 |
| on_s6304 - original, g4: speedup | 0.009324 | -0.02806 | 0.04657 | 8 |
| on_s6304 - original, g4: acceptance | 0.007253 | -0.01663 | 0.03257 | 8 |
| on_s6305 - original, g4: speedup | -0.01797 | -0.07532 | 0.03195 | 8 |
| on_s6305 - original, g4: acceptance | -0.01564 | -0.0476 | 0.009898 | 8 |
| off (seed mean) - original, g4: speedup | 0.005949 | -0.03145 | 0.03622 | 8 |
| off (seed mean) - original, g4: acceptance | 0.006462 | -0.01445 | 0.02465 | 8 |
| on (seed mean) - original, g4: speedup | -0.004325 | -0.05111 | 0.03705 | 8 |
| on (seed mean) - original, g4: acceptance | -0.004193 | -0.03008 | 0.01945 | 8 |
| on - off (seed means), g4: speedup | -0.01027 | -0.05451 | 0.02682 | 8 |
| on - off (seed means), g4: acceptance | -0.01065 | -0.03735 | 0.009116 | 8 |

By workload:

| draft | gamma | domain | prompts | acc_per_examined | mean_accepted_per_verification | target_passes_per_token | mean_prompt_speedup | eos_frac_spec | mean_tokens_spec |
|---|---|---|---|---|---|---|---|---|---|
| off_s6304 | 2 | familiar | 2 | 0.8269 | 1.536 | 0.4179 | 0.76 | 1 | 16.75 |
| off_s6304 | 2 | math | 4 | 0.8733 | 1.642 | 0.3809 | 0.9913 | 0 | 64 |
| off_s6304 | 2 | shifted | 2 | 1 | 2 | 0.4286 | 0.7409 | 1 | 3.5 |
| off_s6304 | 4 | familiar | 2 | 0.7808 | 2.036 | 0.3494 | 0.6115 | 0.75 | 20.75 |
| off_s6304 | 4 | math | 4 | 0.8808 | 2.813 | 0.2637 | 0.8992 | 0 | 64 |
| off_s6304 | 4 | shifted | 2 | 1 | 3 | 0.2857 | 0.6971 | 1 | 3.5 |
| off_s6305 | 2 | familiar | 2 | 0.8247 | 1.509 | 0.4077 | 0.7893 | 0.75 | 32.5 |
| off_s6305 | 2 | math | 4 | 0.907 | 1.731 | 0.3711 | 1.012 | 0 | 64 |
| off_s6305 | 2 | shifted | 2 | 1 | 2 | 0.4286 | 0.7438 | 1 | 3.5 |
| off_s6305 | 4 | familiar | 2 | 0.8358 | 2.333 | 0.3158 | 0.6324 | 1 | 19 |
| off_s6305 | 4 | math | 4 | 0.8671 | 2.696 | 0.2734 | 0.8666 | 0 | 64 |
| off_s6305 | 4 | shifted | 2 | 1 | 3 | 0.2857 | 0.7248 | 1 | 3.5 |
| on_s6304 | 2 | familiar | 2 | 0.7818 | 1.344 | 0.4507 | 0.753 | 1 | 17.75 |
| on_s6304 | 2 | math | 4 | 0.8603 | 1.602 | 0.3867 | 0.9664 | 0 | 64 |
| on_s6304 | 2 | shifted | 2 | 1 | 2 | 0.4286 | 0.7776 | 1 | 3.5 |
| on_s6304 | 4 | familiar | 2 | 0.8679 | 2.556 | 0.2951 | 0.6324 | 1 | 15.25 |
| on_s6304 | 4 | math | 4 | 0.8677 | 2.77 | 0.2695 | 0.8803 | 0 | 64 |
| on_s6304 | 4 | shifted | 2 | 1 | 3 | 0.2857 | 0.7192 | 1 | 3.5 |
| on_s6305 | 2 | familiar | 2 | 0.8022 | 1.431 | 0.4215 | 0.7659 | 1 | 30.25 |
| on_s6305 | 2 | math | 4 | 0.8411 | 1.52 | 0.4004 | 0.9484 | 0 | 64 |
| on_s6305 | 2 | shifted | 2 | 1 | 2 | 0.4286 | 0.7365 | 1 | 3.5 |
| on_s6305 | 4 | familiar | 2 | 0.7838 | 2.148 | 0.3373 | 0.6224 | 0.75 | 20.75 |
| on_s6305 | 4 | math | 4 | 0.833 | 2.51 | 0.2891 | 0.8299 | 0 | 64 |
| on_s6305 | 4 | shifted | 2 | 1 | 3 | 0.2857 | 0.7207 | 1 | 3.5 |
| original | 2 | familiar | 2 | 0.8261 | 1.462 | 0.4262 | 0.7483 | 1 | 15.25 |
| original | 2 | math | 4 | 0.8365 | 1.543 | 0.4004 | 0.9544 | 0 | 64 |
| original | 2 | shifted | 2 | 1 | 2 | 0.4286 | 0.7417 | 1 | 3.5 |
| original | 4 | familiar | 2 | 0.8269 | 2.263 | 0.3276 | 0.5596 | 1 | 14.5 |
| original | 4 | math | 4 | 0.8727 | 2.835 | 0.2637 | 0.8979 | 0 | 64 |
| original | 4 | shifted | 2 | 1 | 3 | 0.2857 | 0.7194 | 1 | 3.5 |

By actual output length (speculative run):

| draft | gamma | len_bin | rows | acc_per_examined | target_passes_per_token | mean_prompt_speedup |
|---|---|---|---|---|---|---|
| off_s6304 | 2 | 1-8 | 6 | 1 | 0.4444 | 0.6994 |
| off_s6304 | 2 | 9-32 | 1 | 0.8571 | 0.4138 | 0.9181 |
| off_s6304 | 2 | 33-64 | 9 | 0.8667 | 0.3828 | 0.9799 |
| off_s6304 | 4 | 1-8 | 6 | 1 | 0.3333 | 0.6314 |
| off_s6304 | 4 | 9-32 | 1 | 0.9231 | 0.2667 | 0.7988 |
| off_s6304 | 4 | 33-64 | 9 | 0.8636 | 0.2743 | 0.8711 |
| off_s6305 | 2 | 1-8 | 6 | 1 | 0.4444 | 0.7181 |
| off_s6305 | 2 | 9-32 | 0 |  |  |  |
| off_s6305 | 2 | 33-64 | 10 | 0.8884 | 0.3777 | 0.9916 |
| off_s6305 | 4 | 1-8 | 6 | 1 | 0.3333 | 0.6438 |
| off_s6305 | 4 | 9-32 | 1 | 0.9231 | 0.2667 | 0.8162 |
| off_s6305 | 4 | 33-64 | 9 | 0.8601 | 0.2777 | 0.8536 |
| on_s6304 | 2 | 1-8 | 6 | 1 | 0.4444 | 0.7323 |
| on_s6304 | 2 | 9-32 | 1 | 0.8571 | 0.4138 | 0.8984 |
| on_s6304 | 2 | 33-64 | 9 | 0.8481 | 0.3927 | 0.9512 |
| on_s6304 | 4 | 1-8 | 6 | 1 | 0.3333 | 0.639 |
| on_s6304 | 4 | 9-32 | 1 | 0.9231 | 0.2667 | 0.792 |
| on_s6304 | 4 | 33-64 | 9 | 0.8651 | 0.2708 | 0.8692 |
| on_s6305 | 2 | 1-8 | 6 | 1 | 0.4444 | 0.7088 |
| on_s6305 | 2 | 9-32 | 0 |  |  |  |
| on_s6305 | 2 | 33-64 | 10 | 0.8319 | 0.4038 | 0.9344 |
| on_s6305 | 4 | 1-8 | 6 | 1 | 0.3333 | 0.6411 |
| on_s6305 | 4 | 9-32 | 1 | 0.9231 | 0.2667 | 0.8199 |
| on_s6305 | 4 | 33-64 | 9 | 0.8219 | 0.2951 | 0.8161 |
| original | 2 | 1-8 | 6 | 1 | 0.4444 | 0.715 |
| original | 2 | 9-32 | 1 | 0.8889 | 0.4167 | 0.8282 |
| original | 2 | 33-64 | 9 | 0.8325 | 0.4022 | 0.9419 |
| original | 4 | 1-8 | 6 | 1 | 0.3333 | 0.6265 |
| original | 4 | 9-32 | 1 | 0.7692 | 0.3571 | 0.5938 |
| original | 4 | 33-64 | 9 | 0.8694 | 0.2663 | 0.883 |

Expected acceptance (1 - TV on the teacher bank, positions 1-64) vs measured accepted/examined on the speculative trajectories:

| draft | gamma | domain | measured_acc_per_examined | expected_acc_teacher_bank_pos1_64 |
|---|---|---|---|---|
| off_s6304 | 2 | familiar | 0.8269 | 0.856 |
| off_s6304 | 2 | math | 0.8733 | 0.8563 |
| off_s6304 | 2 | shifted | 1 | 0.9881 |
| off_s6304 | 4 | familiar | 0.7808 | 0.856 |
| off_s6304 | 4 | math | 0.8808 | 0.8563 |
| off_s6304 | 4 | shifted | 1 | 0.9881 |
| off_s6305 | 2 | familiar | 0.8247 | 0.849 |
| off_s6305 | 2 | math | 0.907 | 0.8545 |
| off_s6305 | 2 | shifted | 1 | 0.9848 |
| off_s6305 | 4 | familiar | 0.8358 | 0.849 |
| off_s6305 | 4 | math | 0.8671 | 0.8545 |
| off_s6305 | 4 | shifted | 1 | 0.9848 |
| on_s6304 | 2 | familiar | 0.7818 | 0.8438 |
| on_s6304 | 2 | math | 0.8603 | 0.8522 |
| on_s6304 | 2 | shifted | 1 | 0.9819 |
| on_s6304 | 4 | familiar | 0.8679 | 0.8438 |
| on_s6304 | 4 | math | 0.8677 | 0.8522 |
| on_s6304 | 4 | shifted | 1 | 0.9819 |
| on_s6305 | 2 | familiar | 0.8022 | 0.8383 |
| on_s6305 | 2 | math | 0.8411 | 0.8407 |
| on_s6305 | 2 | shifted | 1 | 0.9799 |
| on_s6305 | 4 | familiar | 0.7838 | 0.8383 |
| on_s6305 | 4 | math | 0.833 | 0.8407 |
| on_s6305 | 4 | shifted | 1 | 0.9799 |
| original | 2 | familiar | 0.8261 | 0.8506 |
| original | 2 | math | 0.8365 | 0.8602 |
| original | 2 | shifted | 1 | 0.9868 |
| original | 4 | familiar | 0.8269 | 0.8506 |
| original | 4 | math | 0.8727 | 0.8602 |
| original | 4 | shifted | 1 | 0.9868 |

Figure: `expected_vs_measured_acceptance.png`.

Isolated per-call costs (median, synchronised; verify_k = one pass over k new tokens; *_rel = relative to the target's single-token step at the same prompt length):

| model | prompt_len | prefill_s | decode_step_s | first_call_s | verify_1_s | verify_2_s | verify_3_s | verify_4_s | verify_5_s | reps | steps | v_tokens1_rel | v_tokens2_rel | v_tokens3_rel | v_tokens4_rel | v_tokens5_rel | c_rel_to_target_step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| target | 64 | 0.0381 | 0.03344 | 0.04285 | 0.03374 | 0.03331 | 0.03235 | 0.03272 | 0.03295 | 2 | 8 | 1.009 | 0.9964 | 0.9677 | 0.9785 | 0.9854 | 1 |
| target | 512 | 0.09863 | 0.03436 | 0.04285 | 0.03422 | 0.03284 | 0.04346 | 0.04154 | 0.03246 | 2 | 8 | 0.9961 | 0.9557 | 1.265 | 1.209 | 0.9446 | 1 |
| original | 64 | 0.03228 | 0.02827 | 0.03335 | 0.02902 | 0.02691 | 0.02779 | 0.02698 | 0.02806 | 2 | 8 | 0.868 | 0.8048 | 0.8311 | 0.807 | 0.8393 | 0.8455 |
| original | 512 | 0.04224 | 0.0282 | 0.03335 | 0.02876 | 0.02711 | 0.02718 | 0.02745 | 0.02663 | 2 | 8 | 0.8372 | 0.7892 | 0.791 | 0.799 | 0.775 | 0.8207 |
| off_s6304_unmerged | 64 | 0.05017 | 0.04551 | 0.05005 | 0.04637 | 0.04538 | 0.0447 | 0.04406 | 0.04363 | 2 | 8 | 1.387 | 1.357 | 1.337 | 1.318 | 1.305 | 1.361 |
| off_s6304_unmerged | 512 | 0.05222 | 0.04543 | 0.05005 | 0.04563 | 0.04382 | 0.04472 | 0.04363 | 0.04378 | 2 | 8 | 1.328 | 1.275 | 1.301 | 1.27 | 1.274 | 1.322 |
| off_s6304_merged | 64 | 0.03487 | 0.02963 | 0.03396 | 0.02926 | 0.02796 | 0.02843 | 0.02916 | 0.0295 | 2 | 8 | 0.8752 | 0.8361 | 0.8501 | 0.8721 | 0.8822 | 0.8863 |
| off_s6304_merged | 512 | 0.04326 | 0.02903 | 0.03396 | 0.02969 | 0.02705 | 0.02898 | 0.02784 | 0.02686 | 2 | 8 | 0.8641 | 0.7873 | 0.8434 | 0.8103 | 0.7818 | 0.8448 |

## Step 7 - standalone accuracy (each model on its own, T = 1, caps 512 math / 32 short)

Accuracy pooled over repetitions; math = last \boxed{} / last number vs the GSM8K answer; short form = exact match after stripping whitespace, quotes and one trailing period; format_compliant = output is exactly one month name / integer / two-letter code.

| model | domain | n | accuracy | truncated | unextractable | format_compliant | contains_answer | mean_tokens |
|---|---|---|---|---|---|---|---|---|
| target | familiar | 2 | 0.5 | 0.5 | 0 | 0.5 | 1 | 17 |
| target | math | 4 | 0.5 | 0 | 0 |  |  | 290.5 |
| target | shifted | 2 | 1 | 0 | 0 | 1 | 1 | 3.5 |
| original | familiar | 2 | 0.5 | 0.5 | 0 | 0.5 | 1 | 17 |
| original | math | 4 | 0.25 | 0.25 | 0 |  |  | 344 |
| original | shifted | 2 | 1 | 0 | 0 | 1 | 1 | 3.5 |
| off_s6304 | familiar | 2 | 0.5 | 0.5 | 0 | 0.5 | 0.5 | 17 |
| off_s6304 | math | 4 | 0 | 0 | 0 |  |  | 303.5 |
| off_s6304 | shifted | 2 | 1 | 0 | 0 | 1 | 1 | 3.5 |
| off_s6305 | familiar | 2 | 0.5 | 0.5 | 0 | 0.5 | 1 | 17 |
| off_s6305 | math | 4 | 0 | 0 | 0 |  |  | 302 |
| off_s6305 | shifted | 2 | 1 | 0 | 0 | 1 | 1 | 3.5 |
| on_s6304 | familiar | 2 | 0.5 | 0.5 | 0 | 0.5 | 1 | 17 |
| on_s6304 | math | 4 | 0 | 0.5 | 0 |  |  | 446.2 |
| on_s6304 | shifted | 2 | 1 | 0 | 0 | 1 | 1 | 3.5 |
| on_s6305 | familiar | 2 | 0.5 | 0.5 | 0 | 0.5 | 0.5 | 17 |
| on_s6305 | math | 4 | 0 | 0 | 0 |  |  | 324.2 |
| on_s6305 | shifted | 2 | 1 | 0 | 0 | 1 | 1 | 3.5 |

Paired bootstrap of accuracy differences (per prompt, repetitions averaged):

| comparison | estimate | ci_low | ci_high | n_prompts |
|---|---|---|---|---|
| off_s6304 - original (all 120) | -0.125 | -0.375 | 0 | 8 |
| off_s6305 - original (all 120) | -0.125 | -0.375 | 0 | 8 |
| on_s6304 - original (all 120) | -0.125 | -0.375 | 0 | 8 |
| on_s6305 - original (all 120) | -0.125 | -0.375 | 0 | 8 |
| target - original (all 120) | 0.125 | 0 | 0.375 | 8 |
| off_s6304 - original (math) | -0.25 | -0.75 | 0 | 4 |
| off_s6304 - original (familiar) | 0 | 0 | 0 | 2 |
| off_s6304 - original (shifted) | 0 | 0 | 0 | 2 |
| off_s6305 - original (math) | -0.25 | -0.75 | 0 | 4 |
| off_s6305 - original (familiar) | 0 | 0 | 0 | 2 |
| off_s6305 - original (shifted) | 0 | 0 | 0 | 2 |
| on_s6304 - original (math) | -0.25 | -0.75 | 0 | 4 |
| on_s6304 - original (familiar) | 0 | 0 | 0 | 2 |
| on_s6304 - original (shifted) | 0 | 0 | 0 | 2 |
| on_s6305 - original (math) | -0.25 | -0.75 | 0 | 4 |
| on_s6305 - original (familiar) | 0 | 0 | 0 | 2 |
| on_s6305 - original (shifted) | 0 | 0 | 0 | 2 |

## Step 7 - deployment break-even including distillation and merge cost

Per request = one EOS-aware 64-token-cap generation of the Step 6 benchmark (mean over the 120 prompts, repetitions averaged); NaN = no saving (never breaks even). Distillation cost counted on one T4.

| run | gamma | upfront_s (train + teacher pool + rollouts + merge) | saving_per_request_vs_target_only_s | saving_per_request_vs_original_draft_s | requests_to_break_even_vs_target_only | requests_to_break_even_vs_original_draft | original_draft_saving_vs_target_only_s |
|---|---|---|---|---|---|---|---|
| off_s6304 | 2 | 16.22 | 0.03551 | 0.01775 | 456.7 | 913.7 | -0.007229 |
| off_s6305 | 2 | 16.09 | -0.09575 | -0.08826 |  |  | -0.007229 |
| on_s6304 | 2 | 52.04 | -0.009717 | -0.01391 |  |  | -0.007229 |
| on_s6305 | 2 | 47.52 | -0.165 | -0.1698 |  |  | -0.007229 |
| off_s6304 | 4 | 16.22 | -0.2264 | -0.09797 |  |  | -0.1229 |
| off_s6305 | 4 | 16.09 | -0.1989 | -0.06894 |  |  | -0.1229 |
| on_s6304 | 4 | 52.04 | -0.1355 | 0.0004774 |  | 1.09e+05 | -0.1229 |
| on_s6305 | 4 | 47.52 | -0.3003 | -0.1642 |  |  | -0.1229 |

## Representative matched-prompt continuations

Selection rule: first GSM8K, first familiar and first shifted test prompt (manifest order); Step 6 repetition 0, gamma 4: the adjacent target-only output paired with the original draft, and the speculative outputs with the original, off_s6304 and on_s6304 drafts; standalone repetition 0 outputs of the target, original, off_s6304 and on_s6304; plus the first test prompt (manifest order) whose standalone correctness differs between original and on_s6304.

| prompt_id | domain | source | text |
|---|---|---|---|
| GSM8K-0000 | math | target-only (adjacent to original g4) | To determine how much Janet makes every day at the farmers' market, we need to follow these steps:\n\n1. **Calculate the daily production of eggs:**\n   Janet's ducks lay 16 eggs per day.\n\n2. **Calculate the number of eggs Janet eats for breakfast:**\n   Janet eats 3 eggs |
| GSM8K-0000 | math | speculative original g4 (acc 0.84, 64 tok) | To determine how much Janet makes every day at the farmers' market from selling duck eggs, we need to follow these steps:\n\n1. **Determine the total number of eggs laid by Janes' ducks in one day:**\n   \[\n   \text{Total eggs per day} = 16\n   |
| GSM8K-0000 | math | speculative off_s6304 g4 (acc 0.91, 64 tok) | To determine how much Janet makes every day at the farmers' market from selling duck eggs, we need to follow these steps:\n\n1. **Determine the number of eggs laid per day:**\n   - Janet's ducks lay 16 eggs per day.\n\n2. **Calculate the number of eggs Janet eats for breakfast |
| GSM8K-0000 | math | speculative on_s6304 g4 (acc 0.89, 64 tok) | To determine how much Janet makes every day at the farmers' market from selling duck eggs, we need to follow these steps:\n\n1. Calculate the number of eggs laid by the ducks in a day.\n2. Calculate the number of eggs contributed by the salads (which is the number of eggs Janet eats for breakfast).\n3 |
| GSM8K-0000 | math | standalone target (correct=True, 266 tok) | To determine how much Janet makes every day at the farmers' market, we need to follow these steps:\n\n1. Calculate the total number of eggs laid by Janet's ducks each day.\n2. Determine the number of eggs eaten and the number of eggs used to bake muffins.\n3. Calculate the number of eggs left for sale a |
| GSM8K-0000 | math | standalone original (correct=True, 210 tok) | To determine how much Janet makes at the farmers' market every day, we need to account for her breakfast consumption, baking expenses, and selling the remaining eggs each day. Let's break it down step by step.\n\nFirst, we know that Janet's ducks lay 16 eggs per day. She eats 3 eggs for breakfast. So, |
| GSM8K-0000 | math | standalone off_s6304 (correct=False, 299 tok) | To determine how much Janet makes at the farmers' market each day, we need to account for her expenses for the eggs and her revenue from selling the eggs when she finds buyers.\n\nFirst, let's calculate the number of eggs the ducks lay in a day. Since the problem does not specify the number of ducks a |
| GSM8K-0000 | math | standalone on_s6304 (correct=False, 512 tok) | To determine how much Janet makes at the farmers' market each day, we need to consider the contributions from both her daily egg sales and her daily maintenance and baking expenses.\n\nHere's the breakdown:\n\n1. Daily egg consumption:\n- She eats 16 eggs per day\n- Hence, the remaining daily egg supply i |
| SHORT-familiar-0000 | familiar | target-only (adjacent to original g4) | May<\|im_end\|> |
| SHORT-familiar-0000 | familiar | speculative original g4 (acc 1.00, 2 tok) | May<\|im_end\|> |
| SHORT-familiar-0000 | familiar | speculative off_s6304 g4 (acc 1.00, 2 tok) | May<\|im_end\|> |
| SHORT-familiar-0000 | familiar | speculative on_s6304 g4 (acc 1.00, 2 tok) | May<\|im_end\|> |
| SHORT-familiar-0000 | familiar | standalone target (correct=True, 2 tok) | May |
| SHORT-familiar-0000 | familiar | standalone original (correct=True, 2 tok) | May |
| SHORT-familiar-0000 | familiar | standalone off_s6304 (correct=True, 2 tok) | May |
| SHORT-familiar-0000 | familiar | standalone on_s6304 (correct=True, 2 tok) | May |
| SHORT-shifted-0000 | shifted | target-only (adjacent to original g4) | October<\|im_end\|> |
| SHORT-shifted-0000 | shifted | speculative original g4 (acc 1.00, 2 tok) | October<\|im_end\|> |
| SHORT-shifted-0000 | shifted | speculative off_s6304 g4 (acc 1.00, 2 tok) | October<\|im_end\|> |
| SHORT-shifted-0000 | shifted | speculative on_s6304 g4 (acc 1.00, 2 tok) | October<\|im_end\|> |
| SHORT-shifted-0000 | shifted | standalone target (correct=True, 2 tok) | October |
| SHORT-shifted-0000 | shifted | standalone original (correct=True, 2 tok) | October |
| SHORT-shifted-0000 | shifted | standalone off_s6304 (correct=True, 2 tok) | October |
| SHORT-shifted-0000 | shifted | standalone on_s6304 (correct=True, 2 tok) | October |
| GSM8K-0000 | math | standalone original (correct=True; gold 18) | To determine how much Janet makes at the farmers' market every day, we need to account for her breakfast consumption, baking expenses, and selling the remaining eggs each day. Let's break it down step by step.\n\nFirst, we know that Janet's ducks lay 16 eggs per day. She eats 3 eggs for breakfast. So, |
| GSM8K-0000 | math | standalone on_s6304 (correct=False; gold 18) | To determine how much Janet makes at the farmers' market each day, we need to consider the contributions from both her daily egg sales and her daily maintenance and baking expenses.\n\nHere's the breakdown:\n\n1. Daily egg consumption:\n- She eats 16 eggs per day\n- Hence, the remaining daily egg supply i |

(texts cut at 300 characters here; full texts in `summary/qualitative.csv`)

