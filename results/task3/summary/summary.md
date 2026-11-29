# Task 3 summary (task3)

All numbers below are computed by `python -m pa4.task3.aggregate` from the files under `results/task3/`; CSVs next to this file hold the complete tables.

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
| off_s6304 | 157 | 0 | 847 | 182.2 | 14.68 | 0.2242 | 2 | 154 | 145.3 | 0 | 38.71 | 152.3 | 1.05 | 0.01814 | 337.3 | 6.043 | 0.1101 | 0.1123 |
| off_s6305 | 157 | 0 | 832 | 183.8 | 15 | 0.2195 | 2 | 153 | 144.7 | 0 | 38.12 | 147.4 | 1.018 | 0.02244 | 331.3 | 5.93 | 0.1162 | 0.09569 |
| on_s6304 | 157 | 1 | 824 | 182.5 | 15.2 | 0.1758 | 2 | 156 | 0 | 1960 | 40.86 | 146.1 | 1.212 | 0.02392 | 2148 | 5.132 | 0.1819 | 0.2122 |
| on_s6305 | 157 | 1 | 827 | 181.8 | 15.12 | 0.1636 | 2 | 155 | 0 | 1952 | 40.86 | 144.9 | 1.113 | 0.0183 | 2139 | 4.991 | 0.1445 | 0.1332 |

Training-seed variation (final 10 updates):

| method | kl_last10_mean | kl_last10_abs_seed_diff | train_total_s_mean | train_total_s_abs_seed_diff |
|---|---|---|---|---|
| off | 0.104 | 0.01658 | 334.3 | 6.064 |
| on | 0.1727 | 0.07898 | 2143 | 8.854 |

Parameter counts (tied embeddings counted once):

| model | parameters | fraction_of_draft |
|---|---|---|
| target Qwen2.5-1.5B-Instruct | 1543714304 | 3.125 |
| draft Qwen2.5-0.5B-Instruct | 494032768 | 1 |
| LoRA adapter (r 8, q/k/v/o) | 1081344 | 0.002189 |

Merged vs unmerged (PEFT wrapper, FP32 adapters) logits on the same 8 training prompts:

| run | max_abs_logit_diff | mean_kl | max_kl | argmax_agreement | max_abs_logit_diff_autocast | kl_merged_vs_original | positions | merge_s | checkpoint_mb |
|---|---|---|---|---|---|---|---|---|---|
| off_s6304 | 0.2891 | 3.575e-05 | 0.0009092 | 0.9966 | 0.3066 | 0.1775 | 590 | 0.01814 | 942.3 |
| off_s6305 | 0.5156 | 6.23e-05 | 0.002345 | 0.9949 | 0.4297 | 0.1459 | 590 | 0.02244 | 942.3 |
| on_s6304 | 0.2812 | 3.103e-05 | 0.0004116 | 0.9966 | 0.1562 | 0.1922 | 590 | 0.02392 | 942.3 |
| on_s6305 | 0.4121 | 4.49e-05 | 0.002607 | 0.9983 | 0.4141 | 0.1882 | 590 | 0.0183 | 942.3 |

Figure: `distill_curves.png` (off-policy orange, on-policy green; seed 6305 dashed).

## Step 5 - distribution comparison on common prefixes

Token-weighted means over the same saved prefixes (every draft on every bank; teacher = target distribution, full vocabulary, T = 1). Expected one-token acceptance = 1 - TV.

**exp_acc**

| bank | original | off_s6304 | off_s6305 | on_s6304 | on_s6305 |
|---|---|---|---|---|---|
| teacher | 0.8832 | 0.8876 | 0.8877 | 0.8807 | 0.8838 |
| exact_spec_original_gamma4 | 0.881 | 0.8868 | 0.8879 | 0.8798 | 0.8832 |
| original_draft | 0.8758 | 0.8801 | 0.8799 | 0.8753 | 0.8778 |
| own_off_s6304 | 0.8562 | 0.8624 | 0.8616 | 0.8558 | 0.8592 |
| own_off_s6305 | 0.853 | 0.8618 | 0.8602 | 0.8549 | 0.8582 |
| own_on_s6304 | 0.8382 | 0.8455 | 0.8439 | 0.8389 | 0.8419 |
| own_on_s6305 | 0.8555 | 0.8652 | 0.8644 | 0.8589 | 0.8628 |

**fkl**

| bank | original | off_s6304 | off_s6305 | on_s6304 | on_s6305 |
|---|---|---|---|---|---|
| teacher | 0.1799 | 0.1584 | 0.1573 | 0.1561 | 0.1571 |
| exact_spec_original_gamma4 | 0.1812 | 0.1553 | 0.1526 | 0.1558 | 0.1549 |
| original_draft | 0.2077 | 0.1773 | 0.1811 | 0.1696 | 0.1723 |
| own_off_s6304 | 0.2452 | 0.2096 | 0.2091 | 0.1975 | 0.2042 |
| own_off_s6305 | 0.2479 | 0.2095 | 0.212 | 0.2008 | 0.2051 |
| own_on_s6304 | 0.2686 | 0.2276 | 0.2333 | 0.2183 | 0.2202 |
| own_on_s6305 | 0.2313 | 0.1908 | 0.1923 | 0.1851 | 0.1855 |

**rkl**

| bank | original | off_s6304 | off_s6305 | on_s6304 | on_s6305 |
|---|---|---|---|---|---|
| teacher | 0.2125 | 0.2059 | 0.2059 | 0.238 | 0.2258 |
| exact_spec_original_gamma4 | 0.2109 | 0.1985 | 0.1978 | 0.2297 | 0.2142 |
| original_draft | 0.2168 | 0.2158 | 0.2154 | 0.2384 | 0.223 |
| own_off_s6304 | 0.2417 | 0.2292 | 0.2318 | 0.2571 | 0.243 |
| own_off_s6305 | 0.2461 | 0.2288 | 0.2344 | 0.2594 | 0.2438 |
| own_on_s6304 | 0.2717 | 0.2605 | 0.2651 | 0.2874 | 0.2746 |
| own_on_s6305 | 0.2404 | 0.2197 | 0.2219 | 0.2463 | 0.2313 |

**greedy_agree**

| bank | original | off_s6304 | off_s6305 | on_s6304 | on_s6305 |
|---|---|---|---|---|---|
| teacher | 0.8895 | 0.8965 | 0.8947 | 0.8982 | 0.8985 |
| exact_spec_original_gamma4 | 0.8831 | 0.8958 | 0.896 | 0.8944 | 0.8919 |
| original_draft | 0.8838 | 0.8915 | 0.8869 | 0.8946 | 0.8921 |
| own_off_s6304 | 0.8575 | 0.8688 | 0.8691 | 0.8703 | 0.8733 |
| own_off_s6305 | 0.8487 | 0.8683 | 0.8628 | 0.8645 | 0.8677 |
| own_on_s6304 | 0.8421 | 0.852 | 0.8489 | 0.8546 | 0.8546 |
| own_on_s6305 | 0.8486 | 0.8672 | 0.8678 | 0.8627 | 0.8661 |

Training-seed dispersion:

| bank | method | exp_acc_mean | exp_acc_abs_seed_diff | fkl_mean | fkl_abs_seed_diff |
|---|---|---|---|---|---|
| teacher | off | 0.8876 | 0.0001167 | 0.1578 | 0.001123 |
| teacher | on | 0.8823 | 0.003079 | 0.1566 | 0.0009913 |
| exact_spec_original_gamma4 | off | 0.8874 | 0.00118 | 0.1539 | 0.002733 |
| exact_spec_original_gamma4 | on | 0.8815 | 0.003435 | 0.1554 | 0.0008237 |
| original_draft | off | 0.88 | 0.0001827 | 0.1792 | 0.003823 |
| original_draft | on | 0.8766 | 0.002495 | 0.1709 | 0.00268 |
| own_off_s6304 | off | 0.862 | 0.0007307 | 0.2093 | 0.0004208 |
| own_off_s6304 | on | 0.8575 | 0.003409 | 0.2009 | 0.00671 |
| own_off_s6305 | off | 0.861 | 0.001632 | 0.2107 | 0.002401 |
| own_off_s6305 | on | 0.8565 | 0.003234 | 0.2029 | 0.004343 |
| own_on_s6304 | off | 0.8447 | 0.001605 | 0.2305 | 0.005726 |
| own_on_s6304 | on | 0.8404 | 0.002962 | 0.2192 | 0.00194 |
| own_on_s6305 | off | 0.8648 | 0.0007966 | 0.1915 | 0.001546 |
| own_on_s6305 | on | 0.8609 | 0.003902 | 0.1853 | 0.0003608 |

Expected acceptance on the teacher bank by workload and response position:

| domain | span | off_s6304 | off_s6305 | on_s6304 | on_s6305 | original |
|---|---|---|---|---|---|---|
| familiar | short_1-64 | 0.8947 | 0.8939 | 0.887 | 0.8904 | 0.8301 |
| math | long_65-192 | 0.922 | 0.9214 | 0.9139 | 0.9165 | 0.9233 |
| math | short_1-64 | 0.8803 | 0.8799 | 0.8732 | 0.8783 | 0.88 |
| shifted | long_65-192 | 0.7502 | 0.7789 | 0.751 | 0.7596 | 0.7789 |
| shifted | short_1-64 | 0.8027 | 0.8094 | 0.8046 | 0.7913 | 0.8198 |

Figures: `dist_expected_acceptance_by_position.png`, `dist_bank_by_draft.png`.

Aligned prefix-level disagreements (rule: teacher bank, per domain the 3 saved prefixes with the largest |TV(off_s6304) - TV(on_s6304)|):

| domain | prompt_id | position | prefix_tail | sampled_next | teacher_top3 | original_top3 | tv_original | off_s6304_top3 | tv_off_s6304 | on_s6304_top3 | tv_on_s6304 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| math | GSM8K-0002 | 21 |  remaining 24 liters (10 liters + 1 | 5 | '5':0.91, '4':0.06, ' liter':0.02 | '5':0.73, ' liter':0.25, '0':0.01 | 0.245 | ' liter':0.77, '5':0.18, '0':0.02 | 0.800 | '5':0.71, ' liter':0.19, '0':0.04 | 0.261 |
| math | GSM8K-0037 | 33 |  worked each day and then sum them up.\n\n1. ** | Tuesday | 'Tuesday':0.83, 'Calculate':0.07, 'Hours':0.06 | 'Hours':0.44, 'Tuesday':0.39, 'Calculate':0.06 | 0.460 | 'Calculate':0.41, 'Hours':0.23, 'Tuesday':0.18 | 0.659 | 'Tuesday':0.65, 'Hours':0.11, 'Calculate':0.11 | 0.187 |
| math | GSM8K-0053 | 165 |  to make fewer scoops (specifically, 18 |  sco | ' sco':0.94, '):\n':0.05, ')':0.00 | ' sco':0.66, ' -':0.20, ' fewer':0.06 | 0.326 | ' sco':0.72, ' -':0.15, ' fewer':0.03 | 0.260 | ' -':0.42, ' sco':0.33, ' fewer':0.03 | 0.648 |
| familiar | SHORT-familiar-0016 | 35 |  the crates purchased, the answer is:\n\n5638 |  crates | ' crates':0.70, '<\|im_end\|>':0.28, '\n\n':0.01 | '\n\n':0.42, '<\|im_end\|>':0.30, ' crates':0.12 | 0.576 | '<\|im_end\|>':0.60, ' crates':0.22, '\n\n':0.08 | 0.481 | ' crates':0.67, '\n\n':0.12, '<\|im_end\|>':0.11 | 0.196 |
| familiar | SHORT-familiar-0010 | 57 |  the integer representation of this quantity is 9223 | . | '.':0.83, '.\n\n':0.15, ' crates':0.03 | '.':0.88, ' crates':0.09, '.\n\n':0.02 | 0.126 | '.':0.83, ' crates':0.15, '.\n\n':0.01 | 0.139 | '.':0.56, ' crates':0.43, '.\n\n':0.00 | 0.408 |
| familiar | SHORT-familiar-0013 | 36 | , the number of crates purchased is:\n\n3446 | <\|im_end\|> | ' crates':0.60, '<\|im_end\|>':0.34, '\n\n':0.03 | ' crates':0.51, '\n\n':0.27, ' (':0.13 | 0.429 | '<\|im_end\|>':0.78, '\n\n':0.10, ' (':0.03 | 0.571 | ' crates':0.72, '\n\n':0.12, ' (':0.05 | 0.307 |
| shifted | SHORT-shifted-0026 | 1 |  | The | 'The':0.48, 'To':0.23, 'FR':0.22 | 'FR':0.33, 'The':0.32, 'To':0.04 | 0.396 | 'FR':0.76, 'The':0.12, 'To':0.02 | 0.629 | 'The':0.43, 'FR':0.42, 'To':0.02 | 0.309 |
| shifted | SHORT-shifted-0005 | 1 |  | The | 'The':0.64, 'To':0.26, 'Sure':0.03 | 'US':0.47, 'The':0.35, 'To':0.04 | 0.575 | 'US':0.79, 'The':0.13, 'To':0.02 | 0.815 | 'US':0.48, 'The':0.40, 'To':0.02 | 0.537 |
| shifted | SHORT-shifted-0002 | 1 |  | The | 'The':0.56, 'To':0.25, 'DE':0.10 | 'DE':0.56, 'The':0.25, 'de':0.05 | 0.632 | 'DE':0.71, 'The':0.20, 'de':0.01 | 0.681 | 'The':0.47, 'DE':0.43, 'Germany':0.01 | 0.409 |

Target-vs-speculative distributional consistency (banks i vs iii; PIT under the teacher should be U(0, 1) for both, and fail for the original-draft bank; KS tests pool all response tokens):

| bank | tokens | prompts | ks_pit_teacher_p | mean_pit_teacher | ks_pit_original_p | mean_teacher_logp_token | mean_len | eos_fraction |
|---|---|---|---|---|---|---|---|---|
| teacher | 12045 | 120 | 0.739 | 0.498 | 0.2297 | -0.3558 | 100.4 | 0.5917 |
| exact_spec_original_gamma4 | 12452 | 120 | 0.02264 | 0.4966 | 0.1893 | -0.3783 | 103.8 | 0.5917 |
| original_draft | 12318 | 120 | 0.01381 | 0.5016 | 0.1592 | -0.6646 | 102.7 | 0.5917 |

Paired over prompts (bootstrap 95 % CI): ks_two_sample_pit_teacher_vs_spec_p 0.341; diff_mean_teacher_logp_spec_minus_teacher -0.0123 [-0.0635, 0.0377]; diff_len_spec_minus_teacher 3.3917 [-0.5919, 7.6083]; diff_original_exp_acc_spec_minus_teacher 0.0005 [-0.0104, 0.0112]

Figure: `consistency_pit.png`.

## Steps 2 and 6 - speculative execution

Per condition (rows = prompt x repetition; adjacent target-only run per row; s2 = Step 2 pre-distillation baseline, s6 = Step 6 counterbalanced benchmark, s6f = fixed-64-token diagnostic with EOS ignored, s6_unmerged = PEFT wrapper timing). Peak memory = weights of target + this draft + measured incremental peak.

| bench | draft | gamma | prompts | acc_per_examined | acc_per_proposed | mean_accepted_per_verification | target_passes_per_token | draft_passes_per_token | spec_tok_s | target_only_tok_s | mean_prompt_speedup | decode_speedup_pooled | eos_frac_spec | truncated_frac_spec | peak_alloc_gb_pair_derived |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s2 | original | 2 | 120 | 0.8611 | 0.7936 | 1.575 | 0.395 | 0.7747 | 22.73 | 25.39 | 0.8779 | 0.9736 | 0.475 | 0.525 | 3.808 |
| s2 | original | 4 | 120 | 0.8673 | 0.6922 | 2.717 | 0.2742 | 1.062 | 20.44 | 25.38 | 0.7875 | 0.8647 | 0.4542 | 0.5458 | 3.814 |
| s6 | off_s6304 | 2 | 120 | 0.8756 | 0.8185 | 1.627 | 0.3875 | 0.7591 | 23.52 | 25.55 | 0.9055 | 0.9919 | 0.4458 | 0.5542 | 3.807 |
| s6 | off_s6304 | 4 | 120 | 0.8696 | 0.6967 | 2.741 | 0.272 | 1.058 | 20.98 | 25.46 | 0.8065 | 0.8725 | 0.4625 | 0.5375 | 3.814 |
| s6 | off_s6305 | 2 | 120 | 0.8721 | 0.8118 | 1.614 | 0.3897 | 0.7635 | 23.39 | 25.48 | 0.9035 | 0.9873 | 0.4542 | 0.5458 | 3.807 |
| s6 | off_s6305 | 4 | 120 | 0.8705 | 0.7 | 2.739 | 0.2721 | 1.052 | 21.13 | 25.58 | 0.8093 | 0.873 | 0.4542 | 0.5458 | 3.814 |
| s6 | on_s6304 | 2 | 120 | 0.8678 | 0.8081 | 1.605 | 0.3905 | 0.7654 | 23.29 | 25.52 | 0.8968 | 0.9856 | 0.4625 | 0.5375 | 3.807 |
| s6 | on_s6304 | 4 | 120 | 0.8695 | 0.7008 | 2.748 | 0.2714 | 1.051 | 21.13 | 25.59 | 0.8095 | 0.874 | 0.45 | 0.55 | 3.815 |
| s6 | on_s6305 | 2 | 120 | 0.8626 | 0.7998 | 1.589 | 0.3924 | 0.7713 | 23.05 | 25.58 | 0.8865 | 0.9732 | 0.4667 | 0.5333 | 3.807 |
| s6 | on_s6305 | 4 | 120 | 0.8662 | 0.6877 | 2.696 | 0.2753 | 1.065 | 20.76 | 25.52 | 0.7972 | 0.8632 | 0.4458 | 0.5542 | 3.814 |
| s6 | original | 2 | 120 | 0.8611 | 0.7936 | 1.575 | 0.395 | 0.7747 | 22.76 | 25.53 | 0.8758 | 0.9741 | 0.475 | 0.525 | 3.807 |
| s6 | original | 4 | 120 | 0.8673 | 0.6922 | 2.717 | 0.2742 | 1.062 | 20.51 | 25.52 | 0.7871 | 0.8661 | 0.4542 | 0.5458 | 3.814 |
| s6_unmerged | off_s6304 | 2 | 24 | 0.8793 | 0.822 | 1.636 | 0.3835 | 0.75 | 27.8 | 27.93 | 0.9958 | 1.005 | 0 | 1 | 3.806 |
| s6_unmerged | off_s6304 | 4 | 24 | 0.8898 | 0.7385 | 2.881 | 0.2591 | 1.003 | 25.6 | 28.04 | 0.913 | 0.9132 | 0 | 1 | 3.813 |
| s6_unmerged | off_s6304_unmerged | 2 | 24 | 0.8749 | 0.8131 | 1.619 | 0.3854 | 0.7559 | 20.7 | 27.75 | 0.7457 | 0.7503 | 0 | 1 | 3.811 |
| s6_unmerged | off_s6304_unmerged | 4 | 24 | 0.883 | 0.7247 | 2.83 | 0.263 | 1.017 | 17.91 | 27.75 | 0.646 | 0.6399 | 0 | 1 | 3.816 |
| s6f | off_s6304 | 2 | 24 | 0.8846 | 0.8354 | 1.662 | 0.3789 | 0.7435 | 28.24 | 28.1 | 1.005 | 1.017 | 0 | 1 | 3.806 |
| s6f | off_s6304 | 4 | 24 | 0.8792 | 0.7229 | 2.823 | 0.263 | 1.02 | 25.42 | 28.1 | 0.9051 | 0.9054 | 0 | 1 | 3.813 |
| s6f | off_s6305 | 2 | 24 | 0.881 | 0.8272 | 1.644 | 0.3828 | 0.7461 | 28.09 | 28.28 | 0.9929 | 1.004 | 0 | 1 | 3.807 |
| s6f | off_s6305 | 4 | 24 | 0.8896 | 0.7493 | 2.921 | 0.2575 | 0.9909 | 26 | 28.13 | 0.9242 | 0.9258 | 0 | 1 | 3.813 |
| s6f | on_s6304 | 2 | 24 | 0.8701 | 0.8119 | 1.61 | 0.3874 | 0.7546 | 27.87 | 28.16 | 0.9894 | 0.9993 | 0 | 1 | 3.807 |
| s6f | on_s6304 | 4 | 24 | 0.8696 | 0.7065 | 2.762 | 0.2682 | 1.036 | 25.08 | 28.24 | 0.888 | 0.8821 | 0 | 1 | 3.813 |
| s6f | on_s6305 | 2 | 24 | 0.8772 | 0.828 | 1.644 | 0.3812 | 0.7474 | 28.2 | 28.36 | 0.9948 | 1.007 | 0 | 1 | 3.806 |
| s6f | on_s6305 | 4 | 24 | 0.8846 | 0.7399 | 2.895 | 0.2611 | 0.9987 | 25.71 | 28.21 | 0.9115 | 0.9142 | 0 | 1 | 3.813 |
| s6f | original | 2 | 24 | 0.8654 | 0.8039 | 1.593 | 0.389 | 0.7601 | 27.84 | 28.16 | 0.9884 | 0.9951 | 0 | 1 | 3.806 |
| s6f | original | 4 | 24 | 0.8901 | 0.7577 | 2.961 | 0.2568 | 0.9808 | 26.28 | 28.2 | 0.9319 | 0.9354 | 0 | 1 | 3.813 |

Cost model (c, v_gamma from the per-round timers and the adjacent target-only step; alpha = accepted / examined):

| bench | draft | gamma | target_step_ms | c | v_gamma | alpha | S_hat | S_measured_decode | S_measured_end_to_end | break_even_alpha | break_even_exists | accept_sampling_ms_per_round | cache_rollback_ms_per_round |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s2 | original | 2 | 35.01 | 0.8324 | 0.9758 | 0.8611 | 0.9856 | 0.9736 | 0.9522 | 0.875 | True | 0.5046 | 0.1063 |
| s2 | original | 4 | 35.03 | 0.8392 | 0.9839 | 0.8673 | 0.8842 | 0.8647 | 0.8506 | 0.9293 | True | 0.5328 | 0.1838 |
| s6 | off_s6304 | 2 | 35.08 | 0.834 | 0.9791 | 0.8756 | 0.9982 | 0.9919 | 0.9698 | 0.8774 | True | 0.4987 | 0.09578 |
| s6 | off_s6304 | 4 | 35.24 | 0.8357 | 0.9768 | 0.8696 | 0.8925 | 0.8725 | 0.8586 | 0.9268 | True | 0.5273 | 0.183 |
| s6 | off_s6305 | 2 | 35.13 | 0.8324 | 0.9794 | 0.8721 | 0.9957 | 0.9873 | 0.9653 | 0.8763 | True | 0.4992 | 0.09848 |
| s6 | off_s6305 | 4 | 35.09 | 0.8386 | 0.9824 | 0.8705 | 0.8906 | 0.873 | 0.8594 | 0.9288 | True | 0.5302 | 0.1815 |
| s6 | on_s6304 | 2 | 35.14 | 0.8314 | 0.9786 | 0.8678 | 0.9922 | 0.9856 | 0.9647 | 0.8753 | True | 0.501 | 0.1016 |
| s6 | on_s6304 | 4 | 35.04 | 0.8385 | 0.9852 | 0.8695 | 0.8883 | 0.874 | 0.8597 | 0.9291 | True | 0.5295 | 0.1836 |
| s6 | on_s6305 | 2 | 35.03 | 0.8361 | 0.9825 | 0.8626 | 0.982 | 0.9732 | 0.9524 | 0.8801 | True | 0.5051 | 0.1059 |
| s6 | on_s6305 | 4 | 35.13 | 0.8373 | 0.983 | 0.8662 | 0.884 | 0.8632 | 0.8497 | 0.9283 | True | 0.5311 | 0.1853 |
| s6 | original | 2 | 35.14 | 0.8319 | 0.9756 | 0.8611 | 0.9861 | 0.9741 | 0.9526 | 0.8746 | True | 0.5032 | 0.1072 |
| s6 | original | 4 | 35.15 | 0.8372 | 0.9848 | 0.8673 | 0.8857 | 0.8661 | 0.8518 | 0.9284 | True | 0.53 | 0.1845 |
| s6_unmerged | off_s6304 | 2 | 35 | 0.831 | 0.9826 | 0.8793 | 1.003 | 1.005 | 0.9907 | 0.8764 | True | 0.4999 | 0.08847 |
| s6_unmerged | off_s6304 | 4 | 34.84 | 0.8409 | 0.9811 | 0.8898 | 0.9235 | 0.9132 | 0.903 | 0.9297 | True | 0.5227 | 0.1509 |
| s6_unmerged | off_s6304_unmerged | 2 | 35.24 | 1.274 | 0.9761 | 0.8749 | 0.7492 | 0.7503 | 0.7407 |  | False | 0.5057 | 0.0939 |
| s6_unmerged | off_s6304_unmerged | 4 | 35.24 | 1.287 | 0.9865 | 0.883 | 0.6453 | 0.6399 | 0.6347 |  | False | 0.5404 | 0.1619 |
| s6f | off_s6304 | 2 | 34.79 | 0.8303 | 0.9779 | 0.8846 | 1.011 | 1.017 | 1.002 | 0.8742 | True | 0.4925 | 0.08262 |
| s6f | off_s6304 | 4 | 34.78 | 0.8345 | 0.9751 | 0.8792 | 0.9111 | 0.9054 | 0.895 | 0.926 | True | 0.5188 | 0.1616 |
| s6f | off_s6305 | 2 | 34.55 | 0.8362 | 0.9889 | 0.881 | 0.9985 | 1.004 | 0.9889 | 0.8825 | True | 0.488 | 0.08609 |
| s6f | off_s6305 | 4 | 34.75 | 0.8387 | 0.9832 | 0.8896 | 0.9248 | 0.9258 | 0.9143 | 0.9289 | True | 0.523 | 0.1504 |
| s6f | on_s6304 | 2 | 34.71 | 0.8311 | 0.9789 | 0.8701 | 0.9947 | 0.9993 | 0.9849 | 0.8752 | True | 0.4901 | 0.09246 |
| s6f | on_s6304 | 4 | 34.6 | 0.8429 | 0.9859 | 0.8696 | 0.8848 | 0.8821 | 0.8727 | 0.9312 | True | 0.5266 | 0.1723 |
| s6f | on_s6305 | 2 | 34.46 | 0.8347 | 0.9794 | 0.8772 | 0.9992 | 1.007 | 0.9918 | 0.878 | True | 0.4899 | 0.0869 |
| s6f | on_s6305 | 4 | 34.67 | 0.8417 | 0.9957 | 0.8846 | 0.9105 | 0.9142 | 0.9034 | 0.9317 | True | 0.5172 | 0.1544 |
| s6f | original | 2 | 34.7 | 0.8282 | 0.9758 | 0.8654 | 0.9931 | 0.9951 | 0.9809 | 0.872 | True | 0.4928 | 0.0948 |
| s6f | original | 4 | 34.66 | 0.8364 | 0.9942 | 0.8901 | 0.9251 | 0.9354 | 0.9234 | 0.9291 | True | 0.5155 | 0.1463 |

Time decomposition, ms per output token (target-only: target forward listed under target_verification, sampling under acceptance_sampling):

| bench | draft | gamma | path | prefill | draft_proposal | target_verification | acceptance_sampling | cache_rollback | host | total_ms_per_token |
|---|---|---|---|---|---|---|---|---|---|---|
| s2 | original | 2 | speculative | 1.887 | 22.58 | 13.33 | 0.1993 | 0.04201 | 0.004193 | 38.04 |
| s2 | original | 2 | target_only (adjacent) | 1.022 | 0 | 35.01 | 0.1812 | 0 | 0.01099 | 36.22 |
| s2 | original | 4 | speculative | 1.879 | 31.21 | 9.325 | 0.1461 | 0.05039 | 0.003145 | 42.62 |
| s2 | original | 4 | target_only (adjacent) | 1.023 | 0 | 35.03 | 0.1818 | 0 | 0.01108 | 36.25 |
| s6 | off_s6304 | 2 | speculative | 1.857 | 22.21 | 13.12 | 0.1932 | 0.03711 | 0.004162 | 37.41 |
| s6 | off_s6304 | 2 | target_only (adjacent) | 1.013 | 0 | 35.08 | 0.1814 | 0 | 0.01102 | 36.28 |
| s6 | off_s6304 | 4 | speculative | 1.843 | 31.15 | 9.258 | 0.1434 | 0.04978 | 0.00311 | 42.45 |
| s6 | off_s6304 | 4 | target_only (adjacent) | 1.017 | 0 | 35.24 | 0.1835 | 0 | 0.01107 | 36.45 |
| s6 | off_s6305 | 2 | speculative | 1.869 | 22.33 | 13.22 | 0.1945 | 0.03838 | 0.004187 | 37.65 |
| s6 | off_s6305 | 2 | target_only (adjacent) | 1.015 | 0 | 35.13 | 0.1827 | 0 | 0.01107 | 36.34 |
| s6 | off_s6305 | 4 | speculative | 1.827 | 30.95 | 9.266 | 0.1442 | 0.04939 | 0.003176 | 42.24 |
| s6 | off_s6305 | 4 | target_only (adjacent) | 1.02 | 0 | 35.09 | 0.1815 | 0 | 0.01112 | 36.3 |
| s6 | on_s6304 | 2 | speculative | 1.831 | 22.36 | 13.25 | 0.1957 | 0.03965 | 0.00418 | 37.68 |
| s6 | on_s6304 | 2 | target_only (adjacent) | 1.02 | 0 | 35.14 | 0.1821 | 0 | 0.01104 | 36.35 |
| s6 | on_s6304 | 4 | speculative | 1.847 | 30.86 | 9.249 | 0.1437 | 0.04983 | 0.003155 | 42.16 |
| s6 | on_s6304 | 4 | target_only (adjacent) | 1.013 | 0 | 35.04 | 0.1812 | 0 | 0.01105 | 36.24 |
| s6 | on_s6305 | 2 | speculative | 1.858 | 22.59 | 13.36 | 0.1982 | 0.04154 | 0.004251 | 38.05 |
| s6 | on_s6305 | 2 | target_only (adjacent) | 1.014 | 0 | 35.03 | 0.1813 | 0 | 0.01098 | 36.24 |
| s6 | on_s6305 | 4 | speculative | 1.848 | 31.34 | 9.385 | 0.1462 | 0.05102 | 0.003209 | 42.77 |
| s6 | on_s6305 | 4 | target_only (adjacent) | 1.017 | 0 | 35.13 | 0.1822 | 0 | 0.01102 | 36.34 |
| s6 | original | 2 | speculative | 1.878 | 22.65 | 13.38 | 0.1988 | 0.04236 | 0.004218 | 38.15 |
| s6 | original | 2 | target_only (adjacent) | 1.011 | 0 | 35.14 | 0.1823 | 0 | 0.01118 | 36.34 |
| s6 | original | 4 | speculative | 1.879 | 31.24 | 9.365 | 0.1453 | 0.05059 | 0.003137 | 42.69 |
| s6 | original | 4 | target_only (adjacent) | 1.017 | 0 | 35.15 | 0.1816 | 0 | 0.0111 | 36.36 |
| s6_unmerged | off_s6304 | 2 | speculative | 1.15 | 21.81 | 12.96 | 0.1917 | 0.03392 | 0.003977 | 36.16 |
| s6_unmerged | off_s6304 | 2 | target_only (adjacent) | 0.6324 | 0 | 35 | 0.179 | 0 | 0.01075 | 35.82 |
| s6_unmerged | off_s6304 | 4 | speculative | 1.153 | 29.39 | 8.79 | 0.1354 | 0.03909 | 0.002743 | 39.51 |
| s6_unmerged | off_s6304 | 4 | target_only (adjacent) | 0.6492 | 0 | 34.84 | 0.1792 | 0 | 0.011 | 35.68 |
| s6_unmerged | off_s6304_unmerged | 2 | speculative | 1.464 | 33.93 | 13.05 | 0.1949 | 0.03619 | 0.004072 | 48.68 |
| s6_unmerged | off_s6304_unmerged | 2 | target_only (adjacent) | 0.6298 | 0 | 35.24 | 0.1813 | 0 | 0.01094 | 36.06 |
| s6_unmerged | off_s6304_unmerged | 4 | speculative | 1.442 | 46.13 | 9.052 | 0.1421 | 0.04258 | 0.002988 | 56.81 |
| s6_unmerged | off_s6304_unmerged | 4 | target_only (adjacent) | 0.6273 | 0 | 35.24 | 0.1824 | 0 | 0.0109 | 36.06 |
| s6f | off_s6304 | 2 | speculative | 1.139 | 21.48 | 12.71 | 0.1866 | 0.03131 | 0.003869 | 35.55 |
| s6f | off_s6304 | 2 | target_only (adjacent) | 0.6252 | 0 | 34.79 | 0.1806 | 0 | 0.01081 | 35.6 |
| s6f | off_s6304 | 4 | speculative | 1.163 | 29.59 | 8.853 | 0.1365 | 0.0425 | 0.002831 | 39.79 |
| s6f | off_s6304 | 4 | target_only (adjacent) | 0.6395 | 0 | 34.78 | 0.1802 | 0 | 0.01073 | 35.61 |
| s6f | off_s6305 | 2 | speculative | 1.158 | 21.56 | 12.82 | 0.1868 | 0.03296 | 0.003889 | 35.76 |
| s6f | off_s6305 | 2 | target_only (adjacent) | 0.6241 | 0 | 34.55 | 0.1786 | 0 | 0.01071 | 35.37 |
| s6f | off_s6305 | 4 | speculative | 1.157 | 28.88 | 8.686 | 0.1347 | 0.03873 | 0.002816 | 38.9 |
| s6f | off_s6305 | 4 | target_only (adjacent) | 0.6251 | 0 | 34.75 | 0.1797 | 0 | 0.01075 | 35.56 |
| s6f | on_s6304 | 2 | speculative | 1.142 | 21.77 | 12.93 | 0.1899 | 0.03581 | 0.00393 | 36.07 |
| s6f | on_s6304 | 2 | target_only (adjacent) | 0.6214 | 0 | 34.71 | 0.1806 | 0 | 0.01068 | 35.52 |
| s6f | on_s6304 | 4 | speculative | 1.153 | 30.21 | 9.039 | 0.1412 | 0.04621 | 0.002947 | 40.59 |
| s6f | on_s6304 | 4 | target_only (adjacent) | 0.6358 | 0 | 34.6 | 0.1786 | 0 | 0.01062 | 35.42 |
| s6f | on_s6305 | 2 | speculative | 1.14 | 21.5 | 12.7 | 0.1868 | 0.03313 | 0.003936 | 35.56 |
| s6f | on_s6305 | 2 | target_only (adjacent) | 0.6227 | 0 | 34.46 | 0.1781 | 0 | 0.0106 | 35.27 |
| s6f | on_s6305 | 4 | speculative | 1.141 | 29.14 | 8.809 | 0.135 | 0.04031 | 0.002802 | 39.27 |
| s6f | on_s6305 | 4 | target_only (adjacent) | 0.6181 | 0 | 34.67 | 0.1792 | 0 | 0.01059 | 35.47 |
| s6f | original | 2 | speculative | 1.143 | 21.85 | 12.99 | 0.1917 | 0.03688 | 0.003936 | 36.21 |
| s6f | original | 2 | target_only (adjacent) | 0.6237 | 0 | 34.7 | 0.1792 | 0 | 0.01067 | 35.52 |
| s6f | original | 4 | speculative | 1.161 | 28.44 | 8.65 | 0.1324 | 0.03758 | 0.002789 | 38.42 |
| s6f | original | 4 | target_only (adjacent) | 0.622 | 0 | 34.66 | 0.1788 | 0 | 0.01069 | 35.48 |

Figures: `bench_time_decomposition.png`, `bench_measured_vs_projected.png`.

Paired bootstrap over prompts (10,000 resamples, 95 % percentile CI, repetitions averaged per prompt):

| comparison | estimate | ci_low | ci_high | n_prompts |
|---|---|---|---|---|
| off_s6304 g2: speedup (mean per-prompt tokens/s ratio) | 0.9055 | 0.8786 | 0.9321 | 120 |
| off_s6304 g2: acceptance accepted/examined (per-prompt mean) | 0.8977 | 0.8813 | 0.9135 | 120 |
| off_s6304 g4: speedup (mean per-prompt tokens/s ratio) | 0.8065 | 0.7745 | 0.8376 | 120 |
| off_s6304 g4: acceptance accepted/examined (per-prompt mean) | 0.8968 | 0.8799 | 0.9129 | 120 |
| off_s6305 g2: speedup (mean per-prompt tokens/s ratio) | 0.9035 | 0.8783 | 0.9277 | 120 |
| off_s6305 g2: acceptance accepted/examined (per-prompt mean) | 0.9004 | 0.8853 | 0.915 | 120 |
| off_s6305 g4: speedup (mean per-prompt tokens/s ratio) | 0.8093 | 0.7769 | 0.8406 | 120 |
| off_s6305 g4: acceptance accepted/examined (per-prompt mean) | 0.9002 | 0.8846 | 0.9149 | 120 |
| on_s6304 g2: speedup (mean per-prompt tokens/s ratio) | 0.8968 | 0.8715 | 0.9217 | 120 |
| on_s6304 g2: acceptance accepted/examined (per-prompt mean) | 0.8903 | 0.8752 | 0.9049 | 120 |
| on_s6304 g4: speedup (mean per-prompt tokens/s ratio) | 0.8095 | 0.7782 | 0.84 | 120 |
| on_s6304 g4: acceptance accepted/examined (per-prompt mean) | 0.8972 | 0.8817 | 0.9121 | 120 |
| on_s6305 g2: speedup (mean per-prompt tokens/s ratio) | 0.8865 | 0.8616 | 0.9114 | 120 |
| on_s6305 g2: acceptance accepted/examined (per-prompt mean) | 0.8769 | 0.8568 | 0.8947 | 120 |
| on_s6305 g4: speedup (mean per-prompt tokens/s ratio) | 0.7972 | 0.7659 | 0.8287 | 120 |
| on_s6305 g4: acceptance accepted/examined (per-prompt mean) | 0.8865 | 0.8684 | 0.9038 | 120 |
| original g2: speedup (mean per-prompt tokens/s ratio) | 0.8758 | 0.8503 | 0.9016 | 120 |
| original g2: acceptance accepted/examined (per-prompt mean) | 0.875 | 0.8569 | 0.8921 | 120 |
| original g4: speedup (mean per-prompt tokens/s ratio) | 0.7871 | 0.7541 | 0.8189 | 120 |
| original g4: acceptance accepted/examined (per-prompt mean) | 0.8843 | 0.8671 | 0.9005 | 120 |
| off_s6304 - original, g2: speedup | 0.02964 | 0.01208 | 0.04942 | 120 |
| off_s6304 - original, g2: acceptance | 0.02261 | 0.007081 | 0.0399 | 120 |
| off_s6305 - original, g2: speedup | 0.02767 | 0.01045 | 0.04591 | 120 |
| off_s6305 - original, g2: acceptance | 0.02537 | 0.009269 | 0.04244 | 120 |
| on_s6304 - original, g2: speedup | 0.02093 | 0.0058 | 0.03667 | 120 |
| on_s6304 - original, g2: acceptance | 0.01523 | 0.001641 | 0.02974 | 120 |
| on_s6305 - original, g2: speedup | 0.01064 | -0.005505 | 0.02755 | 120 |
| on_s6305 - original, g2: acceptance | 0.001907 | -0.01635 | 0.02022 | 120 |
| off (seed mean) - original, g2: speedup | 0.02866 | 0.01207 | 0.04704 | 120 |
| off (seed mean) - original, g2: acceptance | 0.02399 | 0.009085 | 0.04034 | 120 |
| on (seed mean) - original, g2: speedup | 0.01579 | 0.001581 | 0.03052 | 120 |
| on (seed mean) - original, g2: acceptance | 0.008567 | -0.005599 | 0.02363 | 120 |
| on - off (seed means), g2: speedup | -0.01287 | -0.02386 | -0.002844 | 120 |
| on - off (seed means), g2: acceptance | -0.01542 | -0.02526 | -0.006192 | 120 |
| off_s6304 - original, g4: speedup | 0.01937 | 9.166e-05 | 0.04043 | 120 |
| off_s6304 - original, g4: acceptance | 0.01256 | -0.001445 | 0.02772 | 120 |
| off_s6305 - original, g4: speedup | 0.02215 | 0.002904 | 0.04326 | 120 |
| off_s6305 - original, g4: acceptance | 0.01596 | 0.004013 | 0.02919 | 120 |
| on_s6304 - original, g4: speedup | 0.02235 | 0.0009081 | 0.04655 | 120 |
| on_s6304 - original, g4: acceptance | 0.01299 | -0.0003404 | 0.02781 | 120 |
| on_s6305 - original, g4: speedup | 0.01009 | -0.01064 | 0.03384 | 120 |
| on_s6305 - original, g4: acceptance | 0.002212 | -0.01312 | 0.0189 | 120 |
| off (seed mean) - original, g4: speedup | 0.02076 | 0.002887 | 0.04096 | 120 |
| off (seed mean) - original, g4: acceptance | 0.01426 | 0.00228 | 0.0277 | 120 |
| on (seed mean) - original, g4: speedup | 0.01622 | -0.002988 | 0.03858 | 120 |
| on (seed mean) - original, g4: acceptance | 0.0076 | -0.004946 | 0.02195 | 120 |
| on - off (seed means), g4: speedup | -0.00454 | -0.01404 | 0.005143 | 120 |
| on - off (seed means), g4: acceptance | -0.006659 | -0.01368 | -7.158e-05 | 120 |

By workload:

| draft | gamma | domain | prompts | acc_per_examined | mean_accepted_per_verification | target_passes_per_token | mean_prompt_speedup | eos_frac_spec | mean_tokens_spec |
|---|---|---|---|---|---|---|---|---|---|
| off_s6304 | 2 | familiar | 30 | 0.8657 | 1.595 | 0.4007 | 0.8665 | 0.9 | 20.13 |
| off_s6304 | 2 | math | 60 | 0.8854 | 1.657 | 0.3802 | 1.001 | 0 | 64 |
| off_s6304 | 2 | shifted | 30 | 0.8017 | 1.42 | 0.4387 | 0.7543 | 0.8833 | 12.92 |
| off_s6304 | 4 | familiar | 30 | 0.8571 | 2.508 | 0.2994 | 0.7143 | 0.9 | 20.6 |
| off_s6304 | 4 | math | 60 | 0.8823 | 2.883 | 0.2596 | 0.9181 | 0.008333 | 63.88 |
| off_s6304 | 4 | shifted | 30 | 0.7714 | 2.015 | 0.3501 | 0.6755 | 0.9333 | 12.95 |
| off_s6305 | 2 | familiar | 30 | 0.8883 | 1.636 | 0.3965 | 0.8504 | 0.9 | 17.95 |
| off_s6305 | 2 | math | 60 | 0.8784 | 1.637 | 0.3832 | 0.9959 | 0 | 64 |
| off_s6305 | 2 | shifted | 30 | 0.7991 | 1.403 | 0.4419 | 0.7718 | 0.9167 | 13.62 |
| off_s6305 | 4 | familiar | 30 | 0.8676 | 2.61 | 0.2889 | 0.7242 | 0.9167 | 21.12 |
| off_s6305 | 4 | math | 60 | 0.8801 | 2.858 | 0.262 | 0.9122 | 0.008333 | 63.92 |
| off_s6305 | 4 | shifted | 30 | 0.7876 | 2.051 | 0.3416 | 0.6886 | 0.8833 | 13.37 |
| on_s6304 | 2 | familiar | 30 | 0.8599 | 1.58 | 0.4003 | 0.8471 | 0.9167 | 21.07 |
| on_s6304 | 2 | math | 60 | 0.8755 | 1.631 | 0.3839 | 0.9935 | 0 | 64 |
| on_s6304 | 2 | shifted | 30 | 0.8077 | 1.417 | 0.4422 | 0.7529 | 0.9333 | 12.4 |
| on_s6304 | 4 | familiar | 30 | 0.8725 | 2.673 | 0.2829 | 0.7293 | 0.9333 | 18.62 |
| on_s6304 | 4 | math | 60 | 0.8772 | 2.842 | 0.2632 | 0.9064 | 0 | 64 |
| on_s6304 | 4 | shifted | 30 | 0.7989 | 2.158 | 0.3306 | 0.6958 | 0.8667 | 14.12 |
| on_s6305 | 2 | familiar | 30 | 0.8537 | 1.539 | 0.412 | 0.8141 | 0.95 | 17.52 |
| on_s6305 | 2 | math | 60 | 0.8685 | 1.612 | 0.3859 | 0.9816 | 0 | 64 |
| on_s6305 | 2 | shifted | 30 | 0.8223 | 1.458 | 0.4284 | 0.7687 | 0.9167 | 13.62 |
| on_s6305 | 4 | familiar | 30 | 0.8693 | 2.531 | 0.2967 | 0.7019 | 0.9333 | 17.92 |
| on_s6305 | 4 | math | 60 | 0.8766 | 2.818 | 0.265 | 0.9009 | 0 | 64 |
| on_s6305 | 4 | shifted | 30 | 0.7768 | 2.041 | 0.3402 | 0.6852 | 0.85 | 14.5 |
| original | 2 | familiar | 30 | 0.7932 | 1.382 | 0.4372 | 0.7644 | 0.9333 | 19.37 |
| original | 2 | math | 60 | 0.877 | 1.625 | 0.3844 | 0.9921 | 0.01667 | 63.49 |
| original | 2 | shifted | 30 | 0.813 | 1.419 | 0.4433 | 0.7548 | 0.9333 | 11.02 |
| original | 4 | familiar | 30 | 0.8021 | 2.099 | 0.3389 | 0.6101 | 0.9167 | 17.85 |
| original | 4 | math | 60 | 0.8823 | 2.892 | 0.2602 | 0.9178 | 0 | 64 |
| original | 4 | shifted | 30 | 0.813 | 2.202 | 0.3282 | 0.7029 | 0.9 | 11.93 |

By actual output length (speculative run):

| draft | gamma | len_bin | rows | acc_per_examined | target_passes_per_token | mean_prompt_speedup |
|---|---|---|---|---|---|---|
| off_s6304 | 2 | 1-8 | 61 | 0.9747 | 0.4637 | 0.6981 |
| off_s6304 | 2 | 9-32 | 39 | 0.833 | 0.4169 | 0.8955 |
| off_s6304 | 2 | 33-64 | 140 | 0.8764 | 0.3837 | 0.9986 |
| off_s6304 | 4 | 1-8 | 68 | 0.9804 | 0.3378 | 0.6328 |
| off_s6304 | 4 | 9-32 | 27 | 0.8299 | 0.3183 | 0.7752 |
| off_s6304 | 4 | 33-64 | 145 | 0.8687 | 0.268 | 0.8938 |
| off_s6305 | 2 | 1-8 | 62 | 0.9816 | 0.457 | 0.7181 |
| off_s6305 | 2 | 9-32 | 36 | 0.8643 | 0.4104 | 0.8876 |
| off_s6305 | 2 | 33-64 | 142 | 0.8698 | 0.3869 | 0.9885 |
| off_s6305 | 4 | 1-8 | 66 | 0.9895 | 0.3381 | 0.6256 |
| off_s6305 | 4 | 9-32 | 28 | 0.8309 | 0.3156 | 0.7796 |
| off_s6305 | 4 | 33-64 | 146 | 0.8697 | 0.2683 | 0.898 |
| on_s6304 | 2 | 1-8 | 65 | 0.9661 | 0.4631 | 0.6985 |
| on_s6304 | 2 | 9-32 | 32 | 0.8444 | 0.412 | 0.8762 |
| on_s6304 | 2 | 33-64 | 143 | 0.8665 | 0.3875 | 0.9915 |
| on_s6304 | 4 | 1-8 | 65 | 0.9788 | 0.3462 | 0.6226 |
| on_s6304 | 4 | 9-32 | 32 | 0.8451 | 0.2899 | 0.8011 |
| on_s6304 | 4 | 33-64 | 143 | 0.8682 | 0.2685 | 0.8963 |
| on_s6305 | 2 | 1-8 | 65 | 0.9209 | 0.4726 | 0.6953 |
| on_s6305 | 2 | 9-32 | 36 | 0.8307 | 0.426 | 0.8665 |
| on_s6305 | 2 | 33-64 | 139 | 0.8633 | 0.3883 | 0.981 |
| on_s6305 | 4 | 1-8 | 67 | 0.9439 | 0.3581 | 0.6153 |
| on_s6305 | 4 | 9-32 | 31 | 0.8568 | 0.3043 | 0.7969 |
| on_s6305 | 4 | 33-64 | 142 | 0.8648 | 0.2717 | 0.8831 |
| original | 2 | 1-8 | 68 | 0.9465 | 0.4722 | 0.6933 |
| original | 2 | 9-32 | 33 | 0.7603 | 0.4534 | 0.8003 |
| original | 2 | 33-64 | 139 | 0.8653 | 0.3895 | 0.9831 |
| original | 4 | 1-8 | 70 | 0.9667 | 0.3491 | 0.6282 |
| original | 4 | 9-32 | 31 | 0.7761 | 0.3579 | 0.6673 |
| original | 4 | 33-64 | 139 | 0.8701 | 0.2674 | 0.8939 |

Expected acceptance (1 - TV on the teacher bank, positions 1-64) vs measured accepted/examined on the speculative trajectories:

| draft | gamma | domain | measured_acc_per_examined | expected_acc_teacher_bank_pos1_64 |
|---|---|---|---|---|
| off_s6304 | 2 | familiar | 0.8657 | 0.8947 |
| off_s6304 | 2 | math | 0.8854 | 0.8803 |
| off_s6304 | 2 | shifted | 0.8017 | 0.8027 |
| off_s6304 | 4 | familiar | 0.8571 | 0.8947 |
| off_s6304 | 4 | math | 0.8823 | 0.8803 |
| off_s6304 | 4 | shifted | 0.7714 | 0.8027 |
| off_s6305 | 2 | familiar | 0.8883 | 0.8939 |
| off_s6305 | 2 | math | 0.8784 | 0.8799 |
| off_s6305 | 2 | shifted | 0.7991 | 0.8094 |
| off_s6305 | 4 | familiar | 0.8676 | 0.8939 |
| off_s6305 | 4 | math | 0.8801 | 0.8799 |
| off_s6305 | 4 | shifted | 0.7876 | 0.8094 |
| on_s6304 | 2 | familiar | 0.8599 | 0.887 |
| on_s6304 | 2 | math | 0.8755 | 0.8732 |
| on_s6304 | 2 | shifted | 0.8077 | 0.8046 |
| on_s6304 | 4 | familiar | 0.8725 | 0.887 |
| on_s6304 | 4 | math | 0.8772 | 0.8732 |
| on_s6304 | 4 | shifted | 0.7989 | 0.8046 |
| on_s6305 | 2 | familiar | 0.8537 | 0.8904 |
| on_s6305 | 2 | math | 0.8685 | 0.8783 |
| on_s6305 | 2 | shifted | 0.8223 | 0.7913 |
| on_s6305 | 4 | familiar | 0.8693 | 0.8904 |
| on_s6305 | 4 | math | 0.8766 | 0.8783 |
| on_s6305 | 4 | shifted | 0.7768 | 0.7913 |
| original | 2 | familiar | 0.7932 | 0.8301 |
| original | 2 | math | 0.877 | 0.88 |
| original | 2 | shifted | 0.813 | 0.8198 |
| original | 4 | familiar | 0.8021 | 0.8301 |
| original | 4 | math | 0.8823 | 0.88 |
| original | 4 | shifted | 0.813 | 0.8198 |

Figure: `expected_vs_measured_acceptance.png`.

Isolated per-call costs (median, synchronised; verify_k = one pass over k new tokens; *_rel = relative to the target's single-token step at the same prompt length):

| model | prompt_len | prefill_s | decode_step_s | first_call_s | verify_1_s | verify_2_s | verify_3_s | verify_4_s | verify_5_s | reps | steps | v_tokens1_rel | v_tokens2_rel | v_tokens3_rel | v_tokens4_rel | v_tokens5_rel | c_rel_to_target_step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| target | 64 | 0.03952 | 0.0351 | 0.04266 | 0.03531 | 0.03336 | 0.0335 | 0.0336 | 0.0335 | 5 | 32 | 1.006 | 0.9505 | 0.9544 | 0.9572 | 0.9545 | 1 |
| target | 256 | 0.04256 | 0.0351 | 0.04266 | 0.03427 | 0.03343 | 0.03371 | 0.03423 | 0.03402 | 5 | 32 | 0.9764 | 0.9525 | 0.9605 | 0.9752 | 0.9692 | 1 |
| target | 512 | 0.09738 | 0.03473 | 0.04266 | 0.03523 | 0.03342 | 0.03371 | 0.03373 | 0.03429 | 5 | 32 | 1.014 | 0.9624 | 0.9707 | 0.9711 | 0.9872 | 1 |
| target | 1024 | 0.2513 | 0.03475 | 0.04266 | 0.03458 | 0.03428 | 0.03294 | 0.03282 | 0.03329 | 5 | 32 | 0.9953 | 0.9867 | 0.9481 | 0.9445 | 0.958 | 1 |
| original | 64 | 0.03432 | 0.02913 | 0.03373 | 0.0295 | 0.02856 | 0.02804 | 0.02823 | 0.02817 | 5 | 32 | 0.8404 | 0.8136 | 0.7987 | 0.8044 | 0.8025 | 0.8299 |
| original | 256 | 0.03456 | 0.03072 | 0.03373 | 0.03032 | 0.0297 | 0.02928 | 0.0297 | 0.0299 | 5 | 32 | 0.8639 | 0.8462 | 0.8344 | 0.8462 | 0.8519 | 0.8754 |
| original | 512 | 0.04248 | 0.02972 | 0.03373 | 0.02957 | 0.02797 | 0.02832 | 0.02795 | 0.02851 | 5 | 32 | 0.8514 | 0.8053 | 0.8153 | 0.8048 | 0.8208 | 0.8558 |
| original | 1024 | 0.1341 | 0.03011 | 0.03373 | 0.02987 | 0.02859 | 0.02953 | 0.02896 | 0.02911 | 5 | 32 | 0.8597 | 0.8228 | 0.85 | 0.8335 | 0.8379 | 0.8666 |
| off_s6304_unmerged | 64 | 0.05024 | 0.04481 | 0.05167 | 0.0444 | 0.04221 | 0.04433 | 0.04349 | 0.04283 | 5 | 32 | 1.265 | 1.203 | 1.263 | 1.239 | 1.22 | 1.277 |
| off_s6304_unmerged | 256 | 0.04967 | 0.04504 | 0.05167 | 0.04382 | 0.0429 | 0.04387 | 0.04468 | 0.04348 | 5 | 32 | 1.249 | 1.222 | 1.25 | 1.273 | 1.239 | 1.283 |
| off_s6304_unmerged | 512 | 0.05189 | 0.04468 | 0.05167 | 0.04612 | 0.04212 | 0.0431 | 0.04347 | 0.04311 | 5 | 32 | 1.328 | 1.213 | 1.241 | 1.252 | 1.241 | 1.287 |
| off_s6304_unmerged | 1024 | 0.1572 | 0.04513 | 0.05167 | 0.04553 | 0.04284 | 0.04398 | 0.04405 | 0.04363 | 5 | 32 | 1.31 | 1.233 | 1.266 | 1.268 | 1.256 | 1.299 |
| off_s6304_merged | 64 | 0.03415 | 0.02927 | 0.0343 | 0.02993 | 0.0279 | 0.02841 | 0.02849 | 0.02919 | 5 | 32 | 0.8528 | 0.7949 | 0.8093 | 0.8118 | 0.8316 | 0.8338 |
| off_s6304_merged | 256 | 0.03278 | 0.02858 | 0.0343 | 0.02898 | 0.02743 | 0.02735 | 0.02799 | 0.02747 | 5 | 32 | 0.8257 | 0.7816 | 0.7793 | 0.7976 | 0.7826 | 0.8143 |
| off_s6304_merged | 512 | 0.04391 | 0.02871 | 0.0343 | 0.02867 | 0.02752 | 0.02772 | 0.02762 | 0.02807 | 5 | 32 | 0.8256 | 0.7924 | 0.7981 | 0.7953 | 0.8083 | 0.8268 |
| off_s6304_merged | 1024 | 0.1492 | 0.02795 | 0.0343 | 0.02855 | 0.02674 | 0.02758 | 0.02702 | 0.02701 | 5 | 32 | 0.8216 | 0.7695 | 0.7938 | 0.7776 | 0.7772 | 0.8045 |

## Step 7 - standalone accuracy (each model on its own, T = 1, caps 512 math / 32 short)

Accuracy pooled over repetitions; math = last \boxed{} / last number vs the GSM8K answer; short form = exact match after stripping whitespace, quotes and one trailing period; format_compliant = output is exactly one month name / integer / two-letter code.

| model | domain | n | accuracy | truncated | unextractable | format_compliant | contains_answer | mean_tokens |
|---|---|---|---|---|---|---|---|---|
| target | familiar | 60 | 0.35 | 0.2167 | 0 | 0.35 | 0.9333 | 15.1 |
| target | math | 120 | 0.6417 | 0.01667 | 0 |  |  | 267.2 |
| target | shifted | 60 | 0.6833 | 0.1167 | 0 | 0.6833 | 0.9667 | 9.133 |
| original | familiar | 60 | 0.3333 | 0.4333 | 0 | 0.3333 | 0.75 | 17.42 |
| original | math | 120 | 0.35 | 0.075 | 0 |  |  | 306.8 |
| original | shifted | 60 | 0.8333 | 0.03333 | 0 | 0.85 | 0.95 | 4.867 |
| off_s6304 | familiar | 60 | 0.35 | 0.2667 | 0 | 0.35 | 0.8833 | 14.73 |
| off_s6304 | math | 120 | 0.2917 | 0.09167 | 0 |  |  | 298.7 |
| off_s6304 | shifted | 60 | 0.9 | 0 | 0 | 0.9167 | 0.9833 | 3.783 |
| off_s6305 | familiar | 60 | 0.3333 | 0.2333 | 0 | 0.3333 | 0.9 | 15.07 |
| off_s6305 | math | 120 | 0.2417 | 0.175 | 0 |  |  | 317.9 |
| off_s6305 | shifted | 60 | 0.8833 | 0 | 0 | 0.9 | 0.95 | 3.75 |
| on_s6304 | familiar | 60 | 0.3333 | 0.3333 | 0 | 0.3333 | 0.8667 | 16.65 |
| on_s6304 | math | 120 | 0.225 | 0.275 | 0 |  |  | 337.2 |
| on_s6304 | shifted | 60 | 0.85 | 0.01667 | 0 | 0.8833 | 0.95 | 4.5 |
| on_s6305 | familiar | 60 | 0.3333 | 0.2833 | 0 | 0.3333 | 0.95 | 16.02 |
| on_s6305 | math | 120 | 0.225 | 0.2917 | 0 |  |  | 344 |
| on_s6305 | shifted | 60 | 0.8667 | 0 | 0 | 0.8833 | 0.95 | 3.917 |

Paired bootstrap of accuracy differences (per prompt, repetitions averaged):

| comparison | estimate | ci_low | ci_high | n_prompts |
|---|---|---|---|---|
| off_s6304 - original (all 120) | -0.008333 | -0.05417 | 0.03333 | 120 |
| off_s6305 - original (all 120) | -0.04167 | -0.0875 | 0 | 120 |
| on_s6304 - original (all 120) | -0.05833 | -0.1042 | -0.0125 | 120 |
| on_s6305 - original (all 120) | -0.05417 | -0.1042 | -0.008333 | 120 |
| target - original (all 120) | 0.1125 | 0.04583 | 0.1833 | 120 |
| off_s6304 - original (math) | -0.05833 | -0.1333 | 0.01667 | 60 |
| off_s6304 - original (familiar) | 0.01667 | 0 | 0.05 | 30 |
| off_s6304 - original (shifted) | 0.06667 | -0.01667 | 0.15 | 30 |
| off_s6305 - original (math) | -0.1083 | -0.1833 | -0.03333 | 60 |
| off_s6305 - original (familiar) | 0 | 0 | 0 | 30 |
| off_s6305 - original (shifted) | 0.05 | -0.01667 | 0.1167 | 30 |
| on_s6304 - original (math) | -0.125 | -0.2 | -0.05 | 60 |
| on_s6304 - original (familiar) | 0 | 0 | 0 | 30 |
| on_s6304 - original (shifted) | 0.01667 | -0.08333 | 0.1 | 30 |
| on_s6305 - original (math) | -0.125 | -0.2167 | -0.04167 | 60 |
| on_s6305 - original (familiar) | 0 | 0 | 0 | 30 |
| on_s6305 - original (shifted) | 0.03333 | -0.03333 | 0.1 | 30 |

## Step 7 - deployment break-even including distillation and merge cost

Per request = one EOS-aware 64-token-cap generation of the Step 6 benchmark (mean over the 120 prompts, repetitions averaged). Length-normalised saving = tokens emitted by the speculative run x (target-only minus speculative time per token), which removes the different output lengths of the two paired runs; the raw difference of the paired request times is also listed. NaN = no saving (never breaks even). Distillation cost counted on one T4.

| run | gamma | upfront_s (train + teacher pool + rollouts + merge) | saving_per_request_vs_target_only_s (length-normalised) | saving_per_request_vs_target_only_s (raw paired runs) | saving_per_request_vs_original_draft_s (length-normalised) | requests_to_break_even_vs_target_only | requests_to_break_even_vs_original_draft | original_draft_saving_vs_target_only_s (length-normalised) |
|---|---|---|---|---|---|---|---|---|
| off_s6304 | 2 | 337.3 | -0.03614 | -0.07 | 0.06348 |  | 5314 | -0.06758 |
| off_s6305 | 2 | 331.3 | -0.04388 | -0.06322 | 0.04769 |  | 6946 | -0.06758 |
| on_s6304 | 2 | 2148 | -0.04502 | -0.08195 | 0.03962 |  | 5.421e+04 | -0.06758 |
| on_s6305 | 2 | 2139 | -0.06331 | -0.07922 | 0.03095 |  | 6.912e+04 | -0.06758 |
| off_s6304 | 4 | 337.3 | -0.2355 | -0.2689 | 0.05239 |  | 6439 | -0.2454 |
| off_s6305 | 4 | 331.3 | -0.2324 | -0.2771 | 0.06988 |  | 4741 | -0.2454 |
| on_s6304 | 4 | 2148 | -0.223 | -0.2593 | 0.04891 |  | 4.392e+04 | -0.2454 |
| on_s6305 | 4 | 2139 | -0.2511 | -0.2767 | 0.02047 |  | 1.045e+05 | -0.2454 |

## Representative matched-prompt continuations

Selection rule: first GSM8K, first familiar and first shifted test prompt (manifest order); Step 6 repetition 0, gamma 4: the adjacent target-only output paired with the original draft, and the speculative outputs with the original, off_s6304 and on_s6304 drafts; standalone repetition 0 outputs of the target, original, off_s6304 and on_s6304; plus the first test prompt (manifest order) whose standalone correctness differs between original and on_s6304.

| prompt_id | domain | source | text |
|---|---|---|---|
| GSM8K-0000 | math | target-only (adjacent to original g4) | To determine how much Janet makes every day at the farmers' market, we need to follow these steps:\n\n1. **Calculate the daily production of eggs:**\n   Janet's ducks lay 16 eggs per day.\n\n2. **Calculate the number of eggs Janet eats for breakfast:**\n   Janet eats 3 eggs |
| GSM8K-0000 | math | speculative original g4 (acc 0.84, 64 tok) | To determine how much Janet makes every day at the farmers' market from selling duck eggs, we need to follow these steps:\n\n1. **Determine the total number of eggs laid by Janes' ducks in one day:**\n   \[\n   \text{Total eggs per day} = 16\n   |
| GSM8K-0000 | math | speculative off_s6304 g4 (acc 0.91, 64 tok) | To determine how much Janet makes every day at the farmers' market from selling duck eggs, we need to follow these steps:\n\n1. **Determine the number of eggs laid per day:**\n   - Janet's ducks lay 16 eggs per day.\n\n2. **Calculate the number of eggs Janet eats for breakfast |
| GSM8K-0000 | math | speculative on_s6304 g4 (acc 0.88, 64 tok) | To determine how much Janet makes every day, we need to calculate the eggs she uses and the remainder she brings to the market.\n\n1. **Eggs per day:**\n   Janet's ducks lay 16 eggs per day.\n\n2. **Eggs eaten for breakfast:**\n   Janet eats 3 |
| GSM8K-0000 | math | standalone target (correct=True, 266 tok) | To determine how much Janet makes every day at the farmers' market, we need to follow these steps:\n\n1. Calculate the total number of eggs laid by Janet's ducks each day.\n2. Determine the number of eggs eaten and the number of eggs used to bake muffins.\n3. Calculate the number of eggs left for sale a |
| GSM8K-0000 | math | standalone original (correct=False, 477 tok) | To determine how much Janet makes at the farmers' market every day, we need to account for her expenses and the revenue from selling the eggs. Let's break it down step by step.\n\n1. **Calculate the diet-related cost:**\n   Janet eats 3 breakfasts a day.\n   \[\n   \text{Total breakfast cost} = 3 \text{  |
| GSM8K-0000 | math | standalone off_s6304 (correct=False, 323 tok) | To determine how much Janet makes in dollars every day from selling her ducks, we need to follow these steps:\n\n1. Calculate the total number of eggs produced daily.\n2. Subtract the number of eggs she eats for breakfast.\n3. Subtract the number of eggs she bakes for muffins.\n4. Determine how many eggs |
| GSM8K-0000 | math | standalone on_s6304 (correct=False, 378 tok) | To determine how much Janet makes at the farmers' market each day, we need to account for her weekly contributions to her activities.\n\nThere are 7 days in a week.\nJanet spends:\n- 3 breakfast servings per day: \(3 \times 7 = 21\) eggs.\n\nAnd she companies her eggs for the rest of the day.\nJanet cooks  |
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
| GSM8K-0003 | math | standalone original (correct=True; gold 17) | To solve the problem, let's go through the step-by-step reasoning based on the information given:\n\n1. **Total number of oranges**: 25\n2. **Number of unripe oranges**: \( 25 \times 0.20 = 5 \)\n3. **Number of sour oranges**: 2\n4. **Number of good oranges**: \( 25 - (1 + 5 + 2) = 25 - 8 = 17 \)\n\nSo, th |
| GSM8K-0003 | math | standalone on_s6304 (correct=False; gold 17) | There's a way to solve this. Let's see what we know based on the given list of items:\n\n- There are a total of 25 fruits in the basket.\n- 1 is bad.\n- This batch (1) has less than 25% of the fruits being unripe.\n- This batch (20%) fruit is sour, and 30% are bad already.\n- This batch (the remaining fru |

(texts cut at 300 characters here; full texts in `summary/qualitative.csv`)

