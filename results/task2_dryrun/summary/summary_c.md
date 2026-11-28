# Task 2 Part C summary (task2_dryrun)

Every number below is read from files under `results/task2_dryrun/c/`; regenerate with `python -m pa4.task2.aggregate c`.

## Part C - KV-cache compression of Qwen2.5-1.5B-Instruct (FP16, SDPA)

6 prompts (2 lengths x 3 evidence positions x 3 distractor counts x 10). Actual encoded lengths (chat template): context 2628-5234 tokens, question suffix 33-34, total 2661-5268. FP16 reference correct on 6/6.

### C1 full-precision cache validation

Split = context prefill then suffix on the cache; keep-all = 100 % retention through the cache-editing path (gather + logical rotary positions + physical cache positions) followed by greedy decoding, compared token by token with `model.generate` (greedy, repetition_penalty 1.0); evicted vs masked-full = keep 8 sink + 64 recent + every 3rd position, compared with one full forward whose 4D mask hides the same keys from the suffix; the last column uses physical instead of original rotary positions (must differ).

| id | L ctx | split vs full max|dlogit| | split vs full argmax agree | keep-all == model.generate | keep-all post-prefill max|d| | all finite | evicted vs masked-full max|d| | evicted argmax agree | physical len | wrong (physical) positions max|d| |
|---|---|---|---|---|---|---|---|---|---|---|
| KV-2048-start-2-00 | 2639 | 0.09375 | 1 | True | 0.007812 | True | 0.1914 | 1 | 962 | 18.11 |
| KV-2048-middle-2-00 | 2635 | 0.1328 | 1 | True | 0.007812 | True | 0.09766 | 1 | 960 | 14.03 |

Keep-all policy on all 6 prompts: generations identical to FP16 on 6/6, max post-prefill KL 0.00e+00, all logits finite: True.

### C1 full-cache (FP16) retrieval accuracy per cell (10 prompts each; descriptive)

| target_tokens | position | 2 |
|---|---|---|
| 2048 | end | 1.00 |
| 2048 | middle | 1.00 |
| 2048 | start | 1.00 |
| 4096 | end | 1.00 |
| 4096 | middle | 1.00 |
| 4096 | start | 1.00 |

### C2-C5 matched INT4-budget table (budget = actual serialized bytes of uniform INT4 channel-K / token-V of each prompt's pre-question context cache; all 180 prompts)

Accuracy = exact match of the extracted 5-digit code (greedy, <= 12 new tokens); acc | FP16 correct conditions on the unchanged model being right (unconditional accuracy keeps every prompt). NLLs are teacher-forced sums over the 5 code tokens; KL(P_FP16 || P_policy) over the full vocabulary, post-prefill = at the first answer position, teacher-forced = mean over the 5 gold-code positions. Evidence retained = fraction of gold-evidence tokens kept in FP16, averaged over layers x KV heads (evaluation only; never given to a policy).

| policy | accuracy | acc | FP16 correct | gold-code NLL (sum, nats) | FP16-answer NLL | post-prefill KL | teacher-forced KL | evidence retained (FP16) | context bytes / FP16 (mean) | min | max | <= budget (all) | FP16 positions (mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FP16 reference | 1 | 1 | 0.005407 | 0.005407 | 0 | 0 |  | 1 | 1 | 1 | - |  |
| sink+recent FP16 eviction | 0.3333 | 0.3333 | 8.565 | 8.565 | 1.612 | 1.708 | 0.3333 | 0.2852 | 0.2823 | 0.2881 | True | 1122 |
| question-aware FP16 eviction | 1 | 1 | 0.003541 | 0.003541 | 0.0005863 | 0.000119 | 0.9395 | 0.2852 | 0.2823 | 0.2881 | True | 1117 |
| INT4 token-wise K+V | 0 | 0 | 21.72 | 21.72 | 5.385 | 4.344 |  | 0.2852 | 0.2823 | 0.2881 | True |  |
| INT4 channel-K / token-V | 1 | 1 | 0.007831 | 0.007831 | 0.002229 | 0.0004464 |  | 0.2852 | 0.2823 | 0.2881 | True |  |
| hybrid FP16 + INT2 | 1 | 1 | 0.005596 | 0.005596 | 0.0003416 | 6.864e-05 | 0.8895 | 0.2798 | 0.2756 | 0.2844 | True | 567.8 |
| 100% kept (edit path) | 1 | 1 | 0.005407 | 0.005407 | 0 | 0 |  | 1 | 1 | 1 | - |  |

### Paired bootstrap over prompts (200 resamples, percentile 95% CI, seed 6304)

| comparison | metric | diff | 95% CI low | 95% CI high | n prompts |
|---|---|---|---|---|---|
| sink+recent FP16 eviction - FP16 reference | accuracy (pp) | -66.667 | -100.000 | -33.333 | 6 |
| sink+recent FP16 eviction - FP16 reference | gold NLL (nats) | 8.559 | 3.904 | 13.115 | 6 |
| sink+recent FP16 eviction - FP16 | FP16 correct | accuracy (pp) | -66.667 | -100.000 | -33.333 | 6 |
| question-aware FP16 eviction - FP16 reference | accuracy (pp) | 0.000 | 0.000 | 0.000 | 6 |
| question-aware FP16 eviction - FP16 reference | gold NLL (nats) | -0.002 | -0.004 | -0.000 | 6 |
| question-aware FP16 eviction - FP16 | FP16 correct | accuracy (pp) | 0.000 | 0.000 | 0.000 | 6 |
| INT4 token-wise K+V - FP16 reference | accuracy (pp) | -100.000 | -100.000 | -100.000 | 6 |
| INT4 token-wise K+V - FP16 reference | gold NLL (nats) | 21.713 | 19.176 | 24.550 | 6 |
| INT4 token-wise K+V - FP16 | FP16 correct | accuracy (pp) | -100.000 | -100.000 | -100.000 | 6 |
| INT4 channel-K / token-V - FP16 reference | accuracy (pp) | 0.000 | 0.000 | 0.000 | 6 |
| INT4 channel-K / token-V - FP16 reference | gold NLL (nats) | 0.002 | 0.000 | 0.005 | 6 |
| INT4 channel-K / token-V - FP16 | FP16 correct | accuracy (pp) | 0.000 | 0.000 | 0.000 | 6 |
| hybrid FP16 + INT2 - FP16 reference | accuracy (pp) | 0.000 | 0.000 | 0.000 | 6 |
| hybrid FP16 + INT2 - FP16 reference | gold NLL (nats) | 0.000 | -0.001 | 0.001 | 6 |
| hybrid FP16 + INT2 - FP16 | FP16 correct | accuracy (pp) | 0.000 | 0.000 | 0.000 | 6 |
| question-aware FP16 eviction - sink+recent FP16 eviction | accuracy (pp) | 66.667 | 33.333 | 100.000 | 6 |
| question-aware FP16 eviction - sink+recent FP16 eviction | gold NLL (nats) | -8.561 | -13.117 | -3.906 | 6 |
| INT4 channel-K / token-V - INT4 token-wise K+V | accuracy (pp) | 100.000 | 100.000 | 100.000 | 6 |
| INT4 channel-K / token-V - INT4 token-wise K+V | gold NLL (nats) | -21.711 | -24.549 | -19.171 | 6 |
| hybrid FP16 + INT2 - question-aware FP16 eviction | accuracy (pp) | 0.000 | 0.000 | 0.000 | 6 |
| hybrid FP16 + INT2 - question-aware FP16 eviction | gold NLL (nats) | 0.002 | 0.000 | 0.004 | 6 |
| hybrid FP16 + INT2 - INT4 channel-K / token-V | accuracy (pp) | 0.000 | 0.000 | 0.000 | 6 |
| hybrid FP16 + INT2 - INT4 channel-K / token-V | gold NLL (nats) | -0.002 | -0.005 | -0.000 | 6 |
| hybrid FP16 + INT2 - sink+recent FP16 eviction | accuracy (pp) | 66.667 | 33.333 | 100.000 | 6 |
| hybrid FP16 + INT2 - sink+recent FP16 eviction | gold NLL (nats) | -8.559 | -13.115 | -3.903 | 6 |

### Breakdown by context length, evidence position and distractor count (accuracy; evidence retained)

| factor | level | n | FP16 reference | sink+recent FP16 eviction | question-aware FP16 eviction | INT4 token-wise K+V | INT4 channel-K / token-V | hybrid FP16 + INT2 | evid. sink_recent | evid. question_aware | evid. hybrid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| target_tokens | 2048 | 3 | 1.000 | 0.333 | 1.000 | 0.000 | 1.000 | 1.000 | 0.333 | 0.932 | 0.873 |
| target_tokens | 4096 | 3 | 1.000 | 0.333 | 1.000 | 0.000 | 1.000 | 1.000 | 0.333 | 0.947 | 0.906 |
| position | end | 2 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.981 | 0.947 |
| position | middle | 2 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.930 | 0.870 |
| position | start | 2 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.908 | 0.851 |
| distractors | 2 | 6 | 1.000 | 0.333 | 1.000 | 0.000 | 1.000 | 1.000 | 0.333 | 0.939 | 0.889 |

### Systems cost per prompt (means; seconds, CUDA-synchronised)

Context prefill peak allocated memory (shared by all policies; eviction after prefill cannot reduce it): 4.93 GB. Peak allocated during a policy includes the model weights, the FP16 context copy kept for compression and one dequantized layer at a time; packed storage (serialized bytes) is therefore NOT the allocated GPU memory.

| policy | context prefill s (shared) | scoring s | compress s | suffix prefill s | decode s | decode ms/token | context bytes MB (serialized) | live cache MB at end | shared suffix+generated FP16 MB | peak allocated GB |
|---|---|---|---|---|---|---|---|---|---|---|
| FP16 reference | 2.391 | 0 | 0 | 0.09575 | 0.2915 | 48.59 | 107.4 |  |  |  |
| sink+recent FP16 eviction | 2.391 | 0 | 0.008158 | 0.04884 | 0.2529 | 42.14 | 30.68 | 31.73 | 1.057 | 3.223 |
| question-aware FP16 eviction | 2.391 | 0.1307 | 0.009047 | 0.04585 | 0.2677 | 44.62 | 30.67 | 31.73 | 1.057 | 3.224 |
| INT4 token-wise K+V | 2.391 | 0 | 0.03609 | 0.07358 | 0.8799 | 73.32 | 30.68 | 31.29 | 1.221 | 3.265 |
| INT4 channel-K / token-V | 2.391 | 0 | 0.03575 | 0.06504 | 0.3811 | 63.52 | 30.68 | 31.1 | 1.057 | 3.265 |
| hybrid FP16 + INT2 | 2.391 | 0.1307 | 0.1077 | 0.07609 | 0.3995 | 66.59 | 29.94 | 31 | 1.057 | 3.261 |
| 100% kept (edit path) | 2.391 | 0 | 0.002266 | 0.05408 | 0.3037 | 50.62 | 107.4 | 108.5 | 1.057 | 3.477 |

### C3 reconstruction errors (mean over prompts)

| policy | K rel. Frobenius error | V rel. Frobenius error | note |
|---|---|---|---|
| INT4 token-wise K+V | 0.1479 | 0.0989 | quantized context part only |
| INT4 channel-K / token-V | 0.0068 | 0.0989 | quantized context part only |
| hybrid FP16 + INT2 | 0.0340 | 0.4948 | quantized context part only (INT2 positions) |

C4 hybrid allocation: FP16 positions 388-754 (mean 568) incl. 8 sink + 64 recent, the rest INT2 in complete 64-token groups; question-aware selection cost = scoring 0.131 s + build 0.108 s per prompt (gather/reorder included).

### C5 packed-cache encode / decode benchmark (median over timed reps after warm-up; ms)

Pack = quantize + bit-pack the whole cache (28 layers); unpack = dequantize all layers; decode step = one batched forward for one new token with the FP16 cache vs the packed cache dequantized layer by layer before SDPA.

| L | B | variant | status | serialized MB | pack ms | unpack ms | decode step ms | decode step std | step extra alloc GB | reps |
|---|---|---|---|---|---|---|---|---|---|---|
| 2048 | 1 | fp16 | ok | 56.000 |  |  | 66.279 | 10.558 | 0.080 | 2 |
| 2048 | 1 | int4_token | ok | 15.750 | 41.152 | 29.455 | 81.429 | 1.561 | 0.043 | 2 |
| 2048 | 1 | int4_kivi | ok | 15.750 | 38.744 | 19.459 | 101.674 | 11.396 | 0.043 | 2 |
| 2048 | 1 | int2_kivi_lowbit_part | ok | 8.750 | 47.702 | 26.320 | 108.940 | 25.622 | 0.043 | 2 |
| 2048 | 8 | fp16 | ok | 448.000 |  |  | 115.635 | 5.751 | 0.314 | 2 |
| 2048 | 8 | int4_token | ok | 126.000 | 66.505 | 40.121 | 145.051 | 0.231 | 0.329 | 2 |
| 2048 | 8 | int4_kivi | ok | 126.000 | 71.567 | 42.818 | 152.262 | 1.474 | 0.329 | 2 |
| 2048 | 8 | int2_kivi_lowbit_part | ok | 70.000 | 70.391 | 45.291 | 161.776 | 3.284 | 0.329 | 2 |
| 4096 | 1 | fp16 | ok | 112.000 |  |  | 67.774 | 13.367 | 0.078 | 2 |
| 4096 | 1 | int4_token | ok | 31.500 | 38.028 | 18.864 | 105.328 | 28.477 | 0.082 | 2 |
| 4096 | 1 | int4_kivi | ok | 31.500 | 55.205 | 19.081 | 106.344 | 24.471 | 0.082 | 2 |
| 4096 | 1 | int2_kivi_lowbit_part | ok | 17.500 | 48.534 | 26.660 | 92.492 | 0.952 | 0.082 | 2 |
| 4096 | 8 | fp16 | ok | 896.000 |  |  | 222.246 | 1.550 | 0.627 | 2 |
| 4096 | 8 | int4_token | ok | 252.000 | 134.184 | 74.462 | 295.134 | 0.163 | 0.659 | 2 |
| 4096 | 8 | int4_kivi | ok | 252.000 | 137.513 | 86.312 | 308.633 | 1.514 | 0.659 | 2 |
| 4096 | 8 | int2_kivi_lowbit_part | ok | 140.000 | 133.228 | 91.426 | 313.601 | 1.590 | 0.659 | 2 |

### Aligned generations (selection rule: case index 00 of every (length, position) cell with 2 distractors (6 prompts))

| id | gold | policy | output | pred | correct |
|---|---|---|---|---|---|
| KV-2048-end-2-00 | 99331 | FP16 reference | 99331 | 99331 | True |
| KV-2048-end-2-00 | 99331 | sink+recent FP16 eviction | 99331 | 99331 | True |
| KV-2048-end-2-00 | 99331 | question-aware FP16 eviction | 99331 | 99331 | True |
| KV-2048-end-2-00 | 99331 | INT4 token-wise K+V | 8845 warehouse river river river airport | None | False |
| KV-2048-end-2-00 | 99331 | INT4 channel-K / token-V | 99331 | 99331 | True |
| KV-2048-end-2-00 | 99331 | hybrid FP16 + INT2 | 99331 | 99331 | True |
| KV-2048-end-2-00 | 99331 | 100% kept (edit path) | 99331 | 99331 | True |
| KV-2048-middle-2-00 | 49115 | FP16 reference | 49115 | 49115 | True |
| KV-2048-middle-2-00 | 49115 | sink+recent FP16 eviction | 12345 | 12345 | False |
| KV-2048-middle-2-00 | 49115 | question-aware FP16 eviction | 49115 | 49115 | True |
| KV-2048-middle-2-00 | 49115 | INT4 token-wise K+V |  river river     river  river  river  | None | False |
| KV-2048-middle-2-00 | 49115 | INT4 channel-K / token-V | 49115 | 49115 | True |
| KV-2048-middle-2-00 | 49115 | hybrid FP16 + INT2 | 49115 | 49115 | True |
| KV-2048-middle-2-00 | 49115 | 100% kept (edit path) | 49115 | 49115 | True |
| KV-2048-start-2-00 | 68251 | FP16 reference | 68251 | 68251 | True |
| KV-2048-start-2-00 | 68251 | sink+recent FP16 eviction | 12345 | 12345 | False |
| KV-2048-start-2-00 | 68251 | question-aware FP16 eviction | 68251 | 68251 | True |
| KV-2048-start-2-00 | 68251 | INT4 token-wise K+V |   warehouse  river river river  warehous | None | False |
| KV-2048-start-2-00 | 68251 | INT4 channel-K / token-V | 68251 | 68251 | True |
| KV-2048-start-2-00 | 68251 | hybrid FP16 + INT2 | 68251 | 68251 | True |
| KV-2048-start-2-00 | 68251 | 100% kept (edit path) | 68251 | 68251 | True |
| KV-4096-end-2-00 | 26084 | FP16 reference | 26084 | 26084 | True |
| KV-4096-end-2-00 | 26084 | sink+recent FP16 eviction | 26084 | 26084 | True |
| KV-4096-end-2-00 | 26084 | question-aware FP16 eviction | 26084 | 26084 | True |
| KV-4096-end-2-00 | 26084 | INT4 token-wise K+V |      warehouse warehouse river  river884 | None | False |
| KV-4096-end-2-00 | 26084 | INT4 channel-K / token-V | 26084 | 26084 | True |
| KV-4096-end-2-00 | 26084 | hybrid FP16 + INT2 | 26084 | 26084 | True |
| KV-4096-end-2-00 | 26084 | 100% kept (edit path) | 26084 | 26084 | True |
| KV-4096-middle-2-00 | 89891 | FP16 reference | 89891 | 89891 | True |
| KV-4096-middle-2-00 | 89891 | sink+recent FP16 eviction | 12345 | 12345 | False |
| KV-4096-middle-2-00 | 89891 | question-aware FP16 eviction | 89891 | 89891 | True |
| KV-4096-middle-2-00 | 89891 | INT4 token-wise K+V |  warehouse  warehouse warehouse warehous | None | False |
| KV-4096-middle-2-00 | 89891 | INT4 channel-K / token-V | 89891 | 89891 | True |
| KV-4096-middle-2-00 | 89891 | hybrid FP16 + INT2 | 89891 | 89891 | True |
| KV-4096-middle-2-00 | 89891 | 100% kept (edit path) | 89891 | 89891 | True |
| KV-4096-start-2-00 | 17679 | FP16 reference | 17679 | 17679 | True |
| KV-4096-start-2-00 | 17679 | sink+recent FP16 eviction | 12345 | 12345 | False |
| KV-4096-start-2-00 | 17679 | question-aware FP16 eviction | 17679 | 17679 | True |
| KV-4096-start-2-00 | 17679 | INT4 token-wise K+V |     river river  river  river 11 | None | False |
| KV-4096-start-2-00 | 17679 | INT4 channel-K / token-V | 17679 | 17679 | True |
| KV-4096-start-2-00 | 17679 | hybrid FP16 + INT2 | 17679 | 17679 | True |
| KV-4096-start-2-00 | 17679 | 100% kept (edit path) | 17679 | 17679 | True |

Token-selection masks and evidence spans: `c_selection_masks.png`; per-token selection shares in `results/task2/c/qualitative/<id>.json`.

Figures: `c_accuracy_breakdowns.png`, `c_encode_decode_bench.png`, `c_selection_masks.png`.

