# Task 2 Part C summary (task2)

Every number below is read from files under `results/task2/c/`; regenerate with `python -m pa4.task2.aggregate c`.

## Part C - KV-cache compression of Qwen2.5-1.5B-Instruct (FP16, SDPA)

180 prompts (2 lengths x 3 evidence positions x 3 distractor counts x 10). Actual encoded lengths (chat template): context 2605-5243 tokens, question suffix 33-34, total 2639-5277. FP16 reference correct on 180/180.

### C1 full-precision cache validation

Split = context prefill then suffix on the cache; keep-all = 100 % retention through the cache-editing path (gather + logical rotary positions + physical cache positions) followed by greedy decoding, compared token by token with `model.generate` (greedy, repetition_penalty 1.0); evicted vs masked-full = keep 8 sink + 64 recent + every 3rd position, compared with one full forward whose 4D mask hides the same keys from the suffix; the last column uses physical instead of original rotary positions (must differ).

| id | L ctx | split vs full max abs dlogit | split vs full argmax agree | keep-all == model.generate | keep-all post-prefill max abs d | all finite | evicted vs masked-full max abs d | evicted argmax agree | physical len | wrong (physical) positions max abs d |
|---|---|---|---|---|---|---|---|---|---|---|
| KV-2048-start-0-00 | 2633 | 0.08203 | 1 | True | 0.007812 | True | 0.0957 | 1 | 960 | 14.87 |
| KV-2048-start-2-00 | 2639 | 0.09375 | 1 | True | 0.007812 | True | 0.1914 | 1 | 962 | 18.11 |
| KV-2048-start-8-00 | 2607 | 0.07812 | 1 | True | 0.003906 | True | 0.09863 | 1 | 951 | 12.15 |
| KV-2048-middle-0-00 | 2642 | 0.09375 | 1 | True | 0.007812 | True | 0.1016 | 1 | 963 | 19.2 |
| KV-2048-middle-2-00 | 2635 | 0.1328 | 1 | True | 0.007812 | True | 0.09766 | 1 | 960 | 14.03 |
| KV-2048-middle-8-00 | 2613 | 0.1445 | 1 | True | 0.01562 | True | 0.1045 | 1 | 953 | 13.79 |
| KV-2048-end-0-00 | 2638 | 0.1016 | 1 | True | 0.007812 | True | 0.127 | 1 | 960 | 15.84 |
| KV-2048-end-2-00 | 2628 | 0.1016 | 1 | True | 0.007812 | True | 0.08643 | 1 | 957 | 13.25 |
| KV-2048-end-8-00 | 2614 | 0.1113 | 1 | True | 0.007812 | True | 0.1143 | 1 | 952 | 22.84 |
| KV-4096-start-0-00 | 5217 | 0.1016 | 1 | True | 0.007812 | True | 0.1138 | 1 | 1821 | 26.43 |
| KV-4096-start-2-00 | 5214 | 0.09375 | 1 | True | 0.007812 | True | 0.1211 | 1 | 1820 | 20.65 |
| KV-4096-start-8-00 | 5201 | 0.1328 | 1 | True | 0.007812 | True | 0.09961 | 1 | 1816 | 14.98 |
| KV-4096-middle-0-00 | 5212 | 0.09766 | 1 | True | 0.007812 | True | 0.1133 | 1 | 1819 | 17.84 |
| KV-4096-middle-2-00 | 5234 | 0.1172 | 1 | True | 0.003906 | True | 0.1484 | 1 | 1827 | 20.59 |
| KV-4096-middle-8-00 | 5209 | 0.0874 | 1 | True | 0.007812 | True | 0.1328 | 1 | 1818 | 18.77 |
| KV-4096-end-0-00 | 5233 | 0.1094 | 0.9697 | True | 0.007812 | True | 0.1133 | 1 | 1825 | 20.37 |
| KV-4096-end-2-00 | 5217 | 0.1133 | 1 | True | 0.007812 | True | 0.1328 | 1 | 1820 | 19.93 |
| KV-4096-end-8-00 | 5201 | 0.1074 | 1 | True | 0.007812 | True | 0.1309 | 1 | 1815 | 15 |

Keep-all policy on all 180 prompts: generations identical to FP16 on 180/180, max post-prefill KL 0.00e+00, all logits finite: True.

### C1 full-cache (FP16) retrieval accuracy per cell (10 prompts each; descriptive)

| target_tokens | position | 0 | 2 | 8 |
|---|---|---|---|---|
| 2048 | end | 1.00 | 1.00 | 1.00 |
| 2048 | middle | 1.00 | 1.00 | 1.00 |
| 2048 | start | 1.00 | 1.00 | 1.00 |
| 4096 | end | 1.00 | 1.00 | 1.00 |
| 4096 | middle | 1.00 | 1.00 | 1.00 |
| 4096 | start | 1.00 | 1.00 | 1.00 |

### C2-C5 matched INT4-budget table (budget = actual serialized bytes of uniform INT4 channel-K / token-V of each prompt's pre-question context cache; all 180 prompts)

Accuracy = exact match of the extracted 5-digit code (greedy, <= 12 new tokens); acc given FP16 correct conditions on the unchanged model being right (unconditional accuracy keeps every prompt). NLLs are teacher-forced sums over the 5 code tokens; KL(P_FP16 || P_policy) over the full vocabulary, post-prefill = at the first answer position, teacher-forced = mean over the 5 gold-code positions. Evidence retained = fraction of gold-evidence tokens kept in FP16, averaged over layers x KV heads (evaluation only; never given to a policy).

| policy | accuracy | acc given FP16 correct | gold-code NLL (sum, nats) | FP16-answer NLL | post-prefill KL | teacher-forced KL | evidence retained (FP16) | context bytes / FP16 (mean) | min | max | <= budget (all) | FP16 positions (mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FP16 reference | 1 | 1 | 0.00496 | 0.00496 | 0 | 0 |  | 1 | 1 | 1 | - |  |
| sink+recent FP16 eviction | 0.3333 | 0.3333 | 9.163 | 9.163 | 2.098 | 1.83 | 0.3333 | 0.2869 | 0.2812 | 0.2977 | True | 1124 |
| question-aware FP16 eviction | 0.9833 | 0.9833 | 0.03792 | 0.03792 | 0.0006199 | 0.00684 | 0.9363 | 0.2869 | 0.2812 | 0.2973 | True | 1119 |
| INT4 token-wise K+V | 0 | 0 | 22.06 | 22.06 | 5.591 | 4.409 |  | 0.2869 | 0.2812 | 0.2977 | True |  |
| INT4 channel-K / token-V | 1 | 1 | 0.008217 | 0.008217 | 0.002365 | 0.0004743 |  | 0.2869 | 0.2812 | 0.2977 | True |  |
| hybrid FP16 + INT2 | 0.9944 | 0.9944 | 0.02036 | 0.02036 | 0.004004 | 0.002852 | 0.8804 | 0.2786 | 0.2726 | 0.2871 | True | 562.3 |
| 100% kept (edit path) | 1 | 1 | 0.00496 | 0.00496 | 0 | 0 |  | 1 | 1 | 1 | - |  |

### Paired bootstrap over prompts (10,000 resamples, percentile 95% CI, seed 6304)

| comparison | metric | diff | 95% CI low | 95% CI high | n prompts |
|---|---|---|---|---|---|
| sink+recent FP16 eviction - FP16 reference | accuracy (pp) | -66.667 | -73.333 | -60.000 | 180 |
| sink+recent FP16 eviction - FP16 reference | gold NLL (nats) | 9.158 | 8.192 | 10.137 | 180 |
| sink+recent FP16 eviction - FP16, given FP16 correct | accuracy (pp) | -66.667 | -73.333 | -60.000 | 180 |
| question-aware FP16 eviction - FP16 reference | accuracy (pp) | -1.667 | -3.889 | 0.000 | 180 |
| question-aware FP16 eviction - FP16 reference | gold NLL (nats) | 0.033 | -0.000 | 0.079 | 180 |
| question-aware FP16 eviction - FP16, given FP16 correct | accuracy (pp) | -1.667 | -3.889 | 0.000 | 180 |
| INT4 token-wise K+V - FP16 reference | accuracy (pp) | -100.000 | -100.000 | -100.000 | 180 |
| INT4 token-wise K+V - FP16 reference | gold NLL (nats) | 22.051 | 21.413 | 22.718 | 180 |
| INT4 token-wise K+V - FP16, given FP16 correct | accuracy (pp) | -100.000 | -100.000 | -100.000 | 180 |
| INT4 channel-K / token-V - FP16 reference | accuracy (pp) | 0.000 | 0.000 | 0.000 | 180 |
| INT4 channel-K / token-V - FP16 reference | gold NLL (nats) | 0.003 | 0.002 | 0.005 | 180 |
| INT4 channel-K / token-V - FP16, given FP16 correct | accuracy (pp) | 0.000 | 0.000 | 0.000 | 180 |
| hybrid FP16 + INT2 - FP16 reference | accuracy (pp) | -0.556 | -1.667 | 0.000 | 180 |
| hybrid FP16 + INT2 - FP16 reference | gold NLL (nats) | 0.015 | 0.002 | 0.039 | 180 |
| hybrid FP16 + INT2 - FP16, given FP16 correct | accuracy (pp) | -0.556 | -1.667 | 0.000 | 180 |
| question-aware FP16 eviction - sink+recent FP16 eviction | accuracy (pp) | 65.000 | 57.778 | 71.667 | 180 |
| question-aware FP16 eviction - sink+recent FP16 eviction | gold NLL (nats) | -9.125 | -10.101 | -8.161 | 180 |
| INT4 channel-K / token-V - INT4 token-wise K+V | accuracy (pp) | 100.000 | 100.000 | 100.000 | 180 |
| INT4 channel-K / token-V - INT4 token-wise K+V | gold NLL (nats) | -22.048 | -22.715 | -21.409 | 180 |
| hybrid FP16 + INT2 - question-aware FP16 eviction | accuracy (pp) | 1.111 | 0.000 | 2.778 | 180 |
| hybrid FP16 + INT2 - question-aware FP16 eviction | gold NLL (nats) | -0.018 | -0.049 | 0.006 | 180 |
| hybrid FP16 + INT2 - INT4 channel-K / token-V | accuracy (pp) | -0.556 | -1.667 | 0.000 | 180 |
| hybrid FP16 + INT2 - INT4 channel-K / token-V | gold NLL (nats) | 0.012 | -0.001 | 0.035 | 180 |
| hybrid FP16 + INT2 - sink+recent FP16 eviction | accuracy (pp) | 66.111 | 59.444 | 72.778 | 180 |
| hybrid FP16 + INT2 - sink+recent FP16 eviction | gold NLL (nats) | -9.143 | -10.119 | -8.174 | 180 |

### Breakdown by context length, evidence position and distractor count (accuracy; evidence retained)

| factor | level | n | FP16 reference | sink+recent FP16 eviction | question-aware FP16 eviction | INT4 token-wise K+V | INT4 channel-K / token-V | hybrid FP16 + INT2 | evid. sink_recent | evid. question_aware | evid. hybrid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| target_tokens | 2048 | 90 | 1.000 | 0.333 | 0.978 | 0.000 | 1.000 | 0.989 | 0.333 | 0.928 | 0.858 |
| target_tokens | 4096 | 90 | 1.000 | 0.333 | 0.989 | 0.000 | 1.000 | 1.000 | 0.333 | 0.945 | 0.902 |
| position | end | 60 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.981 | 0.944 |
| position | middle | 60 | 1.000 | 0.000 | 0.950 | 0.000 | 1.000 | 0.983 | 0.000 | 0.918 | 0.847 |
| position | start | 60 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.910 | 0.851 |
| distractors | 0 | 60 | 1.000 | 0.333 | 1.000 | 0.000 | 1.000 | 1.000 | 0.333 | 0.947 | 0.913 |
| distractors | 2 | 60 | 1.000 | 0.333 | 0.983 | 0.000 | 1.000 | 1.000 | 0.333 | 0.940 | 0.890 |
| distractors | 8 | 60 | 1.000 | 0.333 | 0.967 | 0.000 | 1.000 | 0.983 | 0.333 | 0.922 | 0.839 |

### Systems cost per prompt (means; seconds, CUDA-synchronised)

Context prefill peak allocated memory (shared by all policies; eviction after prefill cannot reduce it): 4.93 GB. Peak allocated during a policy includes the model weights, the FP16 context copy kept for compression and one dequantized layer at a time; packed storage (serialized bytes) is therefore NOT the allocated GPU memory.

| policy | context prefill s (shared) | scoring s | compress s | suffix prefill s | decode s | decode ms/token | context bytes MB (serialized) | live cache MB at end | shared suffix+generated FP16 MB | peak allocated GB |
|---|---|---|---|---|---|---|---|---|---|---|
| FP16 reference | 2.782 | 0 | 0 | 0.05692 | 0.2295 | 38.26 | 107.3 |  |  |  |
| sink+recent FP16 eviction | 2.782 | 0 | 0.004417 | 0.0384 | 0.192 | 31.76 | 30.73 | 31.79 | 1.058 | 3.222 |
| question-aware FP16 eviction | 2.782 | 0.07798 | 0.005538 | 0.03796 | 0.1905 | 31.75 | 30.73 | 31.78 | 1.057 | 3.223 |
| INT4 token-wise K+V | 2.782 | 0 | 0.02702 | 0.05276 | 0.7155 | 59.62 | 30.73 | 31.21 | 1.221 | 3.265 |
| INT4 channel-K / token-V | 2.782 | 0 | 0.02785 | 0.05432 | 0.3111 | 51.84 | 30.73 | 31.15 | 1.057 | 3.264 |
| hybrid FP16 + INT2 | 2.782 | 0.07798 | 0.04026 | 0.05806 | 0.3064 | 51.06 | 29.79 | 30.85 | 1.057 | 3.266 |
| 100% kept (edit path) | 2.782 | 0 | 0.001983 | 0.04022 | 0.2291 | 38.18 | 107.3 | 108.3 | 1.057 | 3.476 |

### C3 reconstruction errors (mean over prompts)

| policy | K rel. Frobenius error | V rel. Frobenius error | note |
|---|---|---|---|
| INT4 token-wise K+V | 0.1479 | 0.0988 | quantized context part only |
| INT4 channel-K / token-V | 0.0068 | 0.0988 | quantized context part only |
| hybrid FP16 + INT2 | 0.0341 | 0.4946 | quantized context part only (INT2 positions) |

C4 hybrid allocation: FP16 positions 365-763 (mean 562) incl. 8 sink + 64 recent, the rest INT2 in complete 64-token groups; question-aware selection cost = scoring 0.078 s + build 0.040 s per prompt (gather/reorder included).

### C5 packed-cache encode / decode benchmark (median over timed reps after warm-up; ms)

Pack = quantize + bit-pack the whole cache (28 layers); unpack = dequantize all layers; decode step = one batched forward for one new token with the FP16 cache vs the packed cache dequantized layer by layer before SDPA.

| L | B | variant | status | serialized MB | pack ms | unpack ms | decode step ms | decode step std | step extra alloc GB | reps |
|---|---|---|---|---|---|---|---|---|---|---|
| 2048 | 1 | fp16 | ok | 56.000 |  |  | 37.351 | 3.848 | 0.080 | 10 |
| 2048 | 1 | int4_token | ok | 15.750 | 21.745 | 11.301 | 52.663 | 3.659 | 0.043 | 10 |
| 2048 | 1 | int4_kivi | ok | 15.750 | 22.328 | 11.297 | 52.870 | 9.326 | 0.043 | 10 |
| 2048 | 1 | int2_kivi_lowbit_part | ok | 8.750 | 25.796 | 14.927 | 56.219 | 0.724 | 0.043 | 10 |
| 2048 | 8 | fp16 | ok | 448.000 |  |  | 106.944 | 0.084 | 0.314 | 10 |
| 2048 | 8 | int4_token | ok | 126.000 | 64.434 | 36.954 | 143.945 | 0.093 | 0.329 | 10 |
| 2048 | 8 | int4_kivi | ok | 126.000 | 66.619 | 41.620 | 148.760 | 0.085 | 0.329 | 10 |
| 2048 | 8 | int2_kivi_lowbit_part | ok | 70.000 | 65.036 | 44.713 | 151.935 | 0.081 | 0.329 | 10 |
| 4096 | 1 | fp16 | ok | 112.000 |  |  | 43.748 | 0.141 | 0.078 | 10 |
| 4096 | 1 | int4_token | ok | 31.500 | 21.250 | 11.085 | 52.656 | 0.686 | 0.082 | 10 |
| 4096 | 1 | int4_kivi | ok | 31.500 | 22.822 | 11.745 | 53.632 | 0.563 | 0.082 | 10 |
| 4096 | 1 | int2_kivi_lowbit_part | ok | 17.500 | 26.445 | 15.805 | 55.298 | 1.157 | 0.082 | 10 |
| 4096 | 8 | fp16 | ok | 896.000 |  |  | 219.237 | 0.131 | 0.627 | 10 |
| 4096 | 8 | int4_token | ok | 252.000 | 130.069 | 74.031 | 293.247 | 0.123 | 0.659 | 10 |
| 4096 | 8 | int4_kivi | ok | 252.000 | 134.079 | 84.763 | 304.564 | 0.214 | 0.659 | 10 |
| 4096 | 8 | int2_kivi_lowbit_part | ok | 140.000 | 131.311 | 90.253 | 310.265 | 0.097 | 0.659 | 10 |

### Aligned generations (selection rule: case index 00 of every (length, position) cell with 2 distractors (6 prompts))

| id | gold | policy | output | pred | correct |
|---|---|---|---|---|---|
| KV-2048-end-2-00 | 99331 | FP16 reference | 99331 | 99331 | True |
| KV-2048-end-2-00 | 99331 | sink+recent FP16 eviction | 99331 | 99331 | True |
| KV-2048-end-2-00 | 99331 | question-aware FP16 eviction | 99331 | 99331 | True |
| KV-2048-end-2-00 | 99331 | INT4 token-wise K+V | 8845 warehouse river river river airport |  | False |
| KV-2048-end-2-00 | 99331 | INT4 channel-K / token-V | 99331 | 99331 | True |
| KV-2048-end-2-00 | 99331 | hybrid FP16 + INT2 | 99331 | 99331 | True |
| KV-2048-end-2-00 | 99331 | 100% kept (edit path) | 99331 | 99331 | True |
| KV-2048-middle-2-00 | 49115 | FP16 reference | 49115 | 49115 | True |
| KV-2048-middle-2-00 | 49115 | sink+recent FP16 eviction | 12345 | 12345 | False |
| KV-2048-middle-2-00 | 49115 | question-aware FP16 eviction | 49115 | 49115 | True |
| KV-2048-middle-2-00 | 49115 | INT4 token-wise K+V |  river river     river  river  river  |  | False |
| KV-2048-middle-2-00 | 49115 | INT4 channel-K / token-V | 49115 | 49115 | True |
| KV-2048-middle-2-00 | 49115 | hybrid FP16 + INT2 | 49115 | 49115 | True |
| KV-2048-middle-2-00 | 49115 | 100% kept (edit path) | 49115 | 49115 | True |
| KV-2048-start-2-00 | 68251 | FP16 reference | 68251 | 68251 | True |
| KV-2048-start-2-00 | 68251 | sink+recent FP16 eviction | 12345 | 12345 | False |
| KV-2048-start-2-00 | 68251 | question-aware FP16 eviction | 68251 | 68251 | True |
| KV-2048-start-2-00 | 68251 | INT4 token-wise K+V |   warehouse  river river river  warehous |  | False |
| KV-2048-start-2-00 | 68251 | INT4 channel-K / token-V | 68251 | 68251 | True |
| KV-2048-start-2-00 | 68251 | hybrid FP16 + INT2 | 68251 | 68251 | True |
| KV-2048-start-2-00 | 68251 | 100% kept (edit path) | 68251 | 68251 | True |
| KV-4096-end-2-00 | 26084 | FP16 reference | 26084 | 26084 | True |
| KV-4096-end-2-00 | 26084 | sink+recent FP16 eviction | 26084 | 26084 | True |
| KV-4096-end-2-00 | 26084 | question-aware FP16 eviction | 26084 | 26084 | True |
| KV-4096-end-2-00 | 26084 | INT4 token-wise K+V |      warehouse warehouse river  river884 |  | False |
| KV-4096-end-2-00 | 26084 | INT4 channel-K / token-V | 26084 | 26084 | True |
| KV-4096-end-2-00 | 26084 | hybrid FP16 + INT2 | 26084 | 26084 | True |
| KV-4096-end-2-00 | 26084 | 100% kept (edit path) | 26084 | 26084 | True |
| KV-4096-middle-2-00 | 89891 | FP16 reference | 89891 | 89891 | True |
| KV-4096-middle-2-00 | 89891 | sink+recent FP16 eviction | 12345 | 12345 | False |
| KV-4096-middle-2-00 | 89891 | question-aware FP16 eviction | 89891 | 89891 | True |
| KV-4096-middle-2-00 | 89891 | INT4 token-wise K+V |  warehouse  warehouse warehouse warehous |  | False |
| KV-4096-middle-2-00 | 89891 | INT4 channel-K / token-V | 89891 | 89891 | True |
| KV-4096-middle-2-00 | 89891 | hybrid FP16 + INT2 | 89891 | 89891 | True |
| KV-4096-middle-2-00 | 89891 | 100% kept (edit path) | 89891 | 89891 | True |
| KV-4096-start-2-00 | 17679 | FP16 reference | 17679 | 17679 | True |
| KV-4096-start-2-00 | 17679 | sink+recent FP16 eviction | 12345 | 12345 | False |
| KV-4096-start-2-00 | 17679 | question-aware FP16 eviction | 17679 | 17679 | True |
| KV-4096-start-2-00 | 17679 | INT4 token-wise K+V |     river river  river  river 11 |  | False |
| KV-4096-start-2-00 | 17679 | INT4 channel-K / token-V | 17679 | 17679 | True |
| KV-4096-start-2-00 | 17679 | hybrid FP16 + INT2 | 17679 | 17679 | True |
| KV-4096-start-2-00 | 17679 | 100% kept (edit path) | 17679 | 17679 | True |

Token-selection masks and evidence spans: `c_selection_masks.png`; per-token selection shares in `results/task2/c/qualitative/<id>.json`.

Figures: `c_accuracy_breakdowns.png`, `c_encode_decode_bench.png`, `c_selection_masks.png`.

