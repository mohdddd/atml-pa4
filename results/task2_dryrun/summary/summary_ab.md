# Task 2 Parts A + B summary (task2_dryrun)

Every number below is read from files under `results/task2_dryrun/`; regenerate with `python -m pa4.task2.aggregate a b`.

## Part A - exact attention operators

### A1-A3 output and gradient error vs the dense FP32 reference (B=2, H=4, d=64)
Reference = dense FP32 on the same (dtype-rounded) inputs; `fwd` rows = forward-only reference (FP32 backward reference infeasible on the GPU). Errors = max |x - ref|; rel = ||x - ref||_F / ||ref||_F.

| dtype | L | method | reference | status | out_max_abs | out_rel_fro | dq_max_abs | dk_max_abs | dv_max_abs | sdpa_backend |
|---|---|---|---|---|---|---|---|---|---|---|
| float16 | 256 | dense | fwdbwd | ok | 0.001127 | 0.0004134 | 0.001561 | 0.001396 | 0.001812 |  |
| float16 | 256 | tiled_autograd | fwdbwd | ok | 0.001841 | 0.0004384 | 0.001361 | 0.002568 | 0.00251 |  |
| float16 | 256 | tiled_recompute | fwdbwd | ok | 0.001841 | 0.0004384 | 0.001937 | 0.001933 | 0.002265 |  |
| float16 | 256 | sdpa | fwdbwd | ok | 0.000912 | 0.0002425 | 0.002324 | 0.001951 | 0.001641 | efficient |
| float32 | 256 | dense | fwdbwd | ok | 0 | 0 | 0 | 0 | 0 |  |
| float32 | 256 | tiled_autograd | fwdbwd | ok | 5.364e-07 | 1.848e-07 | 7.153e-07 | 1.907e-06 | 2.623e-06 |  |
| float32 | 256 | tiled_recompute | fwdbwd | ok | 5.364e-07 | 1.848e-07 | 8.345e-07 | 1.431e-06 | 2.623e-06 |  |
| float32 | 256 | sdpa | fwdbwd | ok | 6.557e-07 | 2.09e-07 | 8.345e-07 | 2.146e-06 | 2.861e-06 | efficient |
| float16 | 1024 | dense | fwdbwd | ok | 0.001582 | 0.0004458 | 0.00163 | 0.001801 | 0.002079 |  |
| float16 | 1024 | tiled_autograd | fwdbwd | ok | 0.001531 | 0.00047 | 0.00163 | 0.002235 | 0.002411 |  |
| float16 | 1024 | tiled_recompute | fwdbwd | ok | 0.001531 | 0.00047 | 0.003231 | 0.003754 | 0.002079 |  |
| float16 | 1024 | sdpa | fwdbwd | ok | 0.001085 | 0.0002474 | 0.001311 | 0.001717 | 0.002079 | efficient |
| float32 | 1024 | dense | fwdbwd | ok | 0 | 0 | 0 | 0 | 0 |  |
| float32 | 1024 | tiled_autograd | fwdbwd | ok | 5.662e-07 | 2.824e-07 | 7.153e-07 | 4.768e-06 | 5.96e-06 |  |
| float32 | 1024 | tiled_recompute | fwdbwd | ok | 5.662e-07 | 2.824e-07 | 1.681e-06 | 5.722e-06 | 5.96e-06 |  |
| float32 | 1024 | sdpa | fwdbwd | ok | 5.662e-07 | 3.491e-07 | 1.681e-06 | 5.96e-06 | 6.199e-06 | efficient |
| float16 | 8192 | dense | fwd | skipped_infeasible |  |  |  |  |  |  |
| float16 | 8192 | tiled_autograd | fwd | ok | 0.001238 | 0.0005074 |  |  |  |  |
| float16 | 8192 | tiled_recompute | fwd | ok | 0.001238 | 0.0005074 |  |  |  |  |
| float16 | 8192 | sdpa | fwd | ok | 0.00102 | 0.0002596 |  |  |  | efficient |
| float32 | 8192 | dense | fwd | skipped_infeasible |  |  |  |  |  |  |
| float32 | 8192 | tiled_autograd | fwd | ok | 6.557e-07 | 6.106e-07 |  |  |  |  |
| float32 | 8192 | tiled_recompute | fwd | ok | 6.557e-07 | 6.106e-07 |  |  |  |  |
| float32 | 8192 | sdpa | fwd | ok | 9.537e-07 | 8.329e-07 |  |  |  | efficient |

### A2 tiled attention across tile sizes (block_q, block_k), dtypes and a length that is not a tile multiple

| dtype | L | backward | tile_shapes | out_max_abs_worst | grad_max_abs_worst |
|---|---|---|---|---|---|
| float16 | 256 | autograd | 6 | 0.001489 | 0.001344 |
| float16 | 256 | recompute | 6 | 0.001489 | 0.001906 |
| float16 | 1000 | autograd | 6 | 0.001644 | 0.001665 |
| float16 | 1000 | recompute | 6 | 0.001644 | 0.001759 |
| float32 | 256 | autograd | 6 | 5.96e-07 | 1.073e-06 |
| float32 | 256 | recompute | 6 | 5.96e-07 | 8.941e-07 |
| float32 | 1000 | autograd | 6 | 9.537e-07 | 9.537e-07 |
| float32 | 1000 | recompute | 6 | 9.537e-07 | 9.537e-07 |

Largest intermediate of the tiled forward = one score tile per (batch, head): block_q x block_k elements (vs L x L for dense). The autograd backward stores every tile's intermediates (see memory table); the recompute backward keeps only O, the row log-sum-exp and the inputs. Neither is a fused FlashAttention kernel.

### A1 causality (keys/values at positions > t replaced by 10 x N(0,1))

| dtype | L | t | method | max_abs_change_rows_le_t | max_abs_change_rows_gt_t |
|---|---|---|---|---|---|
| float16 | 1024 | 512 | dense | 0 | 41.47 |
| float16 | 1024 | 512 | tiled_autograd | 0 | 41.47 |
| float16 | 1024 | 512 | tiled_recompute | 0 | 41.47 |
| float16 | 1024 | 512 | sdpa | 0 | 41.47 |
| float32 | 1024 | 512 | dense | 0 | 41.46 |
| float32 | 1024 | 512 | tiled_autograd | 0 | 41.46 |
| float32 | 1024 | 512 | tiled_recompute | 0 | 41.46 |
| float32 | 1024 | 512 | sdpa | 0 | 41.46 |

### A1 edge cases (L = 1024)

All-masked rows (extra key-padding mask hides keys 0-15; dense/tiled define the output as 0):

| dtype | method | status | masked_rows_out_max_abs | masked_rows_nan_frac | other_rows_max_abs | grads_finite |
|---|---|---|---|---|---|---|
| float16 | dense | ok | 0 |  | 0.001342 | True |
| float16 | tiled_autograd | ok | 0 |  | 0.001535 | True |
| float16 | tiled_recompute | ok | 0 |  | 0.001535 | True |
| float16 | sdpa_default_boolmask | ok | 0 | 0 | 0.0006565 |  |
| float16 | sdpa_flash_boolmask | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| float16 | sdpa_efficient_boolmask | ok | 0 | 0 | 0.0006565 |  |
| float16 | sdpa_math_boolmask | ok | 0 | 0 | 0.0006107 |  |
| float16 | sdpa_cudnn_boolmask | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| float32 | dense | ok | 0 |  | 7.54e-07 | True |
| float32 | tiled_autograd | ok | 0 |  | 7.703e-07 | True |
| float32 | tiled_recompute | ok | 0 |  | 7.703e-07 | True |
| float32 | sdpa_default_boolmask | ok | 0 | 0 | 7.204e-07 |  |
| float32 | sdpa_flash_boolmask | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| float32 | sdpa_efficient_boolmask | ok | 0 | 0 | 7.204e-07 |  |
| float32 | sdpa_math_boolmask | ok | 0 | 0 | 8.136e-07 |  |
| float32 | sdpa_cudnn_boolmask | unsupported: No available kernel. Aborting execution. |  |  |  |  |

Extreme scores (Q and K multiplied by the scale; reference = FP64 dense on CPU):

| dtype | scale | method | status | out_max_abs | nan_fraction |
|---|---|---|---|---|---|
| float16 | 30 | dense | ok | 1.726 | 0 |
| float16 | 30 | tiled_autograd | ok | 1.726 | 0 |
| float16 | 30 | tiled_recompute | ok | 1.726 | 0 |
| float16 | 30 | sdpa | ok | 0.9709 | 0 |
| float16 | 300 | dense | ok |  | 0.9989 |
| float16 | 300 | tiled_autograd | ok |  | 0.9989 |
| float16 | 300 | tiled_recompute | ok |  | 0.9989 |
| float16 | 300 | sdpa | ok | 4.268 | 0 |
| float32 | 30 | dense | ok | 0.0009036 | 0 |
| float32 | 30 | tiled_autograd | ok | 0.0009036 | 0 |
| float32 | 30 | tiled_recompute | ok | 0.0009036 | 0 |
| float32 | 30 | sdpa | ok | 0.0007683 | 0 |
| float32 | 300 | dense | ok | 9.642e-05 | 0 |
| float32 | 300 | tiled_autograd | ok | 9.642e-05 | 0 |
| float32 | 300 | tiled_recompute | ok | 9.642e-05 | 0 |
| float32 | 300 | sdpa | ok | 0.0001434 | 0 |

### A3 latency and memory (CUDA-synchronised, warm-up then timed repetitions; ms; GB)

| dtype | L | method | backend | fwd_status | fwd_ms_median | fwdbwd_status | fwdbwd_ms_median | fwd_peak_alloc_gb | fwdbwd_peak_alloc_gb | fwdbwd_peak_reserved_gb | reps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| float16 | 256 | dense |  | ok | 0.9984 | ok | 2.944 | 0.02742 | 0.03182 | 0.04492 | 2 |
| float16 | 256 | tiled_autograd |  | ok | 3.955 | ok | 10.73 | 0.01992 | 0.02402 | 0.04883 | 2 |
| float16 | 256 | tiled_recompute |  | ok | 8.877 | ok | 9.232 | 0.02006 | 0.02248 | 0.04688 | 2 |
| float16 | 256 | sdpa_default | efficient | ok | 0.128 | ok | 0.6136 | 0.01782 | 0.0193 | 0.04297 | 2 |
| float16 | 256 | sdpa_flash |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float16 | 256 | sdpa_efficient | efficient | ok | 0.1832 | ok | 0.7326 | 0.01782 | 0.0193 | 0.04297 | 2 |
| float16 | 256 | sdpa_math | math | ok | 0.8114 | ok | 2.184 | 0.02417 | 0.0271 | 0.04688 | 2 |
| float16 | 256 | sdpa_cudnn |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float16 | 1024 | dense |  | ok | 4.057 | ok | 11.6 | 0.18 | 0.2445 | 0.3496 | 2 |
| float16 | 1024 | tiled_autograd |  | ok | 34.81 | ok | 206.7 | 0.02589 | 0.08058 | 0.1055 | 2 |
| float16 | 1024 | tiled_recompute |  | ok | 67.04 | ok | 99.02 | 0.02594 | 0.03543 | 0.05469 | 2 |
| float16 | 1024 | sdpa_default | efficient | ok | 0.2898 | ok | 1.541 | 0.02368 | 0.0296 | 0.05273 | 2 |
| float16 | 1024 | sdpa_flash |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float16 | 1024 | sdpa_efficient | efficient | ok | 0.348 | ok | 1.432 | 0.02368 | 0.0296 | 0.05273 | 2 |
| float16 | 1024 | sdpa_math | math | ok | 5.007 | ok | 6.941 | 0.1047 | 0.1545 | 0.1953 | 2 |
| float16 | 1024 | sdpa_cudnn |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float16 | 8192 | dense |  | ok | 207.4 | oom |  | 10.13 |  |  | 2 |
| float16 | 8192 | tiled_autograd |  | ok | 1284 | ok | 4286 | 0.08742 | 3.197 | 4.186 | 2 |
| float16 | 8192 | tiled_recompute |  | ok | 1194 | ok | 2775 | 0.08085 | 0.1724 | 1.084 | 2 |
| float16 | 8192 | sdpa_default | efficient | ok | 10.2 | ok | 34.98 | 0.07837 | 0.1257 | 1.08 | 2 |
| float16 | 8192 | sdpa_flash |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float16 | 8192 | sdpa_efficient | efficient | ok | 7.722 | ok | 32.08 | 0.07837 | 0.1257 | 1.08 | 2 |
| float16 | 8192 | sdpa_math | math | ok | 132.8 | ok | 262 | 4.883 | 8.125 | 9.08 | 2 |
| float16 | 8192 | sdpa_cudnn |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float32 | 256 | dense |  | ok | 1.336 | ok | 3.143 | 0.02913 | 0.03402 | 0.04492 | 2 |
| float32 | 256 | tiled_autograd |  | ok | 3.209 | ok | 8.834 | 0.02175 | 0.02524 | 0.05078 | 2 |
| float32 | 256 | tiled_recompute |  | ok | 3.507 | ok | 5.314 | 0.02202 | 0.02419 | 0.04883 | 2 |
| float32 | 256 | sdpa_default | efficient | ok | 0.1048 | ok | 0.6986 | 0.01978 | 0.02224 | 0.04688 | 2 |
| float32 | 256 | sdpa_flash |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float32 | 256 | sdpa_efficient | efficient | ok | 0.1435 | ok | 0.7523 | 0.01978 | 0.02224 | 0.04688 | 2 |
| float32 | 256 | sdpa_math | math | ok | 0.4993 | ok | 1.308 | 0.02442 | 0.02905 | 0.04688 | 2 |
| float32 | 256 | sdpa_cudnn |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float32 | 1024 | dense |  | ok | 3.254 | ok | 9.781 | 0.1868 | 0.2533 | 0.3242 | 2 |
| float32 | 1024 | tiled_autograd |  | ok | 22.21 | ok | 70.63 | 0.03468 | 0.08229 | 0.1094 | 2 |
| float32 | 1024 | tiled_recompute |  | ok | 20.94 | ok | 43.08 | 0.03376 | 0.04037 | 0.0625 | 2 |
| float32 | 1024 | sdpa_default | efficient | ok | 0.4545 | ok | 2.209 | 0.03149 | 0.04135 | 0.06055 | 2 |
| float32 | 1024 | sdpa_flash |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float32 | 1024 | sdpa_efficient | efficient | ok | 0.4769 | ok | 2.208 | 0.03149 | 0.04135 | 0.06055 | 2 |
| float32 | 1024 | sdpa_math | math | ok | 2.038 | ok | 3.817 | 0.1057 | 0.1624 | 0.1855 | 2 |
| float32 | 1024 | sdpa_cudnn |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float32 | 8192 | dense |  | ok | 201.5 | oom |  | 10.19 |  |  | 2 |
| float32 | 8192 | tiled_autograd |  | ok | 1098 | ok | 3966 | 0.1577 | 2.776 | 4.709 | 2 |
| float32 | 8192 | tiled_recompute |  | ok | 1233 | ok | 2299 | 0.1433 | 0.2039 | 2.107 | 2 |
| float32 | 8192 | sdpa_default | efficient | ok | 34.18 | ok | 101.1 | 0.1409 | 0.2197 | 2.104 | 2 |
| float32 | 8192 | sdpa_flash |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float32 | 8192 | sdpa_efficient | efficient | ok | 24.83 | ok | 102.2 | 0.1409 | 0.2197 | 2.104 | 2 |
| float32 | 8192 | sdpa_math | math | ok | 121.1 | ok | 251 | 4.891 | 8.188 | 10.1 | 2 |
| float32 | 8192 | sdpa_cudnn |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |

### A3 SDPA backend table (dispatched backend from the profiler; forced backends)

| dtype | L | dispatched (default) | forced default | forced flash | forced efficient | forced math | forced cudnn |
|---|---|---|---|---|---|---|---|
| float16 | 256 | efficient | ok | unsupported | ok | ok | unsupported |
| float16 | 1024 | efficient | ok | unsupported | ok | ok | unsupported |
| float16 | 8192 | efficient | ok | unsupported | ok | ok | unsupported |
| float32 | 256 | efficient | ok | unsupported | ok | ok | unsupported |
| float32 | 1024 | efficient | ok | unsupported | ok | ok | unsupported |
| float32 | 8192 | efficient | ok | unsupported | ok | ok | unsupported |

Unsupported / OOM / skipped conditions are listed explicitly in the tables above (status columns).

Figures: `a_error_vs_length.png`, `a_latency_vs_length.png`, `a_memory_vs_length.png`.

## Part B - multi-query associative recall (MQAR)

Data check: supplied generator self-check `MQAR generator passed 9,216 held-out invariant checks`; validator exit 0; checksums ok = True; test/dev sequence overlap = 0. Training-stream/test overlap per run in `b_runs.csv`.
Receptive field of a two-layer W = 64 window model: 2(W - 1) = 126 positions; far-regime queries (distance >= 128) are outside it by construction (an architectural access limit, not a training failure).
Chance: label space 1/64 = 0.0156; random choice among the K values present 1/K = 0.25 / 0.125 / 0.0625 (K = 4 / 8 / 16).

### B1/B2/B3 test accuracy at the training K (mean ± sd over seeds, 1,024 sequences per cell, final update)

| run | mech | K | train regime | seeds | near acc | far acc | mixed acc | mixed loss | final train loss | ms/update | params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_K4_mixed | dense | 4 | mixed | 1 | 0.250 ± 0.000 | 0.219 ± 0.000 | 0.246 ± 0.000 | 2.789 | 2.846 | 12.98 | 437824 |
| dense_K16_mixed | dense | 16 | mixed | 1 | 0.047 ± 0.000 | 0.044 ± 0.000 | 0.042 ± 0.000 | 4.117 | 4.113 | 14.2 | 437824 |
| sw_K16_near | sliding | 16 | near | 1 | 0.075 ± 0.000 | 0.019 ± 0.000 | 0.034 ± 0.000 | 4.252 | 3.971 | 15.61 | 437824 |
| linear_K16_mixed | linear | 16 | mixed | 1 | 0.012 ± 0.000 | 0.019 ± 0.000 | 0.015 ± 0.000 | 4.162 | 4.16 | 21.61 | 437824 |
| localdil_K16_mixed | local_dilated | 16 | mixed | 1 | 0.012 ± 0.000 | 0.019 ± 0.000 | 0.015 ± 0.000 | 4.162 | 4.16 | 16.04 | 437824 |
| b3_delta_K16_mixed | delta | 16 | mixed | 1 | 0.061 ± 0.000 | 0.061 ± 0.000 | 0.059 ± 0.000 | 3.884 | 3.906 | 30.71 | 438856 |
| b3_curriculum_K16_mixed | dense | 16 | curriculum | 1 | 0.069 ± 0.000 | 0.063 ± 0.000 | 0.056 ± 0.000 | 3.425 | 3.428 | 13.23 | 437824 |

### Near / far / mixed accuracy by number of pairs K (every model evaluated on all 9 test cells; seed mean)
A model evaluated at a K it was not trained on is out of distribution for its training load.

| run | K4 near | K4 far | K4 mixed | K8 near | K8 far | K8 mixed | K16 near | K16 far | K16 mixed |
|---|---|---|---|---|---|---|---|---|---|
| dense_K4_mixed | 0.250 | 0.219 | 0.246 | 0.119 | 0.113 | 0.115 | 0.059 | 0.052 | 0.062 |
| dense_K16_mixed | 0.035 | 0.035 | 0.059 | 0.057 | 0.039 | 0.045 | 0.047 | 0.044 | 0.042 |
| sw_K16_near | 0.168 | 0.012 | 0.039 | 0.100 | 0.014 | 0.037 | 0.075 | 0.019 | 0.034 |
| linear_K16_mixed | 0.016 | 0.020 | 0.000 | 0.021 | 0.020 | 0.010 | 0.012 | 0.019 | 0.015 |
| localdil_K16_mixed | 0.016 | 0.020 | 0.000 | 0.021 | 0.020 | 0.010 | 0.012 | 0.019 | 0.015 |
| b3_delta_K16_mixed | 0.090 | 0.078 | 0.074 | 0.088 | 0.074 | 0.084 | 0.061 | 0.061 | 0.059 |
| b3_curriculum_K16_mixed | 0.234 | 0.250 | 0.238 | 0.135 | 0.131 | 0.119 | 0.069 | 0.063 | 0.056 |

### Accuracy by distance bin and load (pooled near + far + mixed test sets of each K; seed mean)

| model | K4 [0,32) | K4 [32,64) | K4 [64,128) | K4 [128,256) | K8 [0,32) | K8 [32,64) | K8 [64,128) | K8 [128,256) | K16 [0,32) | K16 [32,64) | K16 [64,128) | K16 [128,256) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_K4_mixed | 0.248 | 0.254 | 0.227 | 0.229 | 0.121 | 0.125 | 0.117 | 0.110 | 0.021 | 0.074 | 0.056 | 0.056 |
| dense_K4_mixed + test-time window64 | 0.248 | 0.260 | 0.015 | 0.021 | 0.121 | 0.138 | 0.022 | 0.016 | 0.021 | 0.080 | 0.016 | 0.020 |
| dense_K4_mixed + test-time topk64 | 0.248 | 0.254 | 0.227 | 0.232 | 0.121 | 0.125 | 0.117 | 0.110 | 0.021 | 0.074 | 0.056 | 0.057 |
| dense_K16_mixed | 0.033 | 0.036 | 0.061 | 0.047 | 0.054 | 0.065 | 0.036 | 0.037 | 0.054 | 0.044 | 0.052 | 0.041 |
| dense_K16_mixed + test-time window64 | 0.033 | 0.036 | 0.000 | 0.005 | 0.054 | 0.068 | 0.007 | 0.012 | 0.054 | 0.048 | 0.010 | 0.022 |
| dense_K16_mixed + test-time topk64 | 0.033 | 0.036 | 0.061 | 0.047 | 0.054 | 0.065 | 0.036 | 0.037 | 0.054 | 0.044 | 0.052 | 0.041 |
| sw_K16_near | 0.196 | 0.130 | 0.000 | 0.011 | 0.087 | 0.117 | 0.007 | 0.013 | 0.054 | 0.084 | 0.016 | 0.021 |
| linear_K16_mixed | 0.007 | 0.018 | 0.000 | 0.013 | 0.021 | 0.018 | 0.015 | 0.016 | 0.018 | 0.007 | 0.010 | 0.020 |
| localdil_K16_mixed | 0.007 | 0.018 | 0.000 | 0.013 | 0.021 | 0.018 | 0.015 | 0.016 | 0.018 | 0.007 | 0.010 | 0.020 |
| b3_delta_K16_mixed | 0.052 | 0.112 | 0.076 | 0.079 | 0.067 | 0.091 | 0.088 | 0.081 | 0.057 | 0.060 | 0.046 | 0.063 |
| b3_curriculum_K16_mixed | 0.242 | 0.219 | 0.212 | 0.255 | 0.163 | 0.114 | 0.102 | 0.129 | 0.066 | 0.072 | 0.033 | 0.063 |
| b3_curriculum_K16_mixed + test-time window64 | 0.242 | 0.213 | 0.045 | 0.013 | 0.163 | 0.114 | 0.022 | 0.016 | 0.066 | 0.089 | 0.016 | 0.015 |
| b3_curriculum_K16_mixed + test-time topk64 | 0.242 | 0.219 | 0.212 | 0.253 | 0.163 | 0.114 | 0.102 | 0.132 | 0.066 | 0.072 | 0.033 | 0.061 |

### Train-time vs test-time mask controls (accuracy at K, seed mean)

| K | model | run | near | far | mixed |
|---|---|---|---|---|---|
| 4 | dense, trained mixed, no mask | dense_K4_mixed | 0.250 | 0.219 | 0.246 |
| 4 | dense, trained mixed, W=64 mask at test only | dense_K4_mixed | 0.250 | 0.023 | 0.082 |
| 4 | dense, trained mixed, top-64 at test only | dense_K4_mixed | 0.250 | 0.223 | 0.246 |
| 16 | dense, trained mixed, no mask | dense_K16_mixed | 0.047 | 0.044 | 0.042 |
| 16 | dense, trained mixed, W=64 mask at test only | dense_K16_mixed | 0.049 | 0.023 | 0.022 |
| 16 | dense, trained mixed, top-64 at test only | dense_K16_mixed | 0.047 | 0.044 | 0.042 |
| 16 | W=64 window, trained near | sw_K16_near | 0.075 | 0.019 | 0.034 |

### B3 intervention (reported): b3_curriculum_K16_mixed vs dense_K16_mixed (K = 16, final-test sets, final update)

Description: Near-to-mixed training curriculum for dense attention at K=16 (identical model, optimizer and 4,500 updates). Each batch of 32 holds n_near(u) = round(32 f(u)) examples from the supplied near-regime training stream and the rest from the mixed-regime stream (same seed-specific index ranges as the baselines, consumed in order): f(u) = 1 for u <= 2000, linear 1 -> 0 over 2000 < u <= 3500, 0 afterwards (the last 1,000 updates are pure mixed). Changes only the ratio of short-distance (reachable within 64 positions) to long-distance queries seen in training. Evaluated on the unchanged final-test sets.

Motivation: Observed in the training curves of the full run: dense_K16_mixed stays at the 1/K plateau for all 4,500 updates in every seed (training loss ~2.82 ~ ln 16, dev mixed accuracy ~0.065), while the same dense model trained on near-only K=16 data leaves the plateau after ~1,000-2,000 updates (dev near 1.0). The failure at K=16 mixed is therefore one of optimisation, not of capacity; short-distance examples first should let the model form the retrieval circuit before long distances are introduced. Chosen from training loss and dev curves; no test result was used to choose the schedule.

Prediction: Stated before the run (28 Nov 2026, 21:10 PKT): the curriculum model will leave the plateau and, at update 4,500, reach K=16 mixed-regime test accuracy above 0.9 in at least 2 of 3 seeds (dense_K16_mixed: ~0.06), with far-regime accuracy at most a few points below near-regime accuracy.

Extra persistent state: none (same dense model; KV cache of all T positions). Attended positions / state dimensions: dense causal attention: i + 1 positions per query. Extra parameters: none (0 %) (437824 vs 437824, +0.00%). Development-selection rule: none: single schedule fixed before the run from the baseline curves; final checkpoint (update 4,500) reported.

| seed | near b3_curriculum_K16_mixed | far b3_curriculum_K16_mixed | mixed b3_curriculum_K16_mixed | near dense_K16_mixed | far dense_K16_mixed | mixed dense_K16_mixed | mixed diff |
|---|---|---|---|---|---|---|---|
| 6304.000 | 0.069 | 0.063 | 0.056 | 0.047 | 0.044 | 0.042 | 0.014 |

### Retained earlier intervention design: b3_delta_K16_mixed vs linear_K16_mixed (K = 16, final-test sets, final update)

Description: Selective (delta-rule) updates to the compressed linear-attention state. Each head keeps a state S in R^{d_v x d_phi}; at every token S <- S + beta_t (v_t - S phi(k_t)) phi(k_t)^T, i.e. the state first reads what it currently stores for the key and overwrites only the difference, gated by beta_t = sigmoid(w_beta . x_t) (one scalar per head and token). Output o_t = S_t phi(q_t). phi(x) = [ELU(x)+1, 1] / ||.||_2 (the ELU+1 map of the comparator plus one constant feature, L2-normalised for a stable update). Trained with the exact parallel form (triangular solve); the recurrent form is used to verify equality.

Motivation: Additive ELU+1 states superimpose all K key-value outer products in a 32 x 32 matrix, so retrieval of one of K=16 associations suffers interference (Zoology / Katharopoulos et al.). A delta-rule write removes the stale content for the current key before adding the new value.

Prediction: Stated before any evaluation: at K=16 (mixed) the delta-rule model will reach higher mixed-regime test accuracy than the ELU+1 linear comparator (by more than the seed range of the comparator), with the gain present in both near and far bins since neither model has a distance limit; it will remain below dense softmax attention.

Extra persistent state: none: per layer 4 heads x (33 x 32) = 4224 state elements, equal to ELU+1's 4 x (32 x 32 + 32) = 4224. Adjustment: feature dimension 32 -> 33 (constant feature) replaces the 32-element normaliser z; same FP32 precision. Attended positions / state dimensions: no attended positions; 33-dimensional key features, 32-dimensional values per head. Extra parameters: w_beta: d_model x n_heads + n_heads per layer (516 per layer) (438856 vs 437824, +0.24%). Development-selection rule: none: single pre-specified configuration, no hyperparameter search; final checkpoint (update 4,500) reported for every model.

Status: Run in the A+B full run before the curriculum was chosen. Its comparator (linear_K16_mixed) and dense attention both stayed at the 1/K plateau at K=16 mixed, so the delta-rule result (also at chance) cannot separate the mechanism from the optimisation failure. Retained and reported as an unsuccessful design; the prediction was not confirmed.

| seed | near b3_delta_K16_mixed | far b3_delta_K16_mixed | mixed b3_delta_K16_mixed | near linear_K16_mixed | far linear_K16_mixed | mixed linear_K16_mixed | mixed diff |
|---|---|---|---|---|---|---|---|
| 6304.000 | 0.061 | 0.061 | 0.059 | 0.012 | 0.019 | 0.015 | 0.044 |

### Theoretical vs measured cost (T = 256, B = 32 for measured; training uses dense boolean masks for the window / dilated patterns, so their measured cost is NOT that of a sparse kernel)

| mechanism | attended pairs / head (T=256) | mean accessible positions / query (1 layer) | state elements / layer | state bytes FP32 / layer | measured train ms/update (runs) | measured train step ms (same GPU) | measured inference fwd ms (same GPU) | peak alloc GB (training) |
|---|---|---|---|---|---|---|---|---|
| dense | 3.29e+04 | 128.5 | 65536 | 262144 | 13.47 | 16.78 | 4.082 | 0.1752 |
| sliding | 1.437e+04 | 56.12 | 16128 | 64512 | 15.61 | 14.59 | 4.272 | 0.1758 |
| local_dilated | 1.134e+04 | 44.31 | 40320 | 161280 | 16.04 | 14.8 | 4.482 | 0.1776 |
| linear | 0 | 0 | 4224 | 16896 | 21.61 | 22.55 | 8.073 | 0.2496 |
| delta | 0 | 0 | 4224 | 16896 | 30.71 | 28.58 | 10.52 | 0.4038 |
| topk64_testtime | 1.437e+04 | 56.12 |  |  |  |  |  |  |

### Forward-only operator sweep (fixed random Q/K/V, B = 4, H = 4, d = 32, FP32; median ms)

| impl | 256 | 1024 | 4096 | 8192 | note |
|---|---|---|---|---|---|
| dense_sdpa_causal | 0.15 | 1.52 | 19.16 | 34.46 |  |
| sliding_densemask_sdpa | 0.50 | 3.10 | 19.97 | 81.77 | explicit dense T x T boolean mask (correctness implementation, used in training) |
| sliding_blocked | 1.74 | 4.60 | 18.66 | 50.15 |  |
| localdil_densemask_sdpa | 2.51 | 6.45 | 71.60 | 290.28 | explicit dense (H, T, T) boolean mask (correctness implementation, used in training) |
| localdil_structured | 2.15 | 7.59 | 23.31 | 71.03 |  |
| topk64_dense_scores | 1.68 | 11.28 | 145.91 | oom | computes all causal scores before top-k selection (quadratic) |
| linear_chunked | 2.48 | 8.12 | 31.78 | 99.82 |  |
| linear_prefix_tensor | 0.68 | 1.92 | 7.41 | 16.54 | materialises the (B, H, T, d, d) prefix tensor |
| linear_recurrent | 64.55 | 288.06 | 1886.15 | 2276.00 | token loop with persistent state (inference form) |
| delta_parallel_trisolve | 1.26 | 8.36 | 77.70 | oom | T x T Gram matrix + triangular solve (training form; quadratic) |
| delta_recurrent | 69.92 | 258.25 | 1766.06 | 2132.69 | token loop with persistent state (inference form) |

Figures: `b_learning_curves.png`, `b_accuracy_by_load.png`, `b_distance_load_heatmap.png`, `b_forward_sweep.png`.

