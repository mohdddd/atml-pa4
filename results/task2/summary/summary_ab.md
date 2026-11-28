# Task 2 Parts A + B summary (task2)

Every number below is read from files under `results/task2/`; regenerate with `python -m pa4.task2.aggregate a b`.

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
| float16 | 512 | dense | fwdbwd | ok | 0.001273 | 0.000431 | 0.002907 | 0.001602 | 0.002073 |  |
| float16 | 512 | tiled_autograd | fwdbwd | ok | 0.001278 | 0.0004598 | 0.001808 | 0.003051 | 0.002052 |  |
| float16 | 512 | tiled_recompute | fwdbwd | ok | 0.001278 | 0.0004598 | 0.002236 | 0.002634 | 0.001883 |  |
| float16 | 512 | sdpa | fwdbwd | ok | 0.0009518 | 0.0002453 | 0.001095 | 0.001264 | 0.001833 | efficient |
| float32 | 512 | dense | fwdbwd | ok | 0 | 0 | 0 | 0 | 0 |  |
| float32 | 512 | tiled_autograd | fwdbwd | ok | 6.557e-07 | 2.278e-07 | 8.345e-07 | 3.099e-06 | 3.576e-06 |  |
| float32 | 512 | tiled_recompute | fwdbwd | ok | 6.557e-07 | 2.278e-07 | 9.537e-07 | 3.099e-06 | 3.815e-06 |  |
| float32 | 512 | sdpa | fwdbwd | ok | 7.749e-07 | 2.689e-07 | 9.537e-07 | 2.861e-06 | 4.53e-06 | efficient |
| float16 | 1024 | dense | fwdbwd | ok | 0.001582 | 0.0004458 | 0.00163 | 0.001801 | 0.002079 |  |
| float16 | 1024 | tiled_autograd | fwdbwd | ok | 0.001531 | 0.00047 | 0.00163 | 0.002235 | 0.002411 |  |
| float16 | 1024 | tiled_recompute | fwdbwd | ok | 0.001531 | 0.00047 | 0.003231 | 0.003754 | 0.002079 |  |
| float16 | 1024 | sdpa | fwdbwd | ok | 0.001085 | 0.0002474 | 0.001311 | 0.001717 | 0.002079 | efficient |
| float32 | 1024 | dense | fwdbwd | ok | 0 | 0 | 0 | 0 | 0 |  |
| float32 | 1024 | tiled_autograd | fwdbwd | ok | 5.662e-07 | 2.824e-07 | 7.153e-07 | 4.768e-06 | 5.96e-06 |  |
| float32 | 1024 | tiled_recompute | fwdbwd | ok | 5.662e-07 | 2.824e-07 | 1.681e-06 | 5.722e-06 | 5.96e-06 |  |
| float32 | 1024 | sdpa | fwdbwd | ok | 5.662e-07 | 3.491e-07 | 1.681e-06 | 5.96e-06 | 6.199e-06 | efficient |
| float16 | 2048 | dense | fwdbwd | ok | 0.001625 | 0.000458 | 0.001087 | 0.001298 | 0.002147 |  |
| float16 | 2048 | tiled_autograd | fwdbwd | ok | 0.001625 | 0.0004813 | 0.001356 | 0.001969 | 0.002772 |  |
| float16 | 2048 | tiled_recompute | fwdbwd | ok | 0.001625 | 0.0004813 | 0.001727 | 0.002069 | 0.002943 |  |
| float16 | 2048 | sdpa | fwdbwd | ok | 0.0009043 | 0.0002519 | 0.00128 | 0.001339 | 0.002147 | efficient |
| float32 | 2048 | dense | fwdbwd | ok | 0 | 0 | 0 | 0 | 0 |  |
| float32 | 2048 | tiled_autograd | fwdbwd | ok | 7.153e-07 | 3.576e-07 | 1.431e-06 | 6.914e-06 | 1.192e-05 |  |
| float32 | 2048 | tiled_recompute | fwdbwd | ok | 7.153e-07 | 3.576e-07 | 1.093e-06 | 6.199e-06 | 1.192e-05 |  |
| float32 | 2048 | sdpa | fwdbwd | ok | 7.749e-07 | 4.612e-07 | 1.093e-06 | 7.391e-06 | 1.097e-05 | efficient |
| float16 | 4096 | dense | fwdbwd | ok | 0.001622 | 0.0004639 | 0.001306 | 0.001827 | 0.001443 |  |
| float16 | 4096 | tiled_autograd | fwdbwd | ok | 0.001939 | 0.0004896 | 0.001633 | 0.002332 | 0.002607 |  |
| float16 | 4096 | tiled_recompute | fwdbwd | ok | 0.001939 | 0.0004896 | 0.002088 | 0.002437 | 0.002999 |  |
| float16 | 4096 | sdpa | fwdbwd | ok | 0.0009236 | 0.0002559 | 0.001859 | 0.001837 | 0.001425 | efficient |
| float32 | 4096 | dense | fwdbwd | ok | 0 | 0 | 0 | 0 | 0 |  |
| float32 | 4096 | tiled_autograd | fwdbwd | ok | 7.749e-07 | 4.658e-07 | 8.643e-07 | 9.775e-06 | 1.335e-05 |  |
| float32 | 4096 | tiled_recompute | fwdbwd | ok | 7.749e-07 | 4.658e-07 | 1.028e-06 | 1.025e-05 | 1.287e-05 |  |
| float32 | 4096 | sdpa | fwdbwd | ok | 7.898e-07 | 6.215e-07 | 1.103e-06 | 1.049e-05 | 1.24e-05 | efficient |
| float16 | 8192 | dense | fwd | ok | 0.001469 | 0.0004814 |  |  |  |  |
| float16 | 8192 | tiled_autograd | fwd | ok | 0.001238 | 0.0005074 |  |  |  |  |
| float16 | 8192 | tiled_recompute | fwd | ok | 0.001238 | 0.0005074 |  |  |  |  |
| float16 | 8192 | sdpa | fwd | ok | 0.00102 | 0.0002596 |  |  |  | efficient |
| float32 | 8192 | dense | fwd | ok | 0 | 0 |  |  |  |  |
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
| float16 | 256 | dense |  | ok | 0.9808 | ok | 3.986 | 0.02742 | 0.03182 | 0.04492 | 10 |
| float16 | 256 | tiled_autograd |  | ok | 4.183 | ok | 22.48 | 0.01992 | 0.02402 | 0.04883 | 10 |
| float16 | 256 | tiled_recompute |  | ok | 7.532 | ok | 15.98 | 0.02006 | 0.02248 | 0.04688 | 10 |
| float16 | 256 | sdpa_default | efficient | ok | 0.1126 | ok | 0.6601 | 0.01782 | 0.0193 | 0.04297 | 10 |
| float16 | 256 | sdpa_flash |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float16 | 256 | sdpa_efficient | efficient | ok | 0.1728 | ok | 0.7042 | 0.01782 | 0.0193 | 0.04297 | 10 |
| float16 | 256 | sdpa_math | math | ok | 0.7784 | ok | 2.932 | 0.02417 | 0.0271 | 0.04688 | 10 |
| float16 | 256 | sdpa_cudnn |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float16 | 512 | dense |  | ok | 1.169 | ok | 3.565 | 0.05863 | 0.07524 | 0.1035 | 10 |
| float16 | 512 | tiled_autograd |  | ok | 19.28 | ok | 32.78 | 0.02187 | 0.03688 | 0.06055 | 10 |
| float16 | 512 | tiled_recompute |  | ok | 12.41 | ok | 45.69 | 0.02202 | 0.02641 | 0.05078 | 10 |
| float16 | 512 | sdpa_default | efficient | ok | 0.1825 | ok | 0.6939 | 0.01978 | 0.02371 | 0.04688 | 10 |
| float16 | 512 | sdpa_flash |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float16 | 512 | sdpa_efficient | efficient | ok | 0.2309 | ok | 0.8016 | 0.01978 | 0.02371 | 0.04688 | 10 |
| float16 | 512 | sdpa_math | math | ok | 1.213 | ok | 3.129 | 0.04175 | 0.05396 | 0.07031 | 10 |
| float16 | 512 | sdpa_cudnn |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float16 | 1024 | dense |  | ok | 5.435 | ok | 10.51 | 0.18 | 0.2445 | 0.3496 | 10 |
| float16 | 1024 | tiled_autograd |  | ok | 33.66 | ok | 102.9 | 0.02589 | 0.08058 | 0.1055 | 10 |
| float16 | 1024 | tiled_recompute |  | ok | 36.2 | ok | 150.7 | 0.02594 | 0.03543 | 0.05469 | 10 |
| float16 | 1024 | sdpa_default | efficient | ok | 0.336 | ok | 1.489 | 0.02368 | 0.0296 | 0.05273 | 10 |
| float16 | 1024 | sdpa_flash |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float16 | 1024 | sdpa_efficient | efficient | ok | 0.3765 | ok | 1.947 | 0.02368 | 0.0296 | 0.05273 | 10 |
| float16 | 1024 | sdpa_math | math | ok | 5.961 | ok | 6.068 | 0.1047 | 0.1545 | 0.1953 | 10 |
| float16 | 1024 | sdpa_cudnn |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float16 | 2048 | dense |  | ok | 12.96 | ok | 37.83 | 0.6586 | 0.9126 | 1.229 | 10 |
| float16 | 2048 | tiled_autograd |  | ok | 143.6 | ok | 434.5 | 0.03468 | 0.2406 | 0.2676 | 10 |
| float16 | 2048 | tiled_recompute |  | ok | 114 | ok | 397.1 | 0.03379 | 0.05499 | 0.0625 | 10 |
| float16 | 2048 | sdpa_default | efficient | ok | 0.9826 | ok | 5.45 | 0.03149 | 0.04334 | 0.06055 | 10 |
| float16 | 2048 | sdpa_flash |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float16 | 2048 | sdpa_efficient | efficient | ok | 0.9901 | ok | 3.83 | 0.03149 | 0.04334 | 0.06055 | 10 |
| float16 | 2048 | sdpa_math | math | ok | 10.05 | ok | 16.26 | 0.3421 | 0.5432 | 0.6074 | 10 |
| float16 | 2048 | sdpa_cudnn |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float16 | 4096 | dense |  | ok | 51.02 | ok | 149.5 | 2.559 | 3.567 | 4.811 | 10 |
| float16 | 4096 | tiled_autograd |  | ok | 534 | ok | 1831 | 0.05226 | 0.8468 | 0.875 | 10 |
| float16 | 4096 | tiled_recompute |  | ok | 497.4 | ok | 1215 | 0.04947 | 0.09412 | 0.123 | 10 |
| float16 | 4096 | sdpa_default | efficient | ok | 2.919 | ok | 12.38 | 0.04712 | 0.07081 | 0.09961 | 10 |
| float16 | 4096 | sdpa_flash |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float16 | 4096 | sdpa_efficient | efficient | ok | 1.387 | ok | 6.876 | 0.04712 | 0.07081 | 0.09961 | 10 |
| float16 | 4096 | sdpa_math | math | ok | 32.38 | ok | 64.68 | 1.262 | 2.071 | 2.318 | 10 |
| float16 | 4096 | sdpa_cudnn |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float16 | 8192 | dense |  | ok | 202.7 | oom |  | 10.13 |  |  | 10 |
| float16 | 8192 | tiled_autograd |  | ok | 1858 | ok | 3793 | 0.08742 | 3.197 | 4.186 | 10 |
| float16 | 8192 | tiled_recompute |  | ok | 1139 | ok | 2512 | 0.08085 | 0.1724 | 1.084 | 10 |
| float16 | 8192 | sdpa_default | efficient | ok | 7.742 | ok | 24.96 | 0.07837 | 0.1257 | 1.08 | 10 |
| float16 | 8192 | sdpa_flash |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float16 | 8192 | sdpa_efficient | efficient | ok | 5.654 | ok | 24.97 | 0.07837 | 0.1257 | 1.08 | 10 |
| float16 | 8192 | sdpa_math | math | ok | 135.8 | ok | 270.9 | 4.883 | 8.125 | 9.08 | 10 |
| float16 | 8192 | sdpa_cudnn |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float32 | 256 | dense |  | ok | 0.6387 | ok | 2.248 | 0.02913 | 0.03402 | 0.04492 | 10 |
| float32 | 256 | tiled_autograd |  | ok | 2.651 | ok | 7.17 | 0.02175 | 0.02524 | 0.05078 | 10 |
| float32 | 256 | tiled_recompute |  | ok | 2.711 | ok | 5.453 | 0.02202 | 0.02419 | 0.04883 | 10 |
| float32 | 256 | sdpa_default | efficient | ok | 0.09427 | ok | 0.6132 | 0.01978 | 0.02224 | 0.04688 | 10 |
| float32 | 256 | sdpa_flash |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float32 | 256 | sdpa_efficient | efficient | ok | 0.1086 | ok | 0.6227 | 0.01978 | 0.02224 | 0.04688 | 10 |
| float32 | 256 | sdpa_math | math | ok | 0.4267 | ok | 1.107 | 0.02442 | 0.02905 | 0.04688 | 10 |
| float32 | 256 | sdpa_cudnn |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float32 | 512 | dense |  | ok | 0.9679 | ok | 2.873 | 0.06205 | 0.07964 | 0.1094 | 10 |
| float32 | 512 | tiled_autograd |  | ok | 6.631 | ok | 18.61 | 0.02589 | 0.03929 | 0.06445 | 10 |
| float32 | 512 | tiled_recompute |  | ok | 6.616 | ok | 14.19 | 0.02593 | 0.02959 | 0.05469 | 10 |
| float32 | 512 | sdpa_default | efficient | ok | 0.1953 | ok | 0.9183 | 0.02368 | 0.02957 | 0.05273 | 10 |
| float32 | 512 | sdpa_flash |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float32 | 512 | sdpa_efficient | efficient | ok | 0.2093 | ok | 0.9791 | 0.02368 | 0.02957 | 0.05273 | 10 |
| float32 | 512 | sdpa_math | math | ok | 0.7197 | ok | 1.302 | 0.04224 | 0.05786 | 0.07227 | 10 |
| float32 | 512 | sdpa_cudnn |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float32 | 1024 | dense |  | ok | 3.188 | ok | 9.857 | 0.1868 | 0.2533 | 0.3242 | 10 |
| float32 | 1024 | tiled_autograd |  | ok | 19.29 | ok | 60.76 | 0.03468 | 0.08229 | 0.1094 | 10 |
| float32 | 1024 | tiled_recompute |  | ok | 21.99 | ok | 45.5 | 0.03376 | 0.04037 | 0.0625 | 10 |
| float32 | 1024 | sdpa_default | efficient | ok | 0.7728 | ok | 3.452 | 0.03149 | 0.04135 | 0.06055 | 10 |
| float32 | 1024 | sdpa_flash |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float32 | 1024 | sdpa_efficient | efficient | ok | 0.7887 | ok | 3.475 | 0.03149 | 0.04135 | 0.06055 | 10 |
| float32 | 1024 | sdpa_math | math | ok | 1.944 | ok | 4.024 | 0.1057 | 0.1624 | 0.1855 | 10 |
| float32 | 1024 | sdpa_cudnn |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float32 | 2048 | dense |  | ok | 12.5 | ok | 38.31 | 0.6723 | 0.9301 | 1.311 | 10 |
| float32 | 2048 | tiled_autograd |  | ok | 73.44 | ok | 228.7 | 0.05226 | 0.2296 | 0.2559 | 10 |
| float32 | 2048 | tiled_recompute |  | ok | 76.44 | ok | 141.5 | 0.04941 | 0.06287 | 0.08203 | 10 |
| float32 | 2048 | sdpa_default | efficient | ok | 3.184 | ok | 12.03 | 0.04712 | 0.06683 | 0.08008 | 10 |
| float32 | 2048 | sdpa_flash |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float32 | 2048 | sdpa_efficient | efficient | ok | 1.676 | ok | 7.207 | 0.04712 | 0.06683 | 0.08008 | 10 |
| float32 | 2048 | sdpa_math | math | ok | 7.402 | ok | 15.45 | 0.344 | 0.5588 | 0.6113 | 10 |
| float32 | 2048 | sdpa_cudnn |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float32 | 4096 | dense |  | ok | 49.17 | ok | 150.1 | 2.586 | 3.602 | 5.1 | 10 |
| float32 | 4096 | tiled_autograd |  | ok | 248.2 | ok | 850.3 | 0.08742 | 0.7617 | 0.8086 | 10 |
| float32 | 4096 | tiled_recompute |  | ok | 250.9 | ok | 513.7 | 0.08072 | 0.1099 | 0.1406 | 10 |
| float32 | 4096 | sdpa_default | efficient | ok | 9.364 | ok | 26.76 | 0.07837 | 0.1178 | 0.1582 | 10 |
| float32 | 4096 | sdpa_flash |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float32 | 4096 | sdpa_efficient | efficient | ok | 6.275 | ok | 26.69 | 0.07837 | 0.1178 | 0.1582 | 10 |
| float32 | 4096 | sdpa_math | math | ok | 29.3 | ok | 61.17 | 1.266 | 2.102 | 2.318 | 10 |
| float32 | 4096 | sdpa_cudnn |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float32 | 8192 | dense |  | ok | 202.7 | oom |  | 10.19 |  |  | 10 |
| float32 | 8192 | tiled_autograd |  | ok | 973.3 | ok | 3528 | 0.1577 | 2.776 | 4.717 | 10 |
| float32 | 8192 | tiled_recompute |  | ok | 938.9 | ok | 3665 | 0.1433 | 0.2039 | 2.115 | 10 |
| float32 | 8192 | sdpa_default | efficient | ok | 23.96 | ok | 101.4 | 0.1409 | 0.2197 | 2.111 | 10 |
| float32 | 8192 | sdpa_flash |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |
| float32 | 8192 | sdpa_efficient | efficient | ok | 24.49 | ok | 102.3 | 0.1409 | 0.2197 | 2.111 | 10 |
| float32 | 8192 | sdpa_math | math | ok | 123.7 | ok | 262.9 | 4.891 | 8.188 | 10.11 | 10 |
| float32 | 8192 | sdpa_cudnn |  | unsupported: No available kernel. Aborting execution. |  | not attempted (forward unsupported) |  |  |  |  |  |

### A3 SDPA backend table (dispatched backend from the profiler; forced backends)

| dtype | L | dispatched (default) | forced default | forced flash | forced efficient | forced math | forced cudnn |
|---|---|---|---|---|---|---|---|
| float16 | 256 | efficient | ok | unsupported | ok | ok | unsupported |
| float16 | 512 | efficient | ok | unsupported | ok | ok | unsupported |
| float16 | 1024 | efficient | ok | unsupported | ok | ok | unsupported |
| float16 | 2048 | efficient | ok | unsupported | ok | ok | unsupported |
| float16 | 4096 | efficient | ok | unsupported | ok | ok | unsupported |
| float16 | 8192 | efficient | ok | unsupported | ok | ok | unsupported |
| float32 | 256 | efficient | ok | unsupported | ok | ok | unsupported |
| float32 | 512 | efficient | ok | unsupported | ok | ok | unsupported |
| float32 | 1024 | efficient | ok | unsupported | ok | ok | unsupported |
| float32 | 2048 | efficient | ok | unsupported | ok | ok | unsupported |
| float32 | 4096 | efficient | ok | unsupported | ok | ok | unsupported |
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
| dense_K4_mixed | dense | 4 | mixed | 3 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.0002955 | 0.0002933 | 13.45 | 437824 |
| dense_K8_mixed | dense | 8 | mixed | 3 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.0005332 | 0.0005521 | 13.51 | 437824 |
| dense_K16_mixed | dense | 16 | mixed | 3 | 0.062 ± 0.001 | 0.063 ± 0.001 | 0.063 ± 0.002 | 2.833 | 2.832 | 13.71 | 437824 |
| dense_K16_near | dense | 16 | near | 3 | 1.000 ± 0.000 | 0.502 ± 0.128 | 0.692 ± 0.077 | 1.862 | 0.0001852 | 12.98 | 437824 |
| sw_K4_near | sliding | 4 | near | 3 | 1.000 ± 0.000 | 0.015 ± 0.003 | 0.262 ± 0.001 | 4.56 | 0.000236 | 15.79 | 437824 |
| sw_K8_near | sliding | 8 | near | 3 | 1.000 ± 0.000 | 0.015 ± 0.001 | 0.244 ± 0.000 | 4.807 | 0.0001587 | 16.14 | 437824 |
| sw_K16_near | sliding | 16 | near | 3 | 1.000 ± 0.000 | 0.016 ± 0.001 | 0.224 ± 0.001 | 5.129 | 0.0001445 | 15.77 | 437824 |
| sw_K16_mixed | sliding | 16 | mixed | 3 | 0.068 ± 0.001 | 0.014 ± 0.000 | 0.043 ± 0.001 | 3.983 | 3.98 | 16.08 | 437824 |
| linear_K4_mixed | linear | 4 | mixed | 3 | 0.993 ± 0.004 | 0.994 ± 0.002 | 0.994 ± 0.003 | 0.01663 | 0.01626 | 23.79 | 437824 |
| linear_K8_mixed | linear | 8 | mixed | 3 | 0.652 ± 0.211 | 0.650 ± 0.213 | 0.656 ± 0.211 | 0.6655 | 0.6798 | 22.54 | 437824 |
| linear_K16_mixed | linear | 16 | mixed | 3 | 0.063 ± 0.001 | 0.062 ± 0.002 | 0.061 ± 0.000 | 2.79 | 2.79 | 24.81 | 437824 |
| localdil_K4_mixed | local_dilated | 4 | mixed | 3 | 0.253 ± 0.006 | 0.248 ± 0.002 | 0.252 ± 0.003 | 1.502 | 1.504 | 15.74 | 437824 |
| localdil_K16_mixed | local_dilated | 16 | mixed | 3 | 0.065 ± 0.000 | 0.063 ± 0.001 | 0.062 ± 0.002 | 3.416 | 3.418 | 15.77 | 437824 |
| b3_delta_K16_mixed | delta | 16 | mixed | 3 | 0.062 ± 0.001 | 0.062 ± 0.001 | 0.061 ± 0.000 | 2.786 | 2.785 | 30.71 | 438856 |
| b3_curriculum_K16_mixed | dense | 16 | curriculum | 3 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.0002217 | 0.0002264 | 13.75 | 437824 |

### Near / far / mixed accuracy by number of pairs K (every model evaluated on all 9 test cells; seed mean)
A model evaluated at a K it was not trained on is out of distribution for its training load.

| run | K4 near | K4 far | K4 mixed | K8 near | K8 far | K8 mixed | K16 near | K16 far | K16 mixed |
|---|---|---|---|---|---|---|---|---|---|
| dense_K4_mixed | 1.000 | 1.000 | 1.000 | 0.621 | 0.621 | 0.619 | 0.315 | 0.313 | 0.316 |
| dense_K8_mixed | 0.977 | 1.000 | 0.993 | 1.000 | 1.000 | 1.000 | 0.507 | 0.507 | 0.508 |
| dense_K16_mixed | 0.243 | 0.250 | 0.250 | 0.121 | 0.126 | 0.124 | 0.062 | 0.063 | 0.063 |
| dense_K16_near | 0.841 | 0.794 | 0.849 | 0.869 | 0.669 | 0.779 | 1.000 | 0.502 | 0.692 |
| sw_K4_near | 1.000 | 0.015 | 0.262 | 0.649 | 0.016 | 0.158 | 0.338 | 0.015 | 0.074 |
| sw_K8_near | 0.991 | 0.016 | 0.255 | 1.000 | 0.015 | 0.244 | 0.524 | 0.016 | 0.107 |
| sw_K16_near | 0.871 | 0.017 | 0.229 | 0.860 | 0.015 | 0.213 | 1.000 | 0.016 | 0.224 |
| sw_K16_mixed | 0.214 | 0.015 | 0.115 | 0.126 | 0.015 | 0.073 | 0.068 | 0.014 | 0.043 |
| linear_K4_mixed | 0.993 | 0.994 | 0.994 | 0.619 | 0.621 | 0.622 | 0.307 | 0.312 | 0.308 |
| linear_K8_mixed | 0.769 | 0.791 | 0.788 | 0.652 | 0.650 | 0.656 | 0.317 | 0.325 | 0.323 |
| linear_K16_mixed | 0.252 | 0.250 | 0.253 | 0.126 | 0.125 | 0.123 | 0.063 | 0.062 | 0.061 |
| localdil_K4_mixed | 0.253 | 0.248 | 0.252 | 0.127 | 0.124 | 0.124 | 0.062 | 0.062 | 0.062 |
| localdil_K16_mixed | 0.238 | 0.230 | 0.232 | 0.128 | 0.125 | 0.124 | 0.065 | 0.063 | 0.062 |
| b3_delta_K16_mixed | 0.245 | 0.251 | 0.255 | 0.126 | 0.124 | 0.124 | 0.062 | 0.062 | 0.061 |
| b3_curriculum_K16_mixed | 0.938 | 1.000 | 0.984 | 0.941 | 1.000 | 0.986 | 1.000 | 1.000 | 1.000 |

### Accuracy by distance bin and load (pooled near + far + mixed test sets of each K; seed mean)

| model | K4 [0,32) | K4 [32,64) | K4 [64,128) | K4 [128,256) | K8 [0,32) | K8 [32,64) | K8 [64,128) | K8 [128,256) | K16 [0,32) | K16 [32,64) | K16 [64,128) | K16 [128,256) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_K4_mixed | 1.000 | 1.000 | 1.000 | 1.000 | 0.571 | 0.645 | 0.616 | 0.626 | 0.108 | 0.379 | 0.313 | 0.323 |
| dense_K4_mixed + test-time window64 | 1.000 | 1.000 | 0.049 | 0.015 | 0.571 | 0.675 | 0.032 | 0.016 | 0.108 | 0.420 | 0.023 | 0.016 |
| dense_K4_mixed + test-time topk64 | 1.000 | 1.000 | 1.000 | 1.000 | 0.571 | 0.645 | 0.616 | 0.626 | 0.108 | 0.379 | 0.313 | 0.323 |
| dense_K8_mixed | 0.946 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.273 | 0.576 | 0.513 | 0.518 |
| dense_K8_mixed + test-time window64 | 0.946 | 1.000 | 0.053 | 0.016 | 1.000 | 1.000 | 0.037 | 0.015 | 0.273 | 0.597 | 0.028 | 0.016 |
| dense_K8_mixed + test-time topk64 | 0.946 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.273 | 0.576 | 0.513 | 0.515 |
| dense_K16_mixed | 0.234 | 0.247 | 0.257 | 0.251 | 0.118 | 0.124 | 0.123 | 0.125 | 0.059 | 0.063 | 0.065 | 0.063 |
| dense_K16_mixed + test-time window64 | 0.234 | 0.262 | 0.026 | 0.015 | 0.118 | 0.145 | 0.019 | 0.016 | 0.059 | 0.086 | 0.015 | 0.015 |
| dense_K16_mixed + test-time topk64 | 0.234 | 0.247 | 0.257 | 0.251 | 0.118 | 0.124 | 0.123 | 0.125 | 0.059 | 0.063 | 0.064 | 0.063 |
| dense_K16_near | 0.641 | 0.999 | 0.968 | 0.795 | 0.674 | 1.000 | 0.915 | 0.668 | 1.000 | 1.000 | 0.801 | 0.502 |
| dense_K16_near + test-time window64 | 0.641 | 0.999 | 0.036 | 0.016 | 0.674 | 1.000 | 0.033 | 0.016 | 1.000 | 1.000 | 0.029 | 0.015 |
| dense_K16_near + test-time topk64 | 0.641 | 0.999 | 0.969 | 0.805 | 0.674 | 1.000 | 0.919 | 0.672 | 1.000 | 1.000 | 0.810 | 0.502 |
| sw_K4_near | 1.000 | 1.000 | 0.046 | 0.016 | 0.589 | 0.683 | 0.034 | 0.016 | 0.111 | 0.410 | 0.023 | 0.015 |
| sw_K8_near | 0.977 | 1.000 | 0.040 | 0.015 | 1.000 | 1.000 | 0.037 | 0.015 | 0.276 | 0.597 | 0.024 | 0.016 |
| sw_K16_near | 0.713 | 1.000 | 0.039 | 0.016 | 0.656 | 1.000 | 0.035 | 0.016 | 1.000 | 1.000 | 0.027 | 0.016 |
| sw_K16_mixed | 0.203 | 0.217 | 0.228 | 0.016 | 0.125 | 0.128 | 0.133 | 0.015 | 0.057 | 0.073 | 0.070 | 0.014 |
| linear_K4_mixed | 0.993 | 0.993 | 0.995 | 0.994 | 0.576 | 0.641 | 0.615 | 0.627 | 0.113 | 0.366 | 0.304 | 0.320 |
| linear_K8_mixed | 0.752 | 0.785 | 0.788 | 0.792 | 0.649 | 0.655 | 0.654 | 0.652 | 0.180 | 0.357 | 0.326 | 0.331 |
| linear_K16_mixed | 0.247 | 0.255 | 0.256 | 0.251 | 0.127 | 0.126 | 0.122 | 0.124 | 0.062 | 0.062 | 0.061 | 0.062 |
| localdil_K4_mixed | 0.247 | 0.258 | 0.258 | 0.248 | 0.109 | 0.134 | 0.115 | 0.127 | 0.020 | 0.074 | 0.060 | 0.064 |
| localdil_K16_mixed | 0.222 | 0.250 | 0.237 | 0.229 | 0.122 | 0.129 | 0.114 | 0.126 | 0.061 | 0.066 | 0.058 | 0.063 |
| b3_delta_K16_mixed | 0.246 | 0.247 | 0.268 | 0.250 | 0.125 | 0.124 | 0.124 | 0.124 | 0.063 | 0.061 | 0.061 | 0.062 |
| b3_curriculum_K16_mixed | 0.859 | 1.000 | 1.000 | 1.000 | 0.852 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| b3_curriculum_K16_mixed + test-time window64 | 0.859 | 1.000 | 0.031 | 0.016 | 0.852 | 1.000 | 0.031 | 0.016 | 1.000 | 1.000 | 0.029 | 0.016 |
| b3_curriculum_K16_mixed + test-time topk64 | 0.859 | 1.000 | 1.000 | 1.000 | 0.852 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

### Train-time vs test-time mask controls (accuracy at K, seed mean)

| K | model | run | near | far | mixed |
|---|---|---|---|---|---|
| 4 | dense, trained mixed, no mask | dense_K4_mixed | 1.000 | 1.000 | 1.000 |
| 4 | dense, trained mixed, W=64 mask at test only | dense_K4_mixed | 1.000 | 0.016 | 0.261 |
| 4 | dense, trained mixed, top-64 at test only | dense_K4_mixed | 1.000 | 1.000 | 1.000 |
| 4 | W=64 window, trained near | sw_K4_near | 1.000 | 0.015 | 0.262 |
| 8 | dense, trained mixed, no mask | dense_K8_mixed | 1.000 | 1.000 | 1.000 |
| 8 | dense, trained mixed, W=64 mask at test only | dense_K8_mixed | 1.000 | 0.016 | 0.242 |
| 8 | dense, trained mixed, top-64 at test only | dense_K8_mixed | 1.000 | 0.999 | 1.000 |
| 8 | W=64 window, trained near | sw_K8_near | 1.000 | 0.015 | 0.244 |
| 16 | dense, trained mixed, no mask | dense_K16_mixed | 0.062 | 0.063 | 0.063 |
| 16 | dense, trained mixed, W=64 mask at test only | dense_K16_mixed | 0.079 | 0.014 | 0.029 |
| 16 | dense, trained mixed, top-64 at test only | dense_K16_mixed | 0.062 | 0.063 | 0.063 |
| 16 | W=64 window, trained near | sw_K16_near | 1.000 | 0.016 | 0.224 |
| 16 | W=64 window, trained mixed | sw_K16_mixed | 0.068 | 0.014 | 0.043 |
| 16 | dense, trained near | dense_K16_near | 1.000 | 0.502 | 0.692 |
| 16 | dense, trained near, W=64 mask at test only | dense_K16_near | 1.000 | 0.015 | 0.224 |

### B3 intervention (reported): b3_curriculum_K16_mixed vs dense_K16_mixed (K = 16, final-test sets, final update)

Description: Near-to-mixed training curriculum for dense attention at K=16 (identical model, optimizer and 4,500 updates). Each batch of 32 holds n_near(u) = round(32 f(u)) examples from the supplied near-regime training stream and the rest from the mixed-regime stream (same seed-specific index ranges as the baselines, consumed in order): f(u) = 1 for u <= 2000, linear 1 -> 0 over 2000 < u <= 3500, 0 afterwards (the last 1,000 updates are pure mixed). Changes only the ratio of short-distance (reachable within 64 positions) to long-distance queries seen in training. Evaluated on the unchanged final-test sets.

Motivation: Observed in the training curves of the full run: dense_K16_mixed stays at the 1/K plateau for all 4,500 updates in every seed (training loss ~2.82 ~ ln 16, dev mixed accuracy ~0.065), while the same dense model trained on near-only K=16 data leaves the plateau after ~1,000-2,000 updates (dev near 1.0). The failure at K=16 mixed is therefore one of optimisation, not of capacity; short-distance examples first should let the model form the retrieval circuit before long distances are introduced. Chosen from training loss and dev curves; no test result was used to choose the schedule.

Prediction: Stated before the run (28 Nov 2026, 21:10 PKT): the curriculum model will leave the plateau and, at update 4,500, reach K=16 mixed-regime test accuracy above 0.9 in at least 2 of 3 seeds (dense_K16_mixed: ~0.06), with far-regime accuracy at most a few points below near-regime accuracy.

Extra persistent state: none (same dense model; KV cache of all T positions). Attended positions / state dimensions: dense causal attention: i + 1 positions per query. Extra parameters: none (0 %) (437824 vs 437824, +0.00%). Development-selection rule: none: single schedule fixed before the run from the baseline curves; final checkpoint (update 4,500) reported.

| seed | near b3_curriculum_K16_mixed | far b3_curriculum_K16_mixed | mixed b3_curriculum_K16_mixed | near dense_K16_mixed | far dense_K16_mixed | mixed dense_K16_mixed | mixed diff |
|---|---|---|---|---|---|---|---|
| 6304.000 | 1.000 | 1.000 | 1.000 | 0.060 | 0.063 | 0.063 | 0.937 |
| 6305.000 | 1.000 | 1.000 | 1.000 | 0.063 | 0.062 | 0.061 | 0.939 |
| 6306.000 | 1.000 | 1.000 | 1.000 | 0.064 | 0.064 | 0.066 | 0.934 |

### Retained earlier intervention design: b3_delta_K16_mixed vs linear_K16_mixed (K = 16, final-test sets, final update)

Description: Selective (delta-rule) updates to the compressed linear-attention state. Each head keeps a state S in R^{d_v x d_phi}; at every token S <- S + beta_t (v_t - S phi(k_t)) phi(k_t)^T, i.e. the state first reads what it currently stores for the key and overwrites only the difference, gated by beta_t = sigmoid(w_beta . x_t) (one scalar per head and token). Output o_t = S_t phi(q_t). phi(x) = [ELU(x)+1, 1] / ||.||_2 (the ELU+1 map of the comparator plus one constant feature, L2-normalised for a stable update). Trained with the exact parallel form (triangular solve); the recurrent form is used to verify equality.

Motivation: Additive ELU+1 states superimpose all K key-value outer products in a 32 x 32 matrix, so retrieval of one of K=16 associations suffers interference (Zoology / Katharopoulos et al.). A delta-rule write removes the stale content for the current key before adding the new value.

Prediction: Stated before any evaluation: at K=16 (mixed) the delta-rule model will reach higher mixed-regime test accuracy than the ELU+1 linear comparator (by more than the seed range of the comparator), with the gain present in both near and far bins since neither model has a distance limit; it will remain below dense softmax attention.

Extra persistent state: none: per layer 4 heads x (33 x 32) = 4224 state elements, equal to ELU+1's 4 x (32 x 32 + 32) = 4224. Adjustment: feature dimension 32 -> 33 (constant feature) replaces the 32-element normaliser z; same FP32 precision. Attended positions / state dimensions: no attended positions; 33-dimensional key features, 32-dimensional values per head. Extra parameters: w_beta: d_model x n_heads + n_heads per layer (516 per layer) (438856 vs 437824, +0.24%). Development-selection rule: none: single pre-specified configuration, no hyperparameter search; final checkpoint (update 4,500) reported for every model.

Status: Run in the A+B full run before the curriculum was chosen. Its comparator (linear_K16_mixed) and dense attention both stayed at the 1/K plateau at K=16 mixed, so the delta-rule result (also at chance) cannot separate the mechanism from the optimisation failure. Retained and reported as an unsuccessful design; the prediction was not confirmed.

| seed | near b3_delta_K16_mixed | far b3_delta_K16_mixed | mixed b3_delta_K16_mixed | near linear_K16_mixed | far linear_K16_mixed | mixed linear_K16_mixed | mixed diff |
|---|---|---|---|---|---|---|---|
| 6304.000 | 0.061 | 0.063 | 0.061 | 0.063 | 0.062 | 0.060 | 0.001 |
| 6305.000 | 0.063 | 0.060 | 0.061 | 0.063 | 0.064 | 0.061 | -0.000 |
| 6306.000 | 0.062 | 0.062 | 0.061 | 0.061 | 0.060 | 0.061 | -0.000 |

### Theoretical vs measured cost (T = 256, B = 32 for measured; training uses dense boolean masks for the window / dilated patterns, so their measured cost is NOT that of a sparse kernel)

| mechanism | attended pairs / head (T=256) | mean accessible positions / query (1 layer) | state elements / layer | state bytes FP32 / layer | measured train ms/update (runs) | measured train step ms (same GPU) | measured inference fwd ms (same GPU) | peak alloc GB (training) |
|---|---|---|---|---|---|---|---|---|
| dense | 3.29e+04 | 128.5 | 65536 | 262144 | 13.48 | 14.1 | 4.31 | 0.369 |
| sliding | 1.437e+04 | 56.12 | 16128 | 64512 | 15.94 | 15.87 | 4.851 | 0.3691 |
| local_dilated | 1.134e+04 | 44.31 | 40320 | 161280 | 15.76 | 15.7 | 4.927 | 0.3694 |
| linear | 0 | 0 | 4224 | 16896 | 23.71 | 21.66 | 7.078 | 0.3689 |
| delta | 0 | 0 | 4224 | 16896 | 30.71 | 30.4 | 11.29 | 1.529 |
| topk64_testtime | 1.437e+04 | 56.12 |  |  |  |  |  |  |

### Forward-only operator sweep (fixed random Q/K/V, B = 4, H = 4, d = 32, FP32; median ms)

| impl | 256 | 1024 | 4096 | 8192 | note |
|---|---|---|---|---|---|
| dense_sdpa_causal | 0.12 | 1.52 | 19.20 | 36.43 |  |
| sliding_densemask_sdpa | 0.47 | 3.22 | 20.90 | 87.00 | explicit dense T x T boolean mask (correctness implementation, used in training) |
| sliding_blocked | 3.08 | 6.17 | 45.91 | 62.52 |  |
| localdil_densemask_sdpa | 3.32 | 7.03 | 72.33 | 295.38 | explicit dense (H, T, T) boolean mask (correctness implementation, used in training) |
| localdil_structured | 5.36 | 17.23 | 32.73 | 43.59 |  |
| topk64_dense_scores | 1.35 | 12.06 | 148.37 | oom | computes all causal scores before top-k selection (quadratic) |
| linear_chunked | 3.33 | 11.83 | 54.14 | 64.39 |  |
| linear_prefix_tensor | 0.62 | 2.01 | 7.52 | 15.10 | materialises the (B, H, T, d, d) prefix tensor |
| linear_recurrent | 95.11 | 436.98 | 1739.56 | 1942.69 | token loop with persistent state (inference form) |
| delta_parallel_trisolve | 1.42 | 9.17 | 80.51 | oom | T x T Gram matrix + triangular solve (training form; quadratic) |
| delta_recurrent | 95.43 | 455.73 | 1769.07 | 1957.47 | token loop with persistent state (inference form) |

Figures: `b_learning_curves.png`, `b_accuracy_by_load.png`, `b_distance_load_heatmap.png`, `b_forward_sweep.png`.

