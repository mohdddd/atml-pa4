"""Storage accounting and measured inference cost.

Storage (bytes; FP16 = 2 bytes; tied embedding/lm_head counted once):
  uncompressed   = all non-eligible parameters (embedding/lm_head, norms, biases) in FP16
  dense FP16     = 2 bytes per eligible weight
  sparse format  = per matrix ceil(n/8) mask bytes (1 bit per eligible weight) + 2 bytes per nonzero
                   (a specified bitmap format; not CSR, not dense-with-zeros)
  packed quant   = per matrix payload + FP16 scales + packed zero-points (quant.matrix_bytes)
Every evaluated model is executed densely in FP16 (zeros and fake-quantized weights are ordinary FP16
values), so latency/memory are measured on that dense execution; no sparse or low-bit kernel is used.

Latency: batch 1, fixed seeded token ids, SDPA. Prefill = one forward over L tokens (no cache returned);
decode = 64 greedy steps with a KV cache after a 512-token prefill (prefill excluded from the decode
time; EOS ignored). Each measurement: warm-up runs, then `reps` CUDA-synchronised repetitions.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch


def storage(acct: dict, mats: dict, kind: str) -> dict:
    """mats: {(layer, proj): {"shape": (do, di), "zeros": int, "packed": {...}?}}; kind in fp16/sparse/quant."""
    unc = 2 * acct["uncompressed_params"]
    n = acct["eligible_weights"]
    dense = 2 * n
    nnz = sum(m["shape"][0] * m["shape"][1] - m["zeros"] for m in mats.values())
    sparse = sum(math.ceil(m["shape"][0] * m["shape"][1] / 8) + 2 * (m["shape"][0] * m["shape"][1] - m["zeros"])
                 for m in mats.values())
    out = {
        "eligible_weights": n,
        "eligible_nonzeros": nnz,
        "achieved_sparsity": 1 - nnz / n,
        "uncompressed_param_bytes": unc,
        "dense_fp16_eligible_bytes": dense,
        "dense_fp16_total_bytes": unc + dense,
        "sparse_bitmap_eligible_bytes": sparse,
        "sparse_bitmap_total_bytes": unc + sparse,
    }
    if kind == "quant":
        pk = sum(m["packed"]["total"] for m in mats.values())
        meta = sum(m["packed"]["metadata"] for m in mats.values())
        bits = sum(m["packed"]["bits"] * m["shape"][0] * m["shape"][1] for m in mats.values())
        out.update(packed_eligible_bytes=pk, packed_metadata_bytes=meta, packed_total_bytes=unc + pk,
                   nominal_bits_per_eligible_weight=bits / n, effective_bits_per_eligible_weight=8 * pk / n,
                   bit_histogram={str(b): sum(m["shape"][0] * m["shape"][1] for m in mats.values()
                                              if m["packed"]["bits"] == b) for b in (2, 3, 4, 8)})
    else:
        out.update(nominal_bits_per_eligible_weight=16.0)
    out["reported_storage_bytes"] = (out["packed_total_bytes"] if kind == "quant" else
                                     out["sparse_bitmap_total_bytes"] if kind == "sparse" else out["dense_fp16_total_bytes"])
    return out


def _stats(ts):
    a = np.array(ts) * 1000
    return {"mean_ms": float(a.mean()), "std_ms": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "median_ms": float(np.median(a)), "min_ms": float(a.min()), "reps": len(a)}


@torch.no_grad()
def latency(model, cfg: dict) -> dict:
    dev = next(model.parameters()).device
    rc = cfg["resources"]
    g = torch.Generator().manual_seed(cfg["seed"])
    V = model.config.vocab_size
    out = {"unit": "milliseconds", "batch": 1, "warmup": rc["warmup"], "reps": rc["reps"],
           "attn_implementation": getattr(model.config, "_attn_implementation", None), "dtype": "float16",
           "execution": "dense FP16 (no sparse / low-bit kernels)"}
    sync = lambda: torch.cuda.synchronize(dev) if dev.type == "cuda" else None
    for L in rc["prefill_lengths"]:
        ids = torch.randint(0, V, (1, L), generator=g).to(dev)
        for _ in range(rc["warmup"]):
            model(input_ids=ids, use_cache=False)
        if dev.type == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        ts = []
        for _ in range(rc["reps"]):
            sync(); t0 = time.perf_counter()
            model(input_ids=ids, use_cache=False)
            sync(); ts.append(time.perf_counter() - t0)
        out[f"prefill_{L}"] = _stats(ts)
        if dev.type == "cuda":
            out[f"prefill_{L}"]["peak_allocated_gb"] = torch.cuda.max_memory_allocated(dev) / 2**30
    P, T = rc["decode_prompt_len"], rc["decode_tokens"]
    ids = torch.randint(0, V, (1, P), generator=g).to(dev)

    def decode():
        o = model(input_ids=ids, use_cache=True)
        past, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
        sync(); t0 = time.perf_counter()
        for _ in range(T):
            o = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
        sync()
        return time.perf_counter() - t0

    for _ in range(rc["warmup"]):
        decode()
    if dev.type == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
    ts = [decode() for _ in range(rc["reps"])]
    out[f"decode_{T}"] = _stats(ts)
    out[f"decode_{T}"]["ms_per_token"] = out[f"decode_{T}"]["mean_ms"] / T
    if dev.type == "cuda":
        out[f"decode_{T}"]["peak_allocated_gb"] = torch.cuda.max_memory_allocated(dev) / 2**30
        out["weights_allocated_gb"] = torch.cuda.memory_allocated(dev) / 2**30
    return out
