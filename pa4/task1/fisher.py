"""Empirical-Fisher traces per eligible projection (Q3 sensitivity candidate, HAWQ-V2 style).

For each calibration sequence i the gradient g_i of its mean next-token NLL (511 targets) w.r.t. every
eligible weight is computed on the unchanged FP16 model (static loss scale, halved and the sequence redone
if any gradient overflows; overflow retries are logged). trace_p = (1/n) sum_i ||g_i,p||^2;
mean_fisher_p = trace_p / numel_p. Q3 damage estimate: Omega_p(b) = mean_fisher_p * ||W_eff,b - W||_F^2.
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from pa4.task1.modeling import eligible


def fisher_traces(model, ids: torch.Tensor, init_scale: float = 4096.0) -> dict:
    dev = next(model.parameters()).device
    mats = eligible(model)
    for _, _, m in mats:
        m.weight.requires_grad_(True)
    sums = {(l, p): 0.0 for l, p, _ in mats}
    retries, scale = 0, init_scale
    t0 = time.perf_counter()
    try:
        for i in range(len(ids)):
            x = ids[i:i + 1].to(dev)
            while True:
                model.zero_grad(set_to_none=True)
                h = model.model(input_ids=x).last_hidden_state[:, :-1]
                logits = model.lm_head(h).float()
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
                (loss * scale).backward()
                if all(bool(torch.isfinite(m.weight.grad).all()) for _, _, m in mats):
                    break
                scale /= 2
                retries += 1
                if scale < 1:
                    raise RuntimeError("gradient overflow even without loss scaling")
            for l, p, m in mats:
                sums[(l, p)] += float((m.weight.grad.float() / scale).pow(2).sum())
    finally:
        model.zero_grad(set_to_none=True)
        for _, _, m in mats:
            m.weight.requires_grad_(False)
    n = len(ids)
    return {
        "sequences": n, "final_loss_scale": scale, "overflow_retries": retries, "seconds": time.perf_counter() - t0,
        "rows": [dict(layer=l, proj=p, trace=sums[(l, p)] / n, numel=m.weight.numel(),
                      mean_fisher=sums[(l, p)] / n / m.weight.numel()) for l, p, m in mats],
    }
