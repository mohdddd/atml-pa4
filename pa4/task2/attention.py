"""Part A: exact causal attention operators on (B, H, L, d) tensors.

dense_attention     explicit S = Q K^T / sqrt(d), causal (+ optional key-padding) mask, numerically stable softmax,
                    P V. Matmuls in the input dtype; mask + softmax in FP32, P cast back to the input dtype.
                    With dtype=float32 inputs this is the FP32 numerical reference.
tiled_attention     exact blockwise online-softmax forward (running max m, normaliser l, unnormalised accumulator o,
                    FP32 statistics/accumulators). Never materialises the L x L score matrix: the largest
                    intermediate is one (block_q x block_k) score tile per (batch, head).
                    backward="autograd": plain PyTorch autograd through the Python loop. It STORES every tile's
                    intermediates (O(L^2) total), i.e. it does not keep the memory advantage in training.
                    backward="recompute": a hand-written tiled backward (torch.autograd.Function) that saves only
                    O, the row log-sum-exp and the inputs and recomputes each probability tile (the algorithm of
                    FlashAttention's backward), still as a Python loop of separate kernels.
                    Neither variant is a fused / IO-aware FlashAttention kernel.
sdpa_attention      torch.nn.functional.scaled_dot_product_attention(is_causal=True), optionally with a forced backend.

Rows with no visible key (only possible with an extra key-padding mask) are defined to output 0 (and zero grads)
in dense and tiled attention.
"""
from __future__ import annotations

import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F

NEG_INF = float("-inf")


def _visible(Lq: int, Lk: int, q0: int, k0: int, causal: bool, key_padding, device):
    """Boolean (…, Lq, Lk) visibility for query rows q0.. and key columns k0.. (True = may attend)."""
    vis = None
    if causal:
        qi = torch.arange(q0, q0 + Lq, device=device)[:, None]
        kj = torch.arange(k0, k0 + Lk, device=device)[None, :]
        vis = kj <= qi
    if key_padding is not None:  # (B, L) True = valid key
        kp = key_padding[:, None, None, k0:k0 + Lk]
        vis = kp if vis is None else (vis[None, None] & kp)
    return vis


def dense_attention(q, k, v, causal: bool = True, key_padding=None):
    d = q.shape[-1]
    acc = torch.float64 if q.dtype == torch.float64 else torch.float32  # FP64 only for the extreme-score check
    s = torch.matmul(q, k.transpose(-1, -2)).to(acc) * (1.0 / math.sqrt(d))
    vis = _visible(q.shape[-2], k.shape[-2], 0, 0, causal, key_padding, q.device)
    if vis is not None:
        s = s.masked_fill(~vis, NEG_INF)
    m = s.amax(dim=-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))  # all-masked rows: avoid (-inf) - (-inf)
    p = torch.exp(s - m)
    l = p.sum(dim=-1, keepdim=True)
    p = torch.where(l > 0, p / l.clamp_min(1e-30), torch.zeros_like(p))
    return torch.matmul(p.to(v.dtype), v)


def dense_bytes(B, H, L, dtype_bytes):
    """Rough peak bytes of dense attention forward(+backward): fp32 scores, fp32 probs, cast probs, mask."""
    n = B * H * L * L
    return {"fwd": n * (dtype_bytes + 4 + 4 + dtype_bytes) + L * L, "fwdbwd": n * (dtype_bytes + 4 * 4 + 2 * dtype_bytes) + L * L}


# ----------------------------------------------------------------------------- tiled (online softmax)
def _tiled_forward(q, k, v, block_q: int, block_k: int, causal: bool, key_padding=None):
    """Returns O (input dtype) and row log-sum-exp (FP32, -inf for rows without visible keys)."""
    B, H, L, d = q.shape
    Lk = k.shape[-2]
    scale = 1.0 / math.sqrt(d)
    out = torch.empty_like(q)
    lse = torch.empty(B, H, L, device=q.device, dtype=torch.float32)
    for q0 in range(0, L, block_q):
        qb = q[:, :, q0:q0 + block_q]
        nq = qb.shape[-2]
        m = torch.full((B, H, nq, 1), NEG_INF, device=q.device)
        l = torch.zeros(B, H, nq, 1, device=q.device)
        acc = torch.zeros(B, H, nq, d, device=q.device)
        k_end = min(Lk, q0 + nq) if causal else Lk
        for k0 in range(0, k_end, block_k):
            kb, vb = k[:, :, k0:k0 + block_k], v[:, :, k0:k0 + block_k]
            s = torch.matmul(qb, kb.transpose(-1, -2)).float() * scale
            need_mask = (causal and k0 + kb.shape[-2] - 1 > q0) or key_padding is not None
            if need_mask:
                vis = _visible(nq, kb.shape[-2], q0, k0, causal, key_padding, q.device)
                s = s.masked_fill(~vis, NEG_INF)
            m_new = torch.maximum(m, s.amax(dim=-1, keepdim=True))
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.exp(m - m_safe)  # m = -inf -> 0
            p = torch.exp(s - m_safe)
            l = alpha * l + p.sum(dim=-1, keepdim=True)
            acc = alpha * acc + torch.matmul(p.to(v.dtype), vb).float()
            m = m_new
        ok = l > 0
        out[:, :, q0:q0 + nq] = torch.where(ok, acc / l.clamp_min(1e-30), torch.zeros_like(acc)).to(q.dtype)
        lse[:, :, q0:q0 + nq] = torch.where(ok, m + torch.log(l.clamp_min(1e-30)), torch.full_like(m, NEG_INF))[..., 0]
    return out, lse


def _tiled_forward_autograd(q, k, v, block_q, block_k, causal, key_padding=None):
    """Same algorithm written with out-of-place ops only, so autograd can differentiate through the loop."""
    B, H, L, d = q.shape
    Lk = k.shape[-2]
    scale = 1.0 / math.sqrt(d)
    outs = []
    for q0 in range(0, L, block_q):
        qb = q[:, :, q0:q0 + block_q]
        nq = qb.shape[-2]
        m = torch.full((B, H, nq, 1), NEG_INF, device=q.device)
        l = torch.zeros(B, H, nq, 1, device=q.device)
        acc = torch.zeros(B, H, nq, d, device=q.device)
        k_end = min(Lk, q0 + nq) if causal else Lk
        for k0 in range(0, k_end, block_k):
            kb, vb = k[:, :, k0:k0 + block_k], v[:, :, k0:k0 + block_k]
            s = torch.matmul(qb, kb.transpose(-1, -2)).float() * scale
            if (causal and k0 + kb.shape[-2] - 1 > q0) or key_padding is not None:
                s = s.masked_fill(~_visible(nq, kb.shape[-2], q0, k0, causal, key_padding, q.device), NEG_INF)
            m_new = torch.maximum(m, s.amax(dim=-1, keepdim=True))
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.exp(m - m_safe)
            p = torch.exp(s - m_safe)
            l = alpha * l + p.sum(dim=-1, keepdim=True)
            acc = alpha * acc + torch.matmul(p.to(v.dtype), vb).float()
            m = m_new
        outs.append(torch.where(l > 0, acc / l.clamp_min(1e-30), torch.zeros_like(acc)).to(q.dtype))
    return torch.cat(outs, dim=2)


class _TiledRecompute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, block_q, block_k, causal, key_padding):
        with torch.no_grad():
            out, lse = _tiled_forward(q, k, v, block_q, block_k, causal, key_padding)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.cfg = (block_q, block_k, causal, key_padding)
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse = ctx.saved_tensors
        block_q, block_k, causal, key_padding = ctx.cfg
        B, H, L, d = q.shape
        Lk = k.shape[-2]
        scale = 1.0 / math.sqrt(d)
        dq = torch.zeros(q.shape, device=q.device, dtype=torch.float32)
        dk = torch.zeros(k.shape, device=q.device, dtype=torch.float32)
        dv = torch.zeros(v.shape, device=q.device, dtype=torch.float32)
        D = (dout.float() * out.float()).sum(-1, keepdim=True)  # rowsum(dO * O)
        lse_safe = torch.where(torch.isfinite(lse), lse, torch.full_like(lse, float("inf")))[..., None]  # exp(s-inf)=0
        for k0 in range(0, Lk, block_k):
            kb, vb = k[:, :, k0:k0 + block_k], v[:, :, k0:k0 + block_k]
            nk = kb.shape[-2]
            q_start = (k0 // block_q) * block_q if causal else 0
            for q0 in range(q_start, L, block_q):
                qb, dob = q[:, :, q0:q0 + block_q], dout[:, :, q0:q0 + block_q]
                nq = qb.shape[-2]
                s = torch.matmul(qb, kb.transpose(-1, -2)).float() * scale
                if (causal and k0 + nk - 1 > q0) or key_padding is not None:
                    s = s.masked_fill(~_visible(nq, nk, q0, k0, causal, key_padding, q.device), NEG_INF)
                p = torch.exp(s - lse_safe[:, :, q0:q0 + nq])
                dv[:, :, k0:k0 + nk] += torch.matmul(p.to(dob.dtype).transpose(-1, -2), dob).float()
                dp = torch.matmul(dob, vb.transpose(-1, -2)).float()
                ds = p * (dp - D[:, :, q0:q0 + nq])
                dsc = ds.to(q.dtype)
                dq[:, :, q0:q0 + nq] += torch.matmul(dsc, kb).float() * scale
                dk[:, :, k0:k0 + nk] += torch.matmul(dsc.transpose(-1, -2), qb).float() * scale
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, None, None, None


def tiled_attention(q, k, v, block_q: int = 128, block_k: int = 128, causal: bool = True, key_padding=None,
                    backward: str = "recompute"):
    if backward == "recompute":
        return _TiledRecompute.apply(q, k, v, block_q, block_k, causal, key_padding)
    if backward == "autograd":
        return _tiled_forward_autograd(q, k, v, block_q, block_k, causal, key_padding)
    raise ValueError(backward)


def tiled_intermediate_elements(B, H, block_q, block_k, d):
    """Largest live intermediates of the tiled forward: one score tile + one probability tile, O(L)-free."""
    return {"score_tile": B * H * block_q * block_k, "stats_per_row": 2, "accumulator": B * H * block_q * d}


# ----------------------------------------------------------------------------- SDPA
BACKENDS = {}
try:  # torch >= 2.3
    from torch.nn.attention import SDPBackend, sdpa_kernel

    BACKENDS = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
                "math": SDPBackend.MATH}
    if hasattr(SDPBackend, "CUDNN_ATTENTION"):
        BACKENDS["cudnn"] = SDPBackend.CUDNN_ATTENTION
except ImportError:  # pragma: no cover
    sdpa_kernel = None


def backend_ctx(name: str):
    if name in (None, "default"):
        return nullcontext()
    return sdpa_kernel([BACKENDS[name]])


def sdpa_attention(q, k, v, causal: bool = True, attn_mask=None, backend: str = "default"):
    with backend_ctx(backend):
        if attn_mask is not None:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


_OPS = {
    "_scaled_dot_product_flash_attention": "flash",
    "_scaled_dot_product_flash_attention_for_cpu": "flash_cpu",
    "_scaled_dot_product_efficient_attention": "efficient",
    "_scaled_dot_product_cudnn_attention": "cudnn",
    "_scaled_dot_product_attention_math": "math",
    "_scaled_dot_product_fused_attention_overrideable": "overrideable",
}


def detect_backend(fn) -> str:
    """Run fn() once under the profiler and report which SDPA implementation op was dispatched."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU]) as prof:
        fn()
    names = {e.name.split("::")[-1] for e in prof.events()}
    found = [v for k, v in _OPS.items() if k in names]
    return "+".join(sorted(set(found))) if found else "unknown"
