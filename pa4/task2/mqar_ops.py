"""Part B attention mechanisms on (B, H, T, d) tensors (FP32 in training).

All operators are causal. Masks follow the manual exactly:
  sliding window W:  query i sees keys j in [i - W + 1, i]                      (W positions incl. itself)
  dilated:           query i sees keys j = i - o, o in {0, 4, ..., 252}, j >= 0  (64 positions)
  local/dilated mix: heads 0-1 use the W=64 window, heads 2-3 the dilated pattern (every block)
  linear (ELU+1):    S_t = S_{t-1} + phi(k_t) v_t^T, z_t = z_{t-1} + phi(k_t), a_t = phi(q_t)^T S_t / (phi(q_t)^T z_t + eps)
  delta rule (B3):   S_t = S_{t-1} + beta_t (v_t - S_{t-1} phi(k_t)) phi(k_t)^T, a_t = S_t phi(q_t),
                     phi(x) = [ELU(x) + 1, 1] / ||[ELU(x) + 1, 1]||_2
Two implementations are kept for the structured patterns: an explicit dense boolean mask passed to SDPA (used for
training; a correctness implementation, its T x T storage is NOT an efficient sparse kernel) and a structured
O(T * 64) implementation (blocked window / gathered dilated keys) used in the forward-only sweep and checked equal.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------- masks
def window_mask(T: int, W: int, device=None) -> torch.Tensor:
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    return (j <= i) & (j > i - W)


def dilated_mask(T: int, offsets, device=None) -> torch.Tensor:
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    off = i - j
    allowed = torch.zeros(T, T, dtype=torch.bool, device=device)
    for o in offsets:
        allowed |= off == o
    return allowed


def local_dilated_mask(T, W, offsets, n_heads, device=None):
    """(H, T, T): first half of the heads local window, second half dilated."""
    loc, dil = window_mask(T, W, device), dilated_mask(T, offsets, device)
    h = n_heads // 2
    return torch.stack([loc] * h + [dil] * (n_heads - h))


def offsets_from(cfg_offsets) -> list[int]:
    return list(range(cfg_offsets["start"], cfg_offsets["stop"] + 1, cfg_offsets["step"]))


def masked_sdpa(q, k, v, mask):
    """mask: (T, T) or (H, T, T) bool, True = attend."""
    if mask.dim() == 2:
        mask = mask[None, None]
    elif mask.dim() == 3:
        mask = mask[None]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def topk_attention(q, k, v, kk: int):
    """Content-selected top-k: full causal scores, keep the kk largest per query (ties: lower index), renormalise.
    Quadratic score computation (the selection itself needs all scores)."""
    T, d = q.shape[-2], q.shape[-1]
    s = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(d)
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
    s = s.masked_fill(~causal, float("-inf"))
    kk = min(kk, T)
    thr = torch.topk(s, kk, dim=-1).values[..., -1:]
    keep = (s >= thr) & causal
    # exact ties at the threshold could keep > kk; break them by position (lower index first)
    over = keep.sum(-1, keepdim=True) > kk
    if bool(over.any()):
        rank = torch.cumsum(keep.int(), dim=-1)
        keep = keep & ((s > thr) | (rank <= kk))
    s = s.masked_fill(~keep, float("-inf"))
    return torch.matmul(torch.softmax(s, dim=-1), v)


# ----------------------------------------------------------------------------- structured sparse (sweep)
def sliding_blocked(q, k, v, W: int):
    """Exact sliding window: query block [c, c+W) attends keys [c-W, c+W) with the window mask. O(T * W)."""
    B, H, T, d = q.shape
    outs = []
    for c in range(0, T, W):
        qb = q[:, :, c:c + W]
        k0 = max(0, c - W)
        kb, vb = k[:, :, k0:c + W], v[:, :, k0:c + W]
        i = torch.arange(c, c + qb.shape[-2], device=q.device)[:, None]
        j = torch.arange(k0, k0 + kb.shape[-2], device=q.device)[None, :]
        outs.append(masked_sdpa(qb, kb, vb, (j <= i) & (j > i - W)))
    return torch.cat(outs, dim=2)


def dilated_gather(q, k, v, offsets):
    """Exact dilated attention by gathering the len(offsets) candidate keys of every query. O(T * n_offsets)."""
    B, H, T, d = q.shape
    off = torch.tensor(offsets, device=q.device)
    idx = torch.arange(T, device=q.device)[:, None] - off[None, :]  # (T, n)
    valid = idx >= 0
    idx = idx.clamp_min(0)
    kg = k[:, :, idx]  # (B, H, T, n, d)
    vg = v[:, :, idx]
    s = torch.einsum("bhtd,bhtnd->bhtn", q, kg) / math.sqrt(d)
    s = s.masked_fill(~valid, float("-inf"))
    return torch.einsum("bhtn,bhtnd->bhtd", torch.softmax(s, -1), vg)


def local_dilated_structured(q, k, v, W, offsets):
    h = q.shape[1] // 2
    return torch.cat([sliding_blocked(q[:, :h], k[:, :h], v[:, :h], W),
                      dilated_gather(q[:, h:], k[:, h:], v[:, h:], offsets)], dim=1)


# ----------------------------------------------------------------------------- linear attention (ELU+1)
def elu1(x):
    return F.elu(x) + 1.0


def linear_chunked(q, k, v, eps: float = 1e-6, chunk: int = 64):
    """Exact causal linear attention, chunkwise: intra-chunk masked products + inter-chunk running state."""
    fq, fk = elu1(q), elu1(k)
    B, H, T, d = q.shape
    dv = v.shape[-1]
    S = q.new_zeros(B, H, d, dv)
    z = q.new_zeros(B, H, d)
    outs = []
    for c in range(0, T, chunk):
        qc, kc, vc = fq[:, :, c:c + chunk], fk[:, :, c:c + chunk], v[:, :, c:c + chunk]
        n = qc.shape[-2]
        m = torch.tril(torch.ones(n, n, dtype=q.dtype, device=q.device))
        a = torch.matmul(qc, kc.transpose(-1, -2)) * m
        num = torch.matmul(a, vc) + torch.matmul(qc, S)
        den = a.sum(-1) + torch.einsum("bhtd,bhd->bht", qc, z)
        outs.append(num / (den[..., None] + eps))
        S = S + torch.matmul(kc.transpose(-1, -2), vc)
        z = z + kc.sum(-2)
    return torch.cat(outs, dim=2)


def linear_prefix(q, k, v, eps: float = 1e-6):
    """Reference form that materialises the (B, H, T, d, d) prefix-sum tensor of phi(k) v^T (labelled in the sweep)."""
    fq, fk = elu1(q), elu1(k)
    S = torch.cumsum(fk[..., :, None] * v[..., None, :], dim=2)
    z = torch.cumsum(fk, dim=2)
    num = torch.einsum("bhtd,bhtde->bhte", fq, S)
    den = (fq * z).sum(-1, keepdim=True)
    return num / (den + eps)


def linear_recurrent(q, k, v, eps: float = 1e-6):
    """Token-by-token recurrence with the persistent (d x d) state and (d) normaliser (inference form)."""
    fq, fk = elu1(q), elu1(k)
    B, H, T, d = q.shape
    S = q.new_zeros(B, H, d, v.shape[-1])
    z = q.new_zeros(B, H, d)
    out = []
    for t in range(T):
        S = S + fk[:, :, t, :, None] * v[:, :, t, None, :]
        z = z + fk[:, :, t]
        num = torch.einsum("bhd,bhde->bhe", fq[:, :, t], S)
        den = (fq[:, :, t] * z).sum(-1, keepdim=True)
        out.append(num / (den + eps))
    return torch.stack(out, dim=2)


# ----------------------------------------------------------------------------- delta rule (B3)
def delta_phi(x):
    f = torch.cat([elu1(x), torch.ones_like(x[..., :1])], dim=-1)
    return f / f.norm(dim=-1, keepdim=True)


def delta_parallel(q, k, v, beta):
    """Exact delta rule via S_t = sum_{j<=t} u_j phi(k_j)^T with u = (I + diag(beta) A)^{-1} diag(beta) V,
    A_{tj} = phi(k_t).phi(k_j) for j < t (strictly lower). Output o_t = sum_{j<=t} u_j (phi(k_j).phi(q_t)).
    beta: (B, H, T). Quadratic in T (training form at T = 256)."""
    fq, fk = delta_phi(q), delta_phi(k)
    T = q.shape[-2]
    G = torch.matmul(fk, fk.transpose(-1, -2))
    strict = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device), -1)
    A = G * strict
    M = torch.eye(T, device=q.device, dtype=q.dtype) + beta[..., :, None] * A
    U = torch.linalg.solve_triangular(M, beta[..., None] * v, upper=False, unitriangular=True)
    P = torch.matmul(fq, fk.transpose(-1, -2)) * torch.tril(torch.ones(T, T, dtype=q.dtype, device=q.device))
    return torch.matmul(P, U)


def delta_recurrent(q, k, v, beta):
    """Inference form: persistent state S in R^{d_v x (d+1)} per head."""
    fq, fk = delta_phi(q), delta_phi(k)
    B, H, T, dk = fk.shape
    S = q.new_zeros(B, H, v.shape[-1], dk)
    out = []
    for t in range(T):
        kt = fk[:, :, t]
        pred = torch.einsum("bhek,bhk->bhe", S, kt)
        S = S + beta[:, :, t, None, None] * (v[:, :, t] - pred)[..., None] * kt[..., None, :]
        out.append(torch.einsum("bhek,bhk->bhe", S, fq[:, :, t]))
    return torch.stack(out, dim=2)


# ----------------------------------------------------------------------------- theory
def accessible_positions(mech: str, T: int, W: int, offsets, n_heads: int) -> dict:
    """Per-query count of candidate key/value positions one attention layer can read (per head, averaged
    over heads for the local/dilated mix) and the total causal attended pairs per head at length T."""
    i = torch.arange(T)
    dense = i + 1
    win = torch.clamp(i + 1, max=W)
    off = torch.tensor(offsets)
    dil = (off[None, :] <= i[:, None]).sum(1)
    per = {"dense": dense, "sliding": win, "topk": torch.clamp(i + 1, max=64)}
    if mech in per:
        c = per[mech].double()
        return {"pairs_per_head": int(c.sum()), "mean_positions_per_query": float(c.mean()),
                "max_positions_per_query": int(c.max())}
    if mech == "local_dilated":
        h = n_heads // 2
        tot = h * win.sum() + (n_heads - h) * dil.sum()
        return {"pairs_per_head": float(tot / n_heads), "pairs_local_head": int(win.sum()), "pairs_dilated_head": int(dil.sum()),
                "mean_positions_per_query": float((h * win + (n_heads - h) * dil).double().mean() / n_heads),
                "max_positions_per_query": int(max(win.max(), dil.max()))}
    if mech in ("linear", "delta"):
        return {"pairs_per_head": 0, "mean_positions_per_query": 0.0, "max_positions_per_query": 0,
                "note": "no attended positions; reads a fixed-size state"}
    raise ValueError(mech)


def state_elements_per_layer(mech: str, T: int, W: int, n_offsets_max: int, n_heads: int, d_head: int) -> dict:
    """Persistent inference state per layer at sequence position T (elements, before precision):
    softmax methods cache K and V of every position they may still read in the future."""
    kv = 2 * d_head  # K and V per position per head
    if mech == "dense":
        return {"elements": n_heads * T * kv, "what": "full KV cache"}
    if mech == "sliding":
        return {"elements": n_heads * (W - 1) * kv, "what": "last W-1 positions' K, V"}
    if mech == "local_dilated":
        h = n_heads // 2
        return {"elements": h * (W - 1) * kv + (n_heads - h) * min(T, 252) * kv,
                "what": "local heads: last 63 positions; dilated heads: last 252 positions (offsets up to 252)"}
    if mech == "linear":
        return {"elements": n_heads * (d_head * d_head + d_head), "what": "S (d x d) + z (d) per head"}
    if mech == "delta":
        return {"elements": n_heads * (d_head * (d_head + 1)), "what": "S (d_v x (d+1)) per head"}
    raise ValueError(mech)
