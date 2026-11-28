"""Part C: packed KV-cache storage, the five compressed-cache policies and their exact byte accounting.

Quantizer (identical for every layout and bit width; group = 64 elements):
  scale = (max - min) / (2^b - 1) computed in FP32, stored FP16 (a zero FP16 scale is stored as 1.0);
  offset = min, stored FP16; q = clamp(round_half_even((x - offset) / scale), 0, 2^b - 1) with the stored FP16
  scale/offset; x_hat = q * scale + offset (FP32, cast to FP16). Codes packed little-endian within a byte
  (INT4: 2 per byte, low nibble first; INT2: 4 per byte). Bytes per group = 64 b / 8 + 2 (scale) + 2 (offset).
  The zero point is the FP16 offset (no separate integer zero point).
Layouts on a (B, H, T, d) tensor:
  channel-wise ("channel"):  groups of 64 consecutive tokens of one channel (KIVI-style keys)
  token-wise   ("token"):    groups of 64 consecutive channels of one token (d = 128 -> 2 groups per token)
Trailing rule (both INT4 layouts): only complete 64-token blocks are quantized; the last L mod 64 tokens stay FP16
for K and V, and new tokens are appended in FP16; whenever the FP16 tail holds >= 64 tokens the oldest complete
64-token block is quantized before the next forward (prompt suffix and generated tokens included).

A PolicyLayer stores [packed groups | FP16 tokens]; update() returns the dequantized packed part concatenated with
the FP16 tokens and the new tokens (one layer materialised at a time, then ordinary SDPA). Keys are stored after
rotary embedding, so a retained key keeps its original absolute position; new tokens are run with logical
position_ids (original positions) and physical cache_position (actual cache length).
"""
from __future__ import annotations

import math

import torch
from transformers.cache_utils import Cache, DynamicCache, DynamicLayer

GROUP = 64


# ============================================================================= quantization
def quantize(x: torch.Tensor, bits: int):
    """x (..., 64) -> codes uint8 (..., 64 * bits / 8), scale FP16 (...), offset FP16 (...)."""
    assert x.shape[-1] == GROUP
    xf = x.float()
    mn, mx = xf.amin(-1), xf.amax(-1)
    qmax = 2**bits - 1
    scale = ((mx - mn) / qmax).to(torch.float16)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    off = mn.to(torch.float16)
    q = torch.clamp(torch.round((xf - off.float()[..., None]) / scale.float()[..., None]), 0, qmax).to(torch.uint8)
    per = 8 // bits
    q = q.view(*q.shape[:-1], GROUP // per, per)
    packed = torch.zeros(q.shape[:-1], dtype=torch.uint8, device=x.device)
    for i in range(per):
        packed |= q[..., i] << (bits * i)
    return packed, scale, off


def dequantize(packed: torch.Tensor, scale: torch.Tensor, off: torch.Tensor, bits: int, dtype=torch.float16):
    per = 8 // bits
    mask = 2**bits - 1
    q = torch.stack([(packed >> (bits * i)) & mask for i in range(per)], dim=-1).reshape(*packed.shape[:-1], GROUP)
    return (q.float() * scale.float()[..., None] + off.float()[..., None]).to(dtype)


def pack_tokens(x: torch.Tensor, layout: str, bits: int) -> dict:
    """x (B, H, 64 g, d) -> packed representation of g complete token blocks."""
    B, H, T, d = x.shape
    assert T % GROUP == 0
    if layout == "channel":
        g = x.view(B, H, T // GROUP, GROUP, d).transpose(-1, -2)  # (B, H, g, d, 64)
    elif layout == "token":
        assert d % GROUP == 0
        g = x.view(B, H, T, d // GROUP, GROUP)  # (B, H, T, d/64, 64)
    else:
        raise ValueError(layout)
    c, s, o = quantize(g, bits)
    return {"codes": c, "scale": s, "off": o, "layout": layout, "bits": bits, "T": T, "d": d}


def unpack_tokens(p: dict, dtype=torch.float16) -> torch.Tensor:
    x = dequantize(p["codes"], p["scale"], p["off"], p["bits"], dtype)
    if p["layout"] == "channel":
        B, H, g, d, _ = x.shape
        return x.transpose(-1, -2).reshape(B, H, g * GROUP, d)
    B, H, T, n, _ = x.shape
    return x.reshape(B, H, T, n * GROUP)


def cat_packed(a: dict | None, b: dict) -> dict:
    if a is None:
        return b
    dim = 2  # token-block axis for both layouts (channel: g, token: T)
    return {**a, "codes": torch.cat([a["codes"], b["codes"]], dim), "scale": torch.cat([a["scale"], b["scale"]], dim),
            "off": torch.cat([a["off"], b["off"]], dim), "T": a["T"] + b["T"]}


def packed_nbytes(p: dict | None) -> int:
    if p is None:
        return 0
    return sum(p[k].numel() * p[k].element_size() for k in ("codes", "scale", "off"))


def clone_packed(p):
    return None if p is None else {**p, "codes": p["codes"].clone(), "scale": p["scale"].clone(), "off": p["off"].clone()}


# ============================================================================= cache layers
class PolicyLayer(DynamicLayer):
    """[packed K/V groups (optional)] + [FP16 K/V tokens]; optional streaming quantization of the FP16 tail."""

    def __init__(self, keys16, values16, kpack=None, vpack=None, stream_layouts=None, index=None):
        super().__init__()
        self.keys, self.values = keys16, values16
        self.dtype, self.device = keys16.dtype, keys16.device
        self.is_initialized = True
        self.kpack, self.vpack = kpack, vpack
        self.stream = stream_layouts  # None or (k_layout, v_layout, bits)
        self.index = index            # stored position indices (accounting only), int16
        self.flushes = 0

    def _flush(self):
        n = self.keys.shape[-2]
        if self.stream is None or n < GROUP:
            return
        m = (n // GROUP) * GROUP
        kl, vl, bits = self.stream
        self.kpack = cat_packed(self.kpack, pack_tokens(self.keys[:, :, :m].contiguous(), kl, bits))
        self.vpack = cat_packed(self.vpack, pack_tokens(self.values[:, :, :m].contiguous(), vl, bits))
        self.keys, self.values = self.keys[:, :, m:].contiguous(), self.values[:, :, m:].contiguous()
        self.flushes += m // GROUP

    def update(self, key_states, value_states, cache_kwargs=None):
        self._flush()  # complete 64-token blocks from earlier steps become quantized before this step
        self.keys = torch.cat([self.keys, key_states], dim=-2)
        self.values = torch.cat([self.values, value_states], dim=-2)
        if self.kpack is None:
            return self.keys, self.values
        return (torch.cat([unpack_tokens(self.kpack, self.dtype), self.keys], dim=-2),
                torch.cat([unpack_tokens(self.vpack, self.dtype), self.values], dim=-2))

    def packed_tokens(self):
        return 0 if self.kpack is None else self.kpack["T"]

    def get_seq_length(self) -> int:
        return self.packed_tokens() + self.keys.shape[-2]

    def nbytes(self) -> dict:
        fp16 = self.keys.numel() * self.keys.element_size() + self.values.numel() * self.values.element_size()
        packed = packed_nbytes(self.kpack) + packed_nbytes(self.vpack)
        idx = 0 if self.index is None else self.index.numel() * self.index.element_size()
        return {"fp16": fp16, "packed": packed, "index": idx, "total": fp16 + packed + idx}

    def clone(self):
        c = PolicyLayer(self.keys.clone(), self.values.clone(), clone_packed(self.kpack), clone_packed(self.vpack),
                        self.stream, None if self.index is None else self.index.clone())
        c.flushes = self.flushes
        if hasattr(self, "low_index"):
            c.low_index = self.low_index
        return c


class PolicyCache(Cache):
    def __init__(self, layers):
        super().__init__(layers=layers)

    def nbytes(self) -> dict:
        tot = {"fp16": 0, "packed": 0, "index": 0, "total": 0}
        for l in self.layers:
            for k, v in l.nbytes().items():
                tot[k] += v
        return tot

    def clone(self):
        return PolicyCache([l.clone() for l in self.layers])


def dynamic_to_kv(cache: DynamicCache):
    return [(l.keys, l.values) for l in cache.layers]


def clone_dynamic(cache: DynamicCache, upto: int | None = None) -> DynamicCache:
    new = DynamicCache()
    for i, l in enumerate(cache.layers):
        k, v = (l.keys, l.values) if upto is None else (l.keys[:, :, :upto], l.values[:, :, :upto])
        new.update(k.clone(), v.clone(), i)
    return new


# ============================================================================= byte formulas
def fp16_bytes(L, nl, hkv, dh):
    """M16(L) = 4 nl Hkv dh L."""
    return 4 * nl * hkv * dh * L


def int_bytes(L, nl, hkv, dh, bits):
    """M_b(L) = 2 nl Hkv dh [floor(L/64)(64 b/8 + 4) + 2 (L mod 64)]   (manual's formula)."""
    return 2 * nl * hkv * dh * ((L // GROUP) * (GROUP * bits // 8 + 4) + 2 * (L % GROUP))


def eviction_positions(budget, nl, hkv, dh, index_bytes):
    """Largest N with N * (FP16 K+V per position over all layers/heads + index bytes) <= budget."""
    per = 4 * nl * hkv * dh + nl * hkv * index_bytes
    return budget // per


def hybrid_bytes(n_fp16, L, nl, hkv, dh, low_bits, index_bytes):
    """FP16 K/V for n_fp16 selected positions + their indices + low-bit channel-K/token-V groups of the complete
    64-token blocks of the remaining L - n_fp16 positions + FP16 for the incomplete remainder (per layer x KV head)."""
    n_low = L - n_fp16
    g, r = n_low // GROUP, n_low % GROUP
    per_group_tokens = 2 * dh * (GROUP * low_bits // 8 + 4)  # K: dh channel groups; V: 64 tokens x dh/64 groups (same)
    per_head = n_fp16 * (4 * dh + index_bytes) + g * per_group_tokens + r * 4 * dh
    return nl * hkv * per_head


def hybrid_choose(budget, L, nl, hkv, dh, low_bits, index_bytes, min_fp16):
    """Largest number of FP16 positions (>= min_fp16) whose total hybrid bytes do not exceed the budget."""
    for n in range(L, min_fp16 - 1, -1):
        if hybrid_bytes(n, L, nl, hkv, dh, low_bits, index_bytes) <= budget:
            return n
    raise ValueError("hybrid cannot meet the budget with the safeguard positions")


# ============================================================================= policies (context cache -> PolicyCache)
def sink_recent_indices(L, n, sink):
    n = min(n, L)
    return torch.cat([torch.arange(min(sink, n)), torch.arange(L - (n - min(sink, n)), L)]).unique(sorted=True)


def qa_indices(importance: torch.Tensor, n: int, sink: int, recent: int) -> torch.Tensor:
    """importance (nl, H, L) FP32 -> indices (nl, H, n): 8 sink + 64 recent always, then highest importance
    (ties: lower position first), sorted ascending."""
    nl, H, L = importance.shape
    n = min(n, L)
    safe = torch.zeros(L, dtype=torch.bool, device=importance.device)
    safe[:sink] = True
    safe[max(0, L - recent):] = True
    m = n - int(safe.sum())
    assert m >= 0
    score = importance.clone().masked_fill(safe, float("-inf"))
    # stable descending order: sort by (-score, position)
    order = torch.argsort(-score, dim=-1, stable=True)[..., :m]
    sel = torch.zeros(nl, H, L, dtype=torch.bool, device=importance.device)
    sel.scatter_(-1, order, True)
    sel |= safe
    idx = torch.nonzero(sel.view(-1, L), as_tuple=False)[:, 1].view(nl, H, n)
    return idx


def gather_tokens(x, idx):
    """x (B, H, L, d), idx (H, n) -> (B, H, n, d)."""
    B, H, L, d = x.shape
    return torch.gather(x, 2, idx[None, :, :, None].expand(B, H, idx.shape[-1], d).to(x.device))


def build_eviction(kv, idx_per_layer, store_index: bool):
    """idx_per_layer: list (per layer) of (H, n) indices or a single (n,) shared index."""
    layers = []
    for li, (k, v) in enumerate(kv):
        idx = idx_per_layer[li]
        if idx.dim() == 1:
            idx = idx[None].expand(k.shape[1], -1)
        layers.append(PolicyLayer(gather_tokens(k, idx).contiguous(), gather_tokens(v, idx).contiguous(),
                                  index=idx.to(torch.int16).contiguous() if store_index else None))
    return PolicyCache(layers)


def build_quant(kv, k_layout, v_layout, bits, stream=True):
    layers = []
    for k, v in kv:
        L = k.shape[-2]
        m = (L // GROUP) * GROUP
        kp = pack_tokens(k[:, :, :m].contiguous(), k_layout, bits) if m else None
        vp = pack_tokens(v[:, :, :m].contiguous(), v_layout, bits) if m else None
        layers.append(PolicyLayer(k[:, :, m:].contiguous(), v[:, :, m:].contiguous(), kp, vp,
                                  stream_layouts=(k_layout, v_layout, bits) if stream else None))
    return PolicyCache(layers)


def build_hybrid(kv, fp16_idx, low_bits):
    """fp16_idx: list per layer of (H, n16) FP16 indices; remaining positions (ascending) -> complete 64-token blocks
    at low_bits (channel K / token V), their incomplete remainder FP16. New tokens stay FP16 (no streaming)."""
    layers = []
    for li, (k, v) in enumerate(kv):
        B, H, L, d = k.shape
        idx = fp16_idx[li]
        sel = torch.zeros(H, L, dtype=torch.bool, device=k.device)
        sel.scatter_(1, idx.to(k.device), True)
        comp = torch.nonzero(~sel, as_tuple=False)[:, 1].view(H, -1)  # ascending per head
        n_low = comp.shape[1]
        m = (n_low // GROUP) * GROUP
        klow, vlow = gather_tokens(k, comp), gather_tokens(v, comp)
        kp = pack_tokens(klow[:, :, :m].contiguous(), "channel", low_bits) if m else None
        vp = pack_tokens(vlow[:, :, :m].contiguous(), "token", low_bits) if m else None
        k16 = torch.cat([klow[:, :, m:], gather_tokens(k, idx)], dim=2).contiguous()
        v16 = torch.cat([vlow[:, :, m:], gather_tokens(v, idx)], dim=2).contiguous()
        layer = PolicyLayer(k16, v16, kp, vp, index=idx.to(torch.int16).contiguous())
        layer.low_index = comp[:, :m]  # implied by the stored FP16 indices (complement, ascending); not stored
        layers.append(layer)
    return PolicyCache(layers)


def build_keepall(kv):
    """100 % retention through the cache-editing path (gather with all indices) - C1 validation."""
    L = kv[0][0].shape[-2]
    return build_eviction(kv, [torch.arange(L, device=kv[0][0].device)] * len(kv), store_index=False)


def reconstruction_errors(kv, cache: PolicyCache, L: int) -> dict:
    """Relative Frobenius error of the dequantized packed context part vs the FP16 originals (quantized layouts only)."""
    ek, ev, nk, nv = 0.0, 0.0, 0.0, 0.0
    per_layer = []
    for (k, v), layer in zip(kv, cache.layers):
        if layer.kpack is None:
            continue
        T = layer.kpack["T"]
        low = getattr(layer, "low_index", None)
        k0, v0 = (k[:, :, :T], v[:, :, :T]) if low is None else (gather_tokens(k, low), gather_tokens(v, low))
        kh, vh = unpack_tokens(layer.kpack).float(), unpack_tokens(layer.vpack).float()
        dk = (kh - k0.float()).pow(2).sum().item()
        dv = (vh - v0.float()).pow(2).sum().item()
        sk, sv = k0.float().pow(2).sum().item(), v0.float().pow(2).sum().item()
        per_layer.append({"k_rel": math.sqrt(dk / sk), "v_rel": math.sqrt(dv / sv)})
        ek, ev, nk, nv = ek + dk, ev + dv, nk + sk, nv + sv
    if not per_layer:
        return {}
    return {"k_rel_fro": math.sqrt(ek / nk), "v_rel_fro": math.sqrt(ev / nv), "per_layer": per_layer}
