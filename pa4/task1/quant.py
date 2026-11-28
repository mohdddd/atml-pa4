"""Group-wise asymmetric weight-only post-training quantization (Q1), AWQ-style activation-aware scaling (Q2),
packing, and packed-byte accounting. The same quantizer is used by Q1, Q2 and Q3.

Quantizer (per output row, groups of g = 128 consecutive input columns):
    s = max((w_max - w_min) / (2^b - 1), 1e-5)  -> stored as FP16; the FP16 value is used to quantize
    z = clamp(round(-w_min / s), 0, 2^b - 1)    -> integer zero-point, stored packed at b bits
    q = clamp(round(w / s) + z, 0, 2^b - 1)     -> b-bit unsigned codes
    w_hat = s * (q - z)                          -> dequantized ("fake-quantized") FP16 weight
round() is round-half-to-even (torch.round). No clipping search. If d_in is not a multiple of g, the last
group of a row is shorter (its min/max use only real columns) and the code stream is not padded per group.
Packing: the codes of a matrix are written row-major as one little-endian bitstream (value i occupies bits
[i*b, (i+1)*b)), zero-padded to a whole byte at the end of the matrix; zero-points use the same packing at
b bits; scales are FP16. Packed bytes of a matrix = ceil(n*b/8) + 2*G + ceil(G*b/8) with G = d_out*ceil(d_in/g).
"""
from __future__ import annotations

import math

import torch

from pa4.task1.modeling import INPUT_KEY, PROJS, Blocks, InputStats, layers, proj

GROUP = 128


def quantize(W: torch.Tensor, b: int, g: int = GROUP) -> dict:
    """W: [d_out, d_in] (any float dtype). Returns codes, FP16 scales, zero-points and the FP32 dequantization."""
    dout, din = W.shape
    Wf = W.float()
    ng = math.ceil(din / g)
    pad = ng * g - din
    if pad:  # replicate the last real column: min/max of the short group are unchanged
        Wf = torch.cat([Wf, Wf[:, -1:].expand(dout, pad)], dim=1)
    Wg = Wf.reshape(dout, ng, g)
    qmax = 2 ** b - 1
    wmax, wmin = Wg.amax(dim=2), Wg.amin(dim=2)
    scale = ((wmax - wmin) / qmax).clamp(min=1e-5).half().float()
    zero = torch.round(-wmin / scale).clamp(0, qmax)
    q = torch.clamp(torch.round(Wg / scale[..., None]) + zero[..., None], 0, qmax)
    deq = (q - zero[..., None]) * scale[..., None]
    q = q.reshape(dout, ng * g)[:, :din].to(torch.uint8)
    deq = deq.reshape(dout, ng * g)[:, :din]
    return {"q": q, "scale": scale.half(), "zero": zero.to(torch.uint8), "deq": deq, "bits": b, "group": g}


def fake_quant(W: torch.Tensor, b: int, g: int = GROUP) -> torch.Tensor:
    return quantize(W, b, g)["deq"]


def pack_bits(codes: torch.Tensor, b: int) -> torch.Tensor:
    """Flattened codes (< 2^b) -> uint8 little-endian bitstream, zero-padded to a byte boundary."""
    v = codes.reshape(-1).to(torch.int32)
    bits = ((v[:, None] >> torch.arange(b, device=v.device, dtype=torch.int32)) & 1).to(torch.uint8).reshape(-1)
    pad = (-bits.numel()) % 8
    if pad:
        bits = torch.cat([bits, torch.zeros(pad, dtype=torch.uint8, device=bits.device)])
    w = (1 << torch.arange(8, device=bits.device, dtype=torch.int32))
    return (bits.reshape(-1, 8).to(torch.int32) * w).sum(1).to(torch.uint8)


def unpack_bits(packed: torch.Tensor, b: int, n: int) -> torch.Tensor:
    bits = ((packed.to(torch.int32)[:, None] >> torch.arange(8, device=packed.device, dtype=torch.int32)) & 1).reshape(-1)
    bits = bits[: n * b].reshape(n, b)
    return (bits * (1 << torch.arange(b, device=packed.device, dtype=torch.int32))).sum(1).to(torch.uint8)


def matrix_bytes(dout: int, din: int, b: int, g: int = GROUP) -> dict:
    G = dout * math.ceil(din / g)
    payload = math.ceil(dout * din * b / 8)
    meta = 2 * G + math.ceil(G * b / 8)
    return {"payload": payload, "scales": 2 * G, "zeros": math.ceil(G * b / 8), "metadata": meta, "total": payload + meta}


def packed_bytes_actual(qd: dict) -> dict:
    """Bytes of the actually packed arrays (checks matrix_bytes); also verifies the unpacked round trip."""
    b = qd["bits"]
    pq = pack_bits(qd["q"], b)
    pz = pack_bits(qd["zero"], b)
    ok = bool(torch.equal(unpack_bits(pq, b, qd["q"].numel()), qd["q"].reshape(-1)))
    return {"payload": pq.numel(), "scales": qd["scale"].numel() * 2, "zeros": pz.numel(),
            "total": pq.numel() + qd["scale"].numel() * 2 + pz.numel(), "roundtrip_ok": ok}


@torch.no_grad()
def rtn_quantize(model, bits: dict, check_packing: bool = True) -> dict:
    """Q1 (and the final step of Q2/Q3): replace every eligible weight by its dequantized value.
    bits: {(layer, proj): b}. Returns per-matrix packed-byte records (formula and actual packing)."""
    rec = {}
    for li, layer in enumerate(layers(model)):
        for p in PROJS:
            m = proj(layer, p)
            b = bits[(li, p)]
            qd = quantize(m.weight, b)
            r = matrix_bytes(*m.weight.shape, b)
            if check_packing:
                act = packed_bytes_actual(qd)
                assert act["total"] == r["total"] and act["roundtrip_ok"], (li, p, act, r)
                r["actual_packed_total"] = act["total"]
            m.weight.copy_(qd["deq"].to(m.weight.dtype))
            r["bits"] = b
            rec[(li, p)] = r
    return rec


# ---------------- AWQ-style activation-aware scaling ----------------
def _norm_scales(x_mean: torch.Tensor, alpha: float) -> torch.Tensor:
    """llm-awq auto_scale: s = mean|x|^alpha (clamped >= 1e-4), normalised by sqrt(max * min)."""
    s = x_mean.float().pow(alpha).clamp(min=1e-4)
    return s / (s.max() * s.min()).sqrt()


def _tie_kv(x_mean: torch.Tensor, n_heads: int, n_kv: int, head_dim: int) -> torch.Tensor:
    """o_proj input channel (h, d) carries v-channel (kv(h), d); one scale per KV channel (mean over heads)."""
    rep = n_heads // n_kv
    return x_mean.reshape(n_kv, rep, head_dim).mean(1).reshape(-1)


@torch.no_grad()
def _search(linears, bits, x_mean, inspect, grid, expand=None):
    """Grid search over alpha: quantize W * s, divide by s, compare the inspected module's output to FP16.
    Returns (best scales at the fold level, best alpha, loss history). Ties -> smaller alpha (first)."""
    org = [m.weight.detach().clone() for m in linears]
    ref = inspect()
    hist = []
    best = (float("inf"), None, None)
    for a in grid:
        s_fold = _norm_scales(x_mean, a)
        s_in = expand(s_fold) if expand else s_fold
        for m, W, b in zip(linears, org, bits):
            m.weight.copy_((fake_quant(W.float() * s_in[None, :], b) / s_in[None, :]).to(W.dtype))
        out = inspect()
        loss = float(sum((o.float() - r.float()).pow(2).sum() for o, r in zip(out, ref))) / sum(r.numel() for r in ref)
        hist.append(loss)
        if loss < best[0]:
            best = (loss, a, s_fold)
    for m, W in zip(linears, org):
        m.weight.copy_(W)
    return best[2], best[1], hist


@torch.no_grad()
def awq_scale(model, blocks: Blocks, calib_ids: torch.Tensor, bits: dict, grid: list[float]) -> dict:
    """Search and fold AWQ scales block by block (no quantization yet). Calibration inputs follow the
    unquantized model (folding is function-preserving in exact arithmetic, as in llm-awq).

    Folding (all algebraically exact, no extra FP16 scale tensors):
      q/k/v   inputs x s  <- input_layernorm.weight / s
      o_proj  inputs x s  <- v_proj rows (+bias) / s_kv, one scale per KV channel (GQA-tied)
      gate/up inputs x s  <- post_attention_layernorm.weight / s
      down    inputs x s  <- up_proj rows / s
    Returns per-block alphas / loss curves, block-level FP check and per-matrix effective scales
    (W_eff = diag(s_out) Q(W') diag(1/s_in)) for the diagnostics.
    """
    cfg = model.config
    nh, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // nh
    x = blocks.embed(calib_ids)
    out = {"blocks": [], "eff": {}}

    def chunks(fn, X):
        return [fn(X[i:i + blocks.batch]) for i in range(0, len(X), blocks.batch)]

    for li, layer in enumerate(layers(model)):
        st = InputStats(layer, absmean=True, raw=True)
        y = blocks.run(layer, x)
        st.close()
        rec = {"layer": li}
        at, ml = layer.self_attn, layer.mlp
        B = lambda p: bits[(li, p)]
        # 1) q, k, v  (inspect: attention module output)
        s, a, h = _search([at.q_proj, at.k_proj, at.v_proj], [B("q_proj"), B("k_proj"), B("v_proj")],
                          st.absmean["attn_in"], lambda: [blocks.run_attn(layer, st.raw["attn_in"])], grid)
        layer.input_layernorm.weight.div_(s.to(layer.input_layernorm.weight.dtype))
        for m in (at.q_proj, at.k_proj, at.v_proj):
            m.weight.copy_((m.weight.float() * s[None, :]).to(m.weight.dtype))
        rec["qkv"] = {"alpha": a, "loss": h}
        s_qkv = s
        # 2) o_proj, tied per KV channel, folded into v_proj
        xo = _tie_kv(st.absmean["o_in"], nh, nkv, hd)
        expand = lambda sk: sk.reshape(nkv, 1, hd).expand(nkv, nh // nkv, hd).reshape(-1)
        s, a, h = _search([at.o_proj], [B("o_proj")], xo, lambda: chunks(at.o_proj, st.raw["o_in"]), grid, expand=expand)
        at.v_proj.weight.copy_((at.v_proj.weight.float() / s[:, None]).to(at.v_proj.weight.dtype))
        if at.v_proj.bias is not None:
            at.v_proj.bias.copy_((at.v_proj.bias.float() / s).to(at.v_proj.bias.dtype))
        at.o_proj.weight.copy_((at.o_proj.weight.float() * expand(s)[None, :]).to(at.o_proj.weight.dtype))
        rec["o"] = {"alpha": a, "loss": h}
        s_kv = s
        # 3) gate, up (inspect: MLP output)
        s, a, h = _search([ml.gate_proj, ml.up_proj], [B("gate_proj"), B("up_proj")], st.absmean["mlp_in"],
                          lambda: chunks(ml, st.raw["mlp_in"]), grid)
        layer.post_attention_layernorm.weight.div_(s.to(layer.post_attention_layernorm.weight.dtype))
        for m in (ml.gate_proj, ml.up_proj):
            m.weight.copy_((m.weight.float() * s[None, :]).to(m.weight.dtype))
        rec["gate_up"] = {"alpha": a, "loss": h}
        s_mlp = s
        # 4) down, folded into up_proj rows
        s, a, h = _search([ml.down_proj], [B("down_proj")], st.absmean["down_in"],
                          lambda: chunks(ml.down_proj, st.raw["down_in"]), grid)
        ml.up_proj.weight.copy_((ml.up_proj.weight.float() / s[:, None]).to(ml.up_proj.weight.dtype))
        ml.down_proj.weight.copy_((ml.down_proj.weight.float() * s[None, :]).to(ml.down_proj.weight.dtype))
        rec["down"] = {"alpha": a, "loss": h}
        s_d = s
        # full-precision check: the rescaled (unquantized) block must reproduce the original block output
        y2 = blocks.run(layer, x)
        rec["fp_rescale_block_rel_err"] = float((y2.float() - y.float()).pow(2).sum() / y.float().pow(2).sum())
        rec["fp_rescale_block_max_abs"] = float((y2.float() - y.float()).abs().max())
        e = out["eff"]
        for p in ("q_proj", "k_proj"):
            e[(li, p)] = (s_qkv.cpu(), None)
        e[(li, "v_proj")] = (s_qkv.cpu(), s_kv.cpu())
        e[(li, "o_proj")] = (expand(s_kv).cpu(), None)
        e[(li, "gate_proj")] = (s_mlp.cpu(), None)
        e[(li, "up_proj")] = (s_mlp.cpu(), s_d.cpu())
        e[(li, "down_proj")] = (s_d.cpu(), None)
        out["blocks"].append(rec)
        x = y  # unquantized-model activations for the next block
        del st
    return out


def effective_weight(W_stored: torch.Tensor, eff) -> torch.Tensor:
    """Map a stored (possibly AWQ-rescaled) weight back to the original coordinates: diag(s_out) W diag(1/s_in)."""
    Wf = W_stored.float()
    if eff is None:
        return Wf
    s_in, s_out = eff
    if s_in is not None:
        Wf = Wf / s_in.to(Wf.device)[None, :]
    if s_out is not None:
        Wf = Wf * s_out.to(Wf.device)[:, None]
    return Wf
