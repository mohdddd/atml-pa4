"""Unit tests for the tricky parts of Task 2 (CPU, a few seconds).  python -m pytest tests/test_task2_core.py -q"""
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pa4.task2 import attention as A
from pa4.task2 import mqar
from pa4.task2 import mqar_ops as ops

torch.manual_seed(0)


def rnd(*shape, dtype=torch.float64):
    return torch.randn(*shape, dtype=dtype)


# ----------------------------------------------------------------------------- Part A
def test_dense_matches_sdpa_and_naive():
    q, k, v = rnd(2, 3, 50, 8), rnd(2, 3, 50, 8), rnd(2, 3, 50, 8)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert (A.dense_attention(q, k, v) - ref).abs().max() < 1e-12
    # naive per-row formula of the manual
    i = 17
    s = (q[0, 0, i] @ k[0, 0, : i + 1].T) / math.sqrt(8)
    a = (torch.softmax(s, -1)[:, None] * v[0, 0, : i + 1]).sum(0)
    assert (A.dense_attention(q, k, v)[0, 0, i] - a).abs().max() < 1e-12


@pytest.mark.parametrize("bq,bk", [(16, 16), (7, 13), (64, 8), (100, 100)])
@pytest.mark.parametrize("backward", ["autograd", "recompute"])
def test_tiled_exact_outputs_and_grads(bq, bk, backward):
    q, k, v, do = [rnd(2, 2, 77, 8, dtype=torch.float32) for _ in range(4)]
    outs = []
    for fn in (lambda a, b, c: A.dense_attention(a, b, c), lambda a, b, c: A.tiled_attention(a, b, c, bq, bk, backward=backward)):
        qq, kk, vv = [t.clone().requires_grad_() for t in (q, k, v)]
        o = fn(qq, kk, vv)
        o.backward(do)
        outs.append((o.detach(), qq.grad, kk.grad, vv.grad))
    for x, y in zip(*outs):
        assert (x - y).abs().max() < 2e-5


def test_tiled_fp16_close_to_fp32_reference():
    q, k, v = [rnd(1, 2, 300, 64, dtype=torch.float32) for _ in range(3)]
    ref = A.dense_attention(q, k, v)
    o = A.tiled_attention(q.half(), k.half(), v.half(), 64, 64)
    assert (o.float() - ref).abs().max() < 1e-2


def test_all_masked_rows_zero_and_finite_grads():
    q, k, v, do = [rnd(1, 2, 40, 8, dtype=torch.float32) for _ in range(4)]
    kp = torch.ones(1, 40, dtype=torch.bool)
    kp[:, :5] = False
    for fn in (lambda a, b, c: A.dense_attention(a, b, c, key_padding=kp),
               lambda a, b, c: A.tiled_attention(a, b, c, 8, 8, key_padding=kp, backward="recompute"),
               lambda a, b, c: A.tiled_attention(a, b, c, 8, 8, key_padding=kp, backward="autograd")):
        qq, kk, vv = [t.clone().requires_grad_() for t in (q, k, v)]
        o = fn(qq, kk, vv)
        o.backward(do)
        assert o[:, :, :5].abs().max() == 0
        assert all(torch.isfinite(g).all() for g in (qq.grad, kk.grad, vv.grad))


def test_causality_future_perturbation():
    q, k, v = [rnd(1, 2, 64, 8, dtype=torch.float32) for _ in range(3)]
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 33:] += 100
    v2[:, :, 33:] -= 100
    for fn in (A.dense_attention, lambda a, b, c: A.tiled_attention(a, b, c, 16, 16), A.sdpa_attention):
        assert (fn(q, k, v)[:, :, :33] - fn(q, k2, v2)[:, :, :33]).abs().max() == 0


def test_extreme_scores_stable_fp32():
    q, k, v = [rnd(1, 1, 64, 8, dtype=torch.float32) for _ in range(3)]
    for fn in (A.dense_attention, lambda a, b, c: A.tiled_attention(a, b, c, 16, 16)):
        o = fn(q * 300, k * 300, v)
        assert torch.isfinite(o).all()


# ----------------------------------------------------------------------------- Part B masks / operators
def test_masks_match_manual_definitions():
    W = 64
    m = ops.window_mask(300, W)
    assert m[100, 37] and not m[100, 36] and m[100, 100] and not m[100, 101]  # j in [i-63, i]
    assert m.sum(1)[200] == 64
    off = ops.offsets_from({"start": 0, "stop": 252, "step": 4})
    assert len(off) == 64 and off[-1] == 252
    d = ops.dilated_mask(300, off)
    assert d[260, 8] and not d[260, 7] and d[260, 260] and not d[260, 259] and d[260, 256]
    assert d.sum(1)[299] == 64 and d.sum(1)[3] == 1 and d.sum(1)[4] == 2
    ld = ops.local_dilated_mask(300, W, off, 4)
    assert (ld[0] == m).all() and (ld[1] == m).all() and (ld[2] == d).all() and (ld[3] == d).all()


def test_structured_equals_dense_masks():
    q, k, v = rnd(2, 4, 300, 8), rnd(2, 4, 300, 8), rnd(2, 4, 300, 8)
    off = list(range(0, 253, 4))
    assert (ops.masked_sdpa(q, k, v, ops.window_mask(300, 64)) - ops.sliding_blocked(q, k, v, 64)).abs().max() < 1e-12
    assert (ops.masked_sdpa(q, k, v, ops.local_dilated_mask(300, 64, off, 4)) - ops.local_dilated_structured(q, k, v, 64, off)).abs().max() < 1e-12


def test_linear_forms_agree():
    q, k, v = rnd(2, 2, 130, 8), rnd(2, 2, 130, 8), rnd(2, 2, 130, 8)
    r = ops.linear_recurrent(q, k, v)
    assert (ops.linear_chunked(q, k, v, chunk=64) - r).abs().max() < 1e-12
    assert (ops.linear_chunked(q, k, v, chunk=7) - r).abs().max() < 1e-12
    assert (ops.linear_prefix(q, k, v) - r).abs().max() < 1e-12


def test_delta_parallel_equals_recurrence():
    q, k, v = rnd(2, 2, 90, 8), rnd(2, 2, 90, 8), rnd(2, 2, 90, 8)
    beta = torch.rand(2, 2, 90, dtype=torch.float64)
    assert (ops.delta_parallel(q, k, v, beta) - ops.delta_recurrent(q, k, v, beta)).abs().max() < 1e-10


def test_topk_full_equals_dense():
    q, k, v = rnd(1, 2, 40, 8), rnd(1, 2, 40, 8), rnd(1, 2, 40, 8)
    assert (ops.topk_attention(q, k, v, 40) - F.scaled_dot_product_attention(q, k, v, is_causal=True)).abs().max() < 1e-12


def test_state_bytes_matched_b3():
    lin = ops.state_elements_per_layer("linear", 256, 64, 252, 4, 32)["elements"]
    dl = ops.state_elements_per_layer("delta", 256, 64, 252, 4, 32)["elements"]
    assert lin == dl == 4224


# ----------------------------------------------------------------------------- Part B model / schedule
CFG_B = {"T": 256, "vocab": 256, "n_values": 64, "window": 64, "dilated_offsets": {"start": 0, "stop": 252, "step": 4},
         "linear_eps": 1e-6, "model": {"n_layers": 2, "d_model": 128, "n_heads": 4, "d_head": 32, "mlp_mult": 4, "bias": True}}


def test_lr_schedule():
    tc = {"lr": 8e-4, "warmup": 200, "updates": 4500, "final_lr_frac": 0.15}
    assert abs(mqar.lr_at(1, tc) - 8e-4 / 200) < 1e-12
    assert abs(mqar.lr_at(200, tc) - 8e-4) < 1e-12
    assert abs(mqar.lr_at(4500, tc) - 0.15 * 8e-4) < 1e-12
    assert mqar.lr_at(2350, tc) < 8e-4


@pytest.mark.parametrize("mech", ["dense", "sliding", "local_dilated", "linear", "delta"])
def test_model_causal_and_params(mech):
    torch.manual_seed(0)
    m = mqar.MQARModel(mech, CFG_B).double()
    tok = torch.randint(2, 256, (2, 256))
    qpos = torch.tensor([[40, 100], [50, 120]])
    out = m(tok, qpos)
    assert out.shape == (2, 2, 64)
    tok2 = tok.clone()
    tok2[:, 121:] = torch.randint(2, 256, (2, 135))
    out2 = m(tok2, qpos)
    assert (out - out2).abs().max() < 1e-10  # nothing after a query position influences its logits
    base = mqar.n_params(mqar.MQARModel("dense", CFG_B))
    assert abs(mqar.n_params(m) - base) / base < 0.05


def test_test_time_window_on_dense_equals_sliding_weights():
    torch.manual_seed(0)
    d = mqar.MQARModel("dense", CFG_B).double()
    s = mqar.MQARModel("sliding", CFG_B).double()
    s.load_state_dict(d.state_dict())
    tok = torch.randint(2, 256, (2, 256))
    q = torch.tensor([[100, 200], [150, 255]])
    d.set_test_mask(("window", 64))
    assert (d(tok, q) - s(tok, q)).abs().max() < 1e-10


DATA = Path(os.environ.get("PA4_DATA_REPO", "_input/atml-pa4-datasets"))


@pytest.mark.skipif(not (DATA / "data" / "mqar" / "mqar_test.jsonl.gz").exists(), reason="course data repo not present")
def test_frozen_mqar_invariants():
    for split, n in (("test", 1024), ("development", 256)):
        cells = mqar.frozen_cells(split)
        assert len(cells) == 9
        for (K, reg), a in cells.items():
            assert a["tokens"].shape == (n, 256)
            mqar.validate_arrays(a, reg)


# ----------------------------------------------------------------------------- Part C: packed KV cache
from pa4.task2 import kvcache as kc


@pytest.mark.parametrize("bits", [2, 4])
def test_quantizer_roundtrip_bound(bits):
    x = torch.randn(4, 3, 64).half()
    c, s, o = kc.quantize(x, bits)
    assert c.dtype == torch.uint8 and c.shape[-1] == 64 * bits // 8
    err = (kc.dequantize(c, s, o, bits).float() - x.float()).abs()
    assert (err <= s.float()[..., None] * 0.5 + 1e-3).all()  # half a step (+ FP16 output rounding)
    const = torch.full((1, 64), 0.3).half()
    c, s, o = kc.quantize(const, bits)
    assert (kc.dequantize(c, s, o, bits) == const).all()  # zero range: exact


@pytest.mark.parametrize("L", [64, 200, 1000, 4096])
def test_int4_bytes_equal_manual_formula(L):
    nl, H, d = 2, 2, 128
    kv = [(torch.randn(1, H, L, d).half(), torch.randn(1, H, L, d).half()) for _ in range(nl)]
    for kl in ("channel", "token"):
        pc = kc.build_quant(kv, kl, "token", 4)
        assert pc.nbytes()["total"] == kc.int_bytes(L, nl, H, d, 4)
        assert pc.get_seq_length() == L
    assert kc.fp16_bytes(L, nl, H, d) == sum(k.numel() * 2 + v.numel() * 2 for k, v in kv)


def test_channel_vs_token_grouping_axes():
    x = torch.zeros(1, 1, 64, 128).half()
    x[0, 0, :, 5] = torch.linspace(-1, 1, 64).half()  # varies along tokens in one channel
    p = kc.pack_tokens(x, "channel", 4)
    assert p["scale"].shape == (1, 1, 1, 128) and p["scale"][0, 0, 0, 5] > 0 and p["scale"][0, 0, 0, 4] == 1  # per channel
    p = kc.pack_tokens(x, "token", 4)
    assert p["scale"].shape == (1, 1, 64, 2)  # per token, 2 groups of 64 channels
    assert (kc.unpack_tokens(kc.pack_tokens(x, "token", 4)).shape == x.shape)


def test_streaming_quantizes_complete_blocks_only():
    kv = [(torch.randn(1, 2, 100, 128).half(), torch.randn(1, 2, 100, 128).half())]
    layer = kc.build_quant(kv, "channel", "token", 4).layers[0]
    assert layer.packed_tokens() == 64 and layer.keys.shape[-2] == 36
    k, _ = layer.update(torch.randn(1, 2, 30, 128).half(), torch.randn(1, 2, 30, 128).half())
    assert k.shape[-2] == 130 and layer.packed_tokens() == 64  # new tokens stay FP16 this step
    k, _ = layer.update(torch.randn(1, 2, 1, 128).half(), torch.randn(1, 2, 1, 128).half())
    assert layer.packed_tokens() == 128 and layer.keys.shape[-2] == 3 and k.shape[-2] == 131


def test_qa_indices_safeguards_and_ties():
    imp = torch.zeros(1, 2, 200)
    imp[0, 0, 100] = 5.0
    idx = kc.qa_indices(imp, 8 + 64 + 3, 8, 64)
    assert idx.shape == (1, 2, 75)
    s0 = set(idx[0, 0].tolist())
    assert set(range(8)) <= s0 and set(range(136, 200)) <= s0 and 100 in s0
    assert {8, 9} <= s0  # ties at 0 importance: lower positions first
    assert (idx[0, 0].diff() > 0).all()


def test_eviction_and_hybrid_within_budget():
    nl, H, d = 28, 2, 128
    for L in (2041, 2100, 4096, 4200):
        B = kc.int_bytes(L, nl, H, d, 4)
        n = kc.eviction_positions(B, nl, H, d, 0)
        assert n * 4 * nl * H * d <= B < (n + 1) * 4 * nl * H * d
        n2 = kc.hybrid_choose(B, L, nl, H, d, 2, 2, 72)
        assert kc.hybrid_bytes(n2, L, nl, H, d, 2, 2) <= B
        assert all(kc.hybrid_bytes(m, L, nl, H, d, 2, 2) > B for m in range(n2 + 1, L + 1))
    L, nl = 700, 2
    kv = [(torch.randn(1, H, L, d).half(), torch.randn(1, H, L, d).half()) for _ in range(nl)]
    B = kc.int_bytes(L, nl, H, d, 4)
    n = kc.hybrid_choose(B, L, nl, H, d, 2, 2, 72)
    sel = kc.qa_indices(torch.rand(nl, H, L), n, 8, 64)
    hy = kc.build_hybrid(kv, list(sel), 2)
    assert hy.nbytes()["total"] == kc.hybrid_bytes(n, L, nl, H, d, 2, 2) <= B
    assert hy.get_seq_length() == L


def _tiny_qwen():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(vocab_size=97, hidden_size=256, intermediate_size=256, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=1, max_position_embeddings=4096, attn_implementation="sdpa")
    torch.manual_seed(0)
    return Qwen2ForCausalLM(cfg).float().eval()


def test_cache_editing_preserves_positions():
    from transformers.cache_utils import DynamicCache

    from pa4.task2.part_c import fwd

    m = _tiny_qwen()
    ids = torch.randint(0, 97, (300,)).tolist()
    L, s = 260, 40
    with torch.no_grad():
        cache = DynamicCache()
        fwd(m, ids[:L], cache, 0, 0)
        kv = [(l.keys.clone(), l.values.clone()) for l in cache.layers]
        ref = fwd(m, ids[L:], cache, L, L, keep=s)
        full = m(input_ids=torch.tensor([ids]), logits_to_keep=s).logits[0]
        assert (ref - full).abs().max() < 1e-4  # split prefill == full forward
        pc = kc.build_keepall(kv)
        assert (fwd(m, ids[L:], pc, L, pc.get_seq_length(), keep=s) - ref).abs().max() < 1e-5
        keep = torch.zeros(L, dtype=torch.bool)
        keep[:8] = True
        keep[-64:] = True
        keep[::5] = True
        idx = torch.nonzero(keep)[:, 0]
        pe = kc.build_eviction(kv, [idx] * 2, store_index=False)
        ev = fwd(m, ids[L:], pe, L, pe.get_seq_length(), keep=s)
        n = len(ids)
        mask = torch.tril(torch.ones(n, n, dtype=torch.bool))
        mask[L:, :L] &= keep[None]
        masked = m(input_ids=torch.tensor([ids]), attention_mask=mask[None, None], logits_to_keep=s).logits[0]
        assert (ev - masked).abs().max() < 1e-4  # evicted cache == masking the same keys, original positions
        pe2 = kc.build_eviction(kv, [idx] * 2, store_index=False)
        bad = fwd(m, ids[L:], pe2, pe2.get_seq_length(), pe2.get_seq_length(), keep=s)
        assert (bad - masked).abs().max() > 1e-3  # physical positions as rotary positions would be wrong
