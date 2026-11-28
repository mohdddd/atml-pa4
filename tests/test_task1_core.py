"""Unit tests for the tricky parts of Task 1 (run: python -m pytest tests/test_task1_core.py -q)."""
import math

import numpy as np
import pytest
import torch

from pa4.task1 import alloc, data, prune, quant


def test_quantizer_formula_and_range():
    torch.manual_seed(0)
    W = torch.randn(5, 300)  # 300 = 2 full groups + one short group of 44
    for b in (2, 3, 4, 8):
        qd = quant.quantize(W, b, 128)
        assert qd["q"].max() <= 2**b - 1 and qd["scale"].shape == (5, 3)
        g = W[:, 256:].reshape(5, -1)  # short last group uses only real columns
        s = ((g.amax(1) - g.amin(1)) / (2**b - 1)).clamp(min=1e-5).half().float()
        assert torch.allclose(qd["scale"][:, 2].float(), s)
        z = torch.round(-g.amin(1) / s).clamp(0, 2**b - 1)
        q = torch.clamp(torch.round(g / s[:, None]) + z[:, None], 0, 2**b - 1)
        assert torch.allclose(qd["deq"][:, 256:], (q - z[:, None]) * s[:, None])
        assert (qd["deq"] - W).abs().max() <= qd["scale"].float().max() * 0.5 + 1e-6


def test_packing_roundtrip_and_bytes():
    torch.manual_seed(1)
    for b in (2, 3, 4, 8):
        W = torch.randn(7, 256)
        qd = quant.quantize(W, b)
        act = quant.packed_bytes_actual(qd)
        assert act["roundtrip_ok"]
        assert act["total"] == quant.matrix_bytes(7, 256, b)["total"]
        assert act["payload"] == math.ceil(7 * 256 * b / 8)


def test_keep_mask_counts_and_ties():
    S = torch.tensor([[1.0, 1.0, 1.0, 1.0], [4.0, 3.0, 2.0, 1.0]])
    keep = prune.keep_mask(S, torch.tensor([2, 1]))
    assert keep.tolist() == [[False, False, True, True], [True, True, True, False]]  # ties: lower index pruned
    S = torch.rand(64, 256)
    k = torch.randint(0, 256, (64,))
    assert ((~prune.keep_mask(S, k)).sum(1) == k).all()


def test_24_mask():
    S = torch.tensor([[1.0, 5.0, 3.0, 2.0, 0.0, 0.0, 9.0, 1.0]])
    assert prune.keep_mask_nm(S, 2, 4).tolist() == [[False, True, True, False, False, False, True, True]]
    m = prune.keep_mask_nm(torch.rand(32, 128), 2, 4)
    assert (m.reshape(32, 32, 4).sum(-1) == 2).all()


def test_wanda_score():
    W = torch.tensor([[1.0, -2.0], [3.0, 0.5]])
    assert torch.allclose(prune.wanda_scores(W, torch.tensor([4.0, 1.0])), torch.tensor([[2.0, 2.0], [6.0, 0.5]]))


def test_p3_allocation_exact_and_bounded():
    rng = np.random.default_rng(0)
    score = rng.random(28)
    for S, lam in [(0.5, 0.08), (0.75, 0.12), (0.75, 0.3)]:
        s = alloc.project_sparsities(alloc.owl_sparsities(score, S, lam), np.ones(28), S, 0.10, 0.85)
        assert s.min() >= 0.10 - 1e-9 and s.max() <= 0.85 + 1e-9 and abs(s.mean() - S) < 1e-9
        shapes = [(l, p, do, di) for l in range(28) for p, do, di in
                  [("q", 1536, 1536), ("k", 256, 1536), ("down", 1536, 8960)]]
        total = sum(int(round(S * di)) * do for _, _, do, di in shapes)
        k = alloc.integer_zero_counts(s, shapes, total)
        assert sum(int(v.sum()) for v in k.values()) == total
        for l in range(28):
            n = sum(do * di for ll, _, do, di in shapes if ll == l)
            z = sum(int(k[(ll, p)].sum()) for ll, p, _, _ in shapes if ll == l)
            assert abs(z / n - s[l]) < 1e-4
    # higher score -> denser (lower sparsity)
    s = alloc.owl_sparsities(np.array([0.0, 1.0, 2.0]), 0.5, 0.1)
    assert s[0] > s[1] > s[2] and abs(s.mean() - 0.5) < 1e-12


def test_greedy_bits_budget():
    rng = np.random.default_rng(0)
    units = list(range(20))
    nbytes = {u: {b: 100 * b + 10 for b in (2, 3, 4, 8)} for u in units}
    sens = {u: {b: rng.random() * 2.0 ** (-b) for b in (2, 3, 4, 8)} for u in units}
    budget = sum(nbytes[u][4] for u in units)
    bits, used = alloc.greedy_bits(sens, nbytes, budget)
    assert used <= budget and used == sum(nbytes[u][bits[u]] for u in units)
    assert set(bits.values()) <= {2, 3, 4, 8}


def test_hellaswag_preprocess():
    doc = {"activity_label": "Roof shingle removal", "ctx_a": "A man is sitting on a roof.", "ctx_b": "he",
           "endings": ["is using wrap to wrap a pair of skis.", "starts pulling up roofing [title] on a roof."], "label": "1"}
    d = data.hs_doc(doc)
    assert d["query"] == "Roof shingle removal: A man is sitting on a roof. He"
    assert d["choices"][1] == "starts pulling up roofing. on a roof."
    assert data.hs_preprocess("a [header] b  c") == "a b c"


def test_effective_weight_undoes_awq_fold():
    torch.manual_seed(0)
    W = torch.randn(6, 8)
    s_in, s_out = torch.rand(8) + 0.5, torch.rand(6) + 0.5
    stored = W * s_in[None, :] / s_out[:, None]
    assert torch.allclose(quant.effective_weight(stored, (s_in, s_out)), W, atol=1e-6)
