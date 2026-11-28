"""Unstructured per-output-row pruning (magnitude P1, Wanda P2/P3) and the 2:4 Wanda diagnostic.

Masking convention (identical for every pruning method): in each output row r of an eligible matrix,
the k_r weights with the smallest scores are set to zero. Ties are broken by column index (stable sort:
the lower input index is pruned first). For uniform sparsity s every row uses k_r = round(s * d_in)
(exact for the Qwen2.5-1.5B shapes at s = 0.25/0.5/0.75). Only eligible projection weights are ever
pruned (embeddings, norms, biases, lm_head untouched).

Wanda statistics are collected sequentially (as in the Wanda reference implementation): block l is
scored with ||X_j||_2 of the calibration inputs that reach it through the already-pruned blocks < l.
"""
from __future__ import annotations

import torch

from pa4.task1.modeling import INPUT_KEY, PROJS, Blocks, InputStats, layers, proj

QUANTILES = [0.0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999, 1.0]


def uniform_row_counts(dout: int, din: int, s: float) -> torch.Tensor:
    return torch.full((dout,), int(round(s * din)), dtype=torch.long)


def keep_mask(scores: torch.Tensor, k_rows: torch.Tensor) -> torch.Tensor:
    """True = keep. Prunes the k_rows[r] smallest scores of row r (stable: lower column first on ties)."""
    order = torch.sort(scores.float(), dim=1, stable=True).indices
    rank = torch.empty_like(order)
    ar = torch.arange(scores.shape[1], device=scores.device).expand_as(order)
    rank.scatter_(1, order, ar)
    return rank >= k_rows.to(scores.device)[:, None]


def keep_mask_nm(scores: torch.Tensor, n: int = 2, m: int = 4) -> torch.Tensor:
    """N:M structured mask: in each group of m contiguous input columns keep the n highest scores
    (stable: on ties the lower column is kept)."""
    dout, din = scores.shape
    assert din % m == 0
    g = scores.float().reshape(dout, din // m, m)
    order = torch.sort(-g, dim=2, stable=True).indices  # descending, stable
    keep = torch.zeros_like(g, dtype=torch.bool)
    keep.scatter_(2, order[..., :n], True)
    return keep.reshape(dout, din)


def wanda_scores(W: torch.Tensor, sqnorm: torch.Tensor) -> torch.Tensor:
    return W.float().abs() * sqnorm.float().sqrt()[None, :]


@torch.no_grad()
def magnitude_prune(model, sparsity: float) -> dict:
    info = {}
    for li, layer in enumerate(layers(model)):
        for p in PROJS:
            W = proj(layer, p).weight
            k = uniform_row_counts(*W.shape, sparsity)
            W.mul_(keep_mask(W.abs(), k).to(W.dtype))
            info[(li, p)] = int(k.sum())
    return info


@torch.no_grad()
def wanda_prune(model, blocks: Blocks, calib_ids: torch.Tensor, k_rows_fn, structured=None, extras=None) -> dict:
    """Sequential Wanda pruning.

    k_rows_fn(layer_idx, proj_name, dout, din) -> LongTensor[dout]   (ignored if structured=(n, m))
    extras: dict(owl_M=[...], isolated_targets=[...], overlap_sparsity=s) -> also returns the dense-path
            diagnostics used by P3: OWL outlier ratios, per-projection Wanda score quantiles, isolated
            block-output error when only one block is Wanda-pruned, and magnitude/Wanda mask overlap.
    """
    out = {"pruned": {}, "extras": [] if extras else None}
    x_c = blocks.embed(calib_ids)
    x_o = x_c.clone() if extras else None
    for li, layer in enumerate(layers(model)):
        if extras:
            st_o = InputStats(layer, sqnorm=True)
            y_o = blocks.run(layer, x_o)
            st_o.close()
            out["extras"].append(_dense_extras(blocks, layer, li, x_o, y_o, st_o.sqnorm, extras))
        st = InputStats(layer, sqnorm=True)
        blocks.run(layer, x_c)
        st.close()
        for p in PROJS:
            W = proj(layer, p).weight
            S = wanda_scores(W, st.sqnorm[INPUT_KEY[p]])
            if structured:
                keep = keep_mask_nm(S, *structured)
            else:
                k = k_rows_fn(li, p, *W.shape)
                keep = keep_mask(S, k)
                if extras and extras.get("overlap_sparsity") is not None:
                    km = keep_mask(W.abs(), uniform_row_counts(*W.shape, extras["overlap_sparsity"]))
                    pruned_w, pruned_m = ~keep, ~km
                    out["extras"][-1]["overlap"][p] = {
                        "pruned_both": int((pruned_w & pruned_m).sum()), "pruned_wanda": int(pruned_w.sum()),
                        "pruned_magnitude": int(pruned_m.sum())}
            W.mul_(keep.to(W.dtype))
            out["pruned"][(li, p)] = int((~keep).sum())
        x_c = blocks.run(layer, x_c)
        if extras:
            x_o = y_o
    return out


@torch.no_grad()
def _dense_extras(blocks, layer, li, x_o, y_o, sqnorm, extras) -> dict:
    """Diagnostics from the unchanged block on unchanged-model calibration inputs."""
    rec = {"layer": li, "overlap": {}, "proj": {}}
    scores = {p: wanda_scores(proj(layer, p).weight, sqnorm[INPUT_KEY[p]]) for p in PROJS}
    tot = sum(float(S.sum()) for S in scores.values())
    n = sum(S.numel() for S in scores.values())
    mean = tot / n
    rec["block_mean_score"] = mean
    rec["owl_ratio"] = {str(M): sum(int((S > M * mean).sum()) for S in scores.values()) / n for M in extras["owl_M"]}
    for p, S in scores.items():
        W = proj(layer, p).weight.float().abs()
        flat = S.flatten()
        sub = flat if flat.numel() <= 16_000_000 else flat[:: (flat.numel() // 16_000_000 + 1)]
        q = torch.quantile(sub, torch.tensor(QUANTILES, device=S.device)).tolist()
        wsub = W.flatten()[:: max(1, W.numel() // 16_000_000 + 1)] if W.numel() > 16_000_000 else W.flatten()
        qw = torch.quantile(wsub, torch.tensor(QUANTILES, device=S.device)).tolist()
        an = sqnorm[INPUT_KEY[p]].float().sqrt()
        rec["proj"][p] = {
            "numel": S.numel(), "score_mean": float(S.mean()), "score_quantiles": q, "absw_quantiles": qw,
            "act_norm_quantiles": torch.quantile(an, torch.tensor(QUANTILES, device=S.device)).tolist(),
            "owl_ratio_proj_vs_block_mean": {str(M): float((S > M * mean).float().mean()) for M in extras["owl_M"]},
        }
    rec["isolated_block_rel_err"] = {}
    denom = float(y_o.float().pow(2).sum())
    for t in extras["isolated_targets"]:
        backup = {p: proj(layer, p).weight.detach().clone() for p in PROJS}
        for p in PROJS:
            W = proj(layer, p).weight
            W.mul_(keep_mask(scores[p], uniform_row_counts(*W.shape, t)).to(W.dtype))
        y = blocks.run(layer, x_o)
        rec["isolated_block_rel_err"][str(t)] = float((y.float() - y_o.float()).pow(2).sum()) / denom
        for p in PROJS:
            proj(layer, p).weight.copy_(backup[p])
    return rec
