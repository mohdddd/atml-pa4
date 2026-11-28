"""Calibration-error diagnostics, identical for every condition.

One sequential pass over the 128 calibration sequences, block by block, with two activation paths:
  original path:   unchanged FP16 block (re-built from the saved FP16 weights) on unchanged-model inputs
  compressed path: the compressed block on the inputs produced by the compressed earlier blocks
Per eligible projection (isolated, original-path inputs X, Gram G = X X^T):
  rel_out_err = ||(W_eff - W) X||_F^2 / ||W X||_F^2 = tr(dW G dW^T) / tr(W G W^T)
  w_sq_err    = ||W_eff - W||_F^2   (W_eff in original coordinates: AWQ scales undone)
  zeros       = number of exactly-zero stored weights
Per block (cumulative, interactions included):
  block_rel_err = ||Y_compressed_path - Y_original_path||^2 / ||Y_original_path||^2
"""
from __future__ import annotations

import copy

import torch

from pa4.task1.modeling import INPUT_KEY, PROJS, Blocks, InputStats, layers, proj
from pa4.task1.quant import effective_weight


@torch.no_grad()
def diag_pass(model, snap: dict, blocks: Blocks, calib_ids: torch.Tensor, eff: dict | None = None) -> dict:
    eff = eff or {}
    x_o = blocks.embed(calib_ids)  # embeddings are never compressed
    x_c = x_o.clone()
    proj_rows, block_rows = [], []
    for li, layer in enumerate(layers(model)):
        orig = copy.deepcopy(layer)
        prefix = f"model.layers.{li}."
        orig.load_state_dict({k[len(prefix):]: v for k, v in snap.items() if k.startswith(prefix)})
        st = InputStats(orig, gram=True)
        y_o = blocks.run(orig, x_o)
        st.close()
        for p in PROJS:
            W0 = proj(orig, p).weight.float()
            Ws = proj(layer, p).weight
            dW = effective_weight(Ws, eff.get((li, p))) - W0
            G = st.gram[INPUT_KEY[p]]
            num = float(((dW @ G) * dW).sum())
            den = float(((W0 @ G) * W0).sum())
            proj_rows.append(dict(layer=li, proj=p, rel_out_err=num / den, w_sq_err=float(dW.pow(2).sum()),
                                  w_sq_norm=float(W0.pow(2).sum()), zeros=int((Ws == 0).sum()), numel=Ws.numel()))
        del st
        y_c = blocks.run(layer, x_c)
        block_rows.append(dict(layer=li, block_rel_err=float((y_c.float() - y_o.float()).pow(2).sum()
                                                             / y_o.float().pow(2).sum())))
        x_o, x_c = y_o, y_c
        del orig
    return {"proj": proj_rows, "block": block_rows}
