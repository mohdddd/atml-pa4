"""Quality evaluation shared by every condition (written once, used for the baseline and all compressed models).

* Perplexity: each supplied window is an independent sequence (no state across windows/documents); the
  first token of a window is never scored; every target token is scored once. Per-window NLL sums are kept
  so that bootstrap intervals can resample whole windows and recompute the pooled token NLL.
* HellaSwag: zero-shot, conditional log-likelihood of each of the 4 endings given the same context
  (lm-evaluation-harness hellaswag formatting); acc = argmax loglik, acc_norm = argmax loglik / len(ending
  characters) (lm-eval's character-length convention; not token count).
* Sequence NLL on calibration / development sequences (all 511 targets after the first token).

Right padding needs no attention mask: with causal attention a real token never sees later padding.
Log-probabilities are computed in FP32 from the FP16 hidden states, only at scored positions.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def _dev(model):
    return next(model.parameters()).device


@torch.no_grad()
def _target_logprobs(model, batch_ids: list[list[int]], spans: list[tuple[int, int]], chunk: int = 1024):
    """For sequence i, log p(x_t | x_<t) for t in [a_i, b_i). Returns a list of FP32 tensors."""
    dev = _dev(model)
    L = max(len(s) for s in batch_ids)
    x = torch.zeros(len(batch_ids), L, dtype=torch.long)
    for i, s in enumerate(batch_ids):
        x[i, :len(s)] = torch.tensor(s)
    x = x.to(dev)
    h = model.model(input_ids=x).last_hidden_state  # [B, L, H]
    rows, cols, tgts, owner = [], [], [], []
    for i, (a, b) in enumerate(spans):
        t = torch.arange(a, b)
        rows.append(torch.full_like(t, i)); cols.append(t - 1); tgts.append(x[i, a:b].cpu()); owner += [i] * (b - a)
    rows, cols, tgts = torch.cat(rows).to(dev), torch.cat(cols).to(dev), torch.cat(tgts).to(dev)
    hs = h[rows, cols]
    lp = torch.empty(len(rows), dtype=torch.float32, device=dev)
    for s in range(0, len(rows), chunk):
        logits = model.lm_head(hs[s:s + chunk]).float()
        lp[s:s + chunk] = torch.log_softmax(logits, -1).gather(1, tgts[s:s + chunk, None])[:, 0]
    lp = lp.cpu()
    out, k = [], 0
    for a, b in spans:
        out.append(lp[k:k + b - a]); k += b - a
    return out


@torch.no_grad()
def perplexity(model, windows: list[dict], batch: int = 8) -> tuple[dict, list[dict]]:
    per = []
    for i in range(0, len(windows), batch):
        wb = windows[i:i + batch]
        lps = _target_logprobs(model, [w["token_ids"] for w in wb], [(w["start"], w["end"]) for w in wb])
        for w, lp in zip(wb, lps):
            assert len(lp) == w["n"]
            per.append(dict(window_id=w["window_id"], n=int(w["n"]), nll_sum=float(-lp.double().sum()),
                            finite=bool(torch.isfinite(lp).all())))
    return summarize_ppl(per), per


def summarize_ppl(per: list[dict]) -> dict:
    n = sum(r["n"] for r in per)
    nll = sum(r["nll_sum"] for r in per) / n
    return {"N": n, "windows": len(per), "mean_nll": nll, "ppl": math.exp(nll),
            "all_finite": all(r["finite"] for r in per)}


@torch.no_grad()
def sequence_nll(model, ids: torch.Tensor, batch: int = 8) -> dict:
    """Pooled NLL over every target after the first token of each [n, L] sequence."""
    tot, n = 0.0, 0
    per = []
    for i in range(0, len(ids), batch):
        b = ids[i:i + batch].tolist()
        lps = _target_logprobs(model, b, [(1, len(s)) for s in b])
        for lp in lps:
            per.append(float(-lp.double().sum()))
            tot += per[-1]; n += len(lp)
    return {"N": n, "sequences": len(ids), "mean_nll": tot / n, "ppl": math.exp(tot / n), "per_seq_nll_sum": per}


@torch.no_grad()
def hellaswag(model, reqs: list[dict], batch: int = 32) -> list[dict]:
    """reqs from data.hellaswag_requests (4 per example, same context). Returns per-example rows."""
    ll = {}
    order = sorted(range(len(reqs)), key=lambda i: -(len(reqs[i]["ctx"]) + len(reqs[i]["cont"])))  # pad less
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        seqs = [reqs[i]["ctx"] + reqs[i]["cont"] for i in idx]
        spans = [(len(reqs[i]["ctx"]), len(reqs[i]["ctx"]) + len(reqs[i]["cont"])) for i in idx]
        for i, lp in zip(idx, _target_logprobs(model, seqs, spans)):
            ll[i] = (float(lp.double().sum()), int(len(lp)))
    by_ex = {}
    for i, r in enumerate(reqs):
        by_ex.setdefault(r["order"], {})[r["choice"]] = (ll[i][0], r["char_len"], ll[i][1])
    return score_hellaswag(by_ex)


def score_hellaswag(by_ex: dict) -> list[dict]:
    rows = []
    for order in sorted(by_ex):
        c = by_ex[order]
        lls = np.array([c[j][0] for j in range(4)])
        clen = np.array([float(c[j][1]) for j in range(4)])
        rows.append(dict(order=order, loglik=lls.tolist(), char_len=clen.astype(int).tolist(),
                         cont_tokens=[c[j][2] for j in range(4)],
                         pred=int(np.argmax(lls)), pred_norm=int(np.argmax(lls / clen))))
    return rows


def hellaswag_summary(rows: list[dict], golds: dict, n: int | None = None) -> dict:
    rows = [r for r in rows if n is None or r["order"] < n]
    acc = np.mean([r["pred"] == golds[r["order"]] for r in rows])
    accn = np.mean([r["pred_norm"] == golds[r["order"]] for r in rows])
    return {"n": len(rows), "acc": float(acc), "acc_norm": float(accn)}
