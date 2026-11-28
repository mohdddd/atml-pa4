"""Step 5: distribution comparison on common prefixes.

For every bank record (one sampled response per prompt), one forward of the teacher and of every draft over
prompt + response[:-1] gives the next-token distributions at every response position t = 1..L (causal: identical to a
separate forward on each prefix up to FP16 noise). At the bank's saved positions we record, for each draft q against
the teacher p (full vocabulary, T = 1):
  forward KL(p||q), reverse KL(q||p), TV = 0.5 sum|p - q|, expected one-token acceptance 1 - TV, greedy agreement
  argmax p == argmax q, and the top tokens. Every draft is evaluated on the same saved prefixes of every bank
  (including the other students' own-rollout banks); metrics are averaged per prefix (token-weighted).
Consistency check (target vs speculative bank): at every response position the randomised PIT
  u = F_p(x - 1) + V * p(x),  V ~ U(0, 1) (fixed seed),  F_p = CDF in token-ID order
of the sampled token x under the teacher; under the teacher's law the u's of a trajectory are i.i.d. U(0, 1)
(Rosenblatt), for bank (i) and (iii) alike. The same PIT under the original draft is a control (uniform on bank (ii)).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from pa4.task3 import data as D


def log(*a):
    print(time.strftime("%H:%M:%S"), "[dist]", *a, flush=True)


def pos_bin(p: int) -> str:
    return "1-16" if p <= 16 else "17-32" if p <= 32 else "33-64" if p <= 64 else "65-192"


@torch.inference_mode()
def _logp(model, ids: list[int], L: int, dev) -> torch.Tensor:
    x = torch.tensor([ids], device=dev)
    return torch.log_softmax(model(input_ids=x, logits_to_keep=L).logits[0].float(), -1)


def _pit(lp: torch.Tensor, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    p = lp.exp().double()
    ar = torch.arange(p.shape[1], device=p.device)
    below = (p * (ar[None, :] < x[:, None])).sum(1)
    px = p.gather(1, x[:, None])[:, 0]
    return below + v * px


@torch.inference_mode()
def evaluate_banks(cfg, banks: dict, teacher, drafts: dict, tok, prompts: list, dev) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """banks: name -> list of records; drafts: name -> model. Returns (per_prefix_draft, per_prefix_teacher, pit)."""
    by_id = {p["id"]: p for p in prompts}
    rng = np.random.Generator(np.random.PCG64(cfg["dist_eval"]["pit_seed"]))
    rows, trows, pits = [], [], []
    t0 = time.time()
    for bname, recs in banks.items():
        for r in recs:
            seq = r["response_ids"]
            L = len(seq)
            if L == 0:
                continue
            pr = by_id[r["prompt_id"]]
            ids = D.chat_ids(tok, pr["text"]) + seq[:L - 1]
            lpT = _logp(teacher, ids, L, dev)
            x = torch.tensor(seq, device=dev)
            v = torch.as_tensor(rng.random(L), dtype=torch.float64, device=dev)
            pitT = _pit(lpT, x, v)
            lpx = lpT.gather(1, x[:, None])[:, 0]
            pos = [p for p in r["positions"] if 1 <= p <= L]
            idx = torch.tensor([p - 1 for p in pos], device=dev, dtype=torch.long)
            lpP = lpT[idx]
            pP = lpP.exp()
            tt = pP.topk(3, -1)
            for k, p in enumerate(pos):
                trows.append({"bank": bname, "prompt_id": r["prompt_id"], "j": r["j"], "domain": r["domain"], "position": p,
                              "bin": pos_bin(p), "next_token": seq[p - 1], "teacher_top3": tt.indices[k].tolist(),
                              "teacher_top3_p": [round(float(z), 5) for z in tt.values[k]],
                              "teacher_logp_next": float(lpx[p - 1]),
                              "prefix_tail_text": tok.decode(seq[max(0, p - 13):p - 1]),
                              "next_token_text": tok.decode([seq[p - 1]]),
                              "teacher_top3_text": [tok.decode([z]) for z in tt.indices[k].tolist()]})
            pit_o = None
            for dname, dm in drafts.items():
                lq = _logp(dm, ids, L, dev)
                if dname == "original":
                    pit_o = _pit(lq, x, v)
                lqP = lq[idx]
                qP = lqP.exp()
                fkl = (pP * (lpP - lqP)).sum(-1)
                rkl = (qP * (lqP - lpP)).sum(-1)
                tv = 0.5 * (pP - qP).abs().sum(-1)
                pa, qa = pP.argmax(-1), qP.argmax(-1)
                qt = qP.topk(3, -1)
                vals = torch.stack([fkl, rkl, tv, pa.float(), qa.float(), pP.gather(1, qa[:, None])[:, 0],
                                    qP.gather(1, pa[:, None])[:, 0], qP.gather(1, x[idx][:, None])[:, 0]], 1).double().cpu().numpy()
                q3 = qt.indices.tolist()
                for k, p in enumerate(pos):
                    rows.append({"bank": bname, "prompt_id": r["prompt_id"], "j": r["j"], "domain": r["domain"], "position": p,
                                 "bin": pos_bin(p), "draft": dname, "fkl": vals[k, 0], "rkl": vals[k, 1], "tv": vals[k, 2],
                                 "exp_acc": 1 - vals[k, 2], "greedy_agree": int(vals[k, 3] == vals[k, 4]),
                                 "p_argmax": int(vals[k, 3]), "q_argmax": int(vals[k, 4]), "p_of_q_argmax": vals[k, 5],
                                 "q_of_p_argmax": vals[k, 6], "q_of_next": vals[k, 7], "draft_top3": q3[k],
                                 "draft_top3_p": [round(float(z), 5) for z in qt.values[k]],
                                 "draft_top3_text": [tok.decode([z]) for z in q3[k]]})
            for t in range(L):
                pits.append({"bank": bname, "prompt_id": r["prompt_id"], "domain": r["domain"], "t": t + 1, "token": seq[t],
                             "pit_teacher": float(pitT[t]), "pit_original": float(pit_o[t]) if pit_o is not None else None,
                             "teacher_logp_token": float(lpx[t]), "finish": r["finish"], "len": L})
        log(f"{bname}: {len(recs)} records ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows), pd.DataFrame(trows), pd.DataFrame(pits)
