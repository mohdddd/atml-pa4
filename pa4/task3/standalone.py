"""Step 7: standalone accuracy of every draft (and the target as a reference) as a model on its own.

T = 1, top-p = 1 sampling (the evaluation setting), answer caps 512 (math) / 32 (short form), 2 seeded repetitions,
batched ancestral sampling (data.extract_math / data.score_short, scorer version data.SCORER_VERSION).
Never computed from speculative outputs (those follow the target distribution) or from the 64-token speed runs.
"""
from __future__ import annotations

import time

import torch

from pa4.task3 import data as D
from pa4.task3 import models as M
from pa4.task3 import specdec as sd


def evaluate(cfg, name: str, model, tok, prompts: list, dev, rep: int) -> list[dict]:
    eos = M.eos_ids(tok, cfg)
    caps = cfg["standalone"]["caps"]
    out = []
    bs = cfg["standalone"]["batch_size"]
    for cat in ("math", "short"):
        items = [p for p in prompts if p["cat"] == cat]
        for b in range(0, len(items), bs):
            chunk = items[b:b + bs]
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.time()
            res = sd.batch_sample(model, [D.chat_ids(tok, p["text"]) for p in chunk], [7304 + 1000 * rep + p["j"] for p in chunk],
                                  caps[cat], eos, tok.pad_token_id or tok.eos_token_id, dev)
            dt = time.time() - t0
            for p, r in zip(chunk, res):
                text = tok.decode([t for t in r["tokens"] if t not in eos], skip_special_tokens=True)
                row = {"model": name, "rep": rep, "prompt_id": p["id"], "j": p["j"], "domain": p["domain"], "gold": p["gold"],
                       "n_tokens": len(r["tokens"]), "finish": r["finish"], "truncated": r["finish"] == "length",
                       "text": text, "batch_seconds": dt, "scorer": D.SCORER_VERSION}
                if cat == "math":
                    pred = D.extract_math(text)
                    row.update(pred=pred, unextractable=pred is None, correct=D.math_correct(pred, p["gold"]))
                else:
                    s = D.score_short(text, p["gold"], p["family"])
                    row.update(pred=s["normalised"], unextractable=s["empty"], correct=s["exact"],
                               format_compliant=s["format_compliant"], contains_answer=s["contains"])
                out.append(row)
    return out
