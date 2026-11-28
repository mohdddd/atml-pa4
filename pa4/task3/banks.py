"""Fixed prefix banks on the 120 held-out prompts (Step 5).

Same prompts, chat template, seed formula, 192-token cap and position rule as the course script
(setup_data.py --prefix-banks), sampled with our own sampler at T = 1, top-p = 1, top-k off, repetition_penalty 1.0:
  teacher                     target (1.5B), batched ancestral sampling
  original_draft              original 0.5B student, batched ancestral sampling
  exact_spec_original_gamma4  our exact speculative sampler, original draft, gamma = 4, seeds matched to `teacher`
  own_<run>                   each trained student's merged checkpoint (named producing checkpoint)
One record per prompt: the full sampled response (EOS included if emitted) and the selected positions; the prefix for
position p is response_ids[:p-1] (predicting response token p).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from pa4.common.runlog import read_jsonl
from pa4.task3 import data as D
from pa4.task3 import models as M
from pa4.task3 import specdec as sd


def log(*a):
    print(time.strftime("%H:%M:%S"), "[banks]", *a, flush=True)


def _rows_done(out: Path) -> set:
    return {r["prompt_id"] for r in read_jsonl(out)} if out.exists() else set()


def ancestral_bank(cfg, name: str, producer: str, model, tok, prompts: list, dev, out: Path) -> None:
    eos = M.eos_ids(tok, cfg)
    done = _rows_done(out)
    todo = [p for p in prompts if p["id"] not in done]
    bs = cfg["banks"]["batch_size"]
    for b in range(0, len(todo), bs):
        chunk = todo[b:b + bs]
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.time()
        res = sd.batch_sample(model, [D.chat_ids(tok, p["text"]) for p in chunk], [D.bank_seed(name, p["j"]) for p in chunk],
                              cfg["banks"]["max_new"], eos, tok.pad_token_id or tok.eos_token_id, dev)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt = time.time() - t0
        with open(out, "a") as f:
            for p, r in zip(chunk, res):
                f.write(json.dumps({"prompt_id": p["id"], "j": p["j"], "domain": p["domain"], "bank": name, "producer": producer,
                                    "seed": D.bank_seed(name, p["j"]), "sampler": "batched_ancestral", "batch_size": len(chunk),
                                    "response_ids": r["tokens"], "finish": r["finish"], "source_length": len(r["tokens"]),
                                    "positions": D.bank_positions(p["id"], name, len(r["tokens"]), cfg["banks"]["position_bins"]),
                                    "batch_seconds": dt}) + "\n")
        log(f"{name}: {b + len(chunk)}/{len(todo)} ({dt:.1f}s)")


def spec_bank(cfg, target, draft, tok, prompts: list, dev, out: Path, name: str = "exact_spec_original_gamma4") -> None:
    eos = M.eos_ids(tok, cfg)
    done = _rows_done(out)
    T, Dr = sd.HFRunner(target, dev), sd.HFRunner(draft, dev)
    g = cfg["banks"]["spec_gamma"]
    for p in prompts:
        if p["id"] in done:
            continue
        t0 = time.time()
        r = sd.speculative(T, Dr, D.chat_ids(tok, p["text"]), cfg["banks"]["max_new"], g,
                           np.random.Generator(np.random.PCG64(D.bank_seed(name, p["j"]))), eos)
        with open(out, "a") as f:
            f.write(json.dumps({"prompt_id": p["id"], "j": p["j"], "domain": p["domain"], "bank": name,
                                "producer": f"exact speculative sampler, target + original draft, gamma={g}",
                                "seed": D.bank_seed(name, p["j"]), "sampler": "speculative",
                                "response_ids": r.tokens, "finish": r.finish, "source_length": len(r.tokens),
                                "positions": D.bank_positions(p["id"], name, len(r.tokens), cfg["banks"]["position_bins"]),
                                "seconds": time.time() - t0, "spec": r.summary()}) + "\n")
    log(f"{name}: done")
