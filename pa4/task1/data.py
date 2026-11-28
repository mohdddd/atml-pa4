"""Task 1 data: locked calibration/development sequences, perplexity windows and HellaSwag examples.

All files come from the course data repo's `setup_data.py --public` (copied to splits/common/public_locked).
Nothing here samples data: the order of every file is the supplied order.
"""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import torch

from pa4.task1.config import data_dir


def _read(name: str) -> list[dict]:
    p = Path(data_dir()) / name
    with gzip.open(p, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def token_sequences(name: str, n: int | None = None) -> tuple[torch.Tensor, list[int]]:
    """Calibration / development manifests: [n, 512] token ids (supplied order) and their C4 source rows."""
    rows = _read(name)
    if n is not None:
        rows = rows[:n]
    lens = {len(r["token_ids"]) for r in rows}
    assert lens == {512}, f"{name}: expected 512-token sequences, got lengths {lens}"
    return torch.tensor([r["token_ids"] for r in rows], dtype=torch.long), [r["source_row"] for r in rows]


def eval_windows(name: str, n: int | None = None) -> list[dict]:
    """Perplexity windows. Each window is one independently evaluated sequence (no state carried across).

    `score_target_offsets = [a, b]` -> targets token_ids[a:b] are scored (a = 1: the first token of every
    window is never scored); `scored_tokens = b - a`. Window ids are positions in the supplied file.
    """
    rows = _read(name)
    if n is not None:
        rows = rows[:n]
    out = []
    for i, r in enumerate(rows):
        a, b = r["score_target_offsets"]
        assert a >= 1 and b - a == r["scored_tokens"] and b <= len(r["token_ids"]), (name, i)
        out.append(dict(window_id=i, token_ids=r["token_ids"], start=a, end=b, n=r["scored_tokens"],
                        source_row=r["source_row"], token_offset=r["token_offset"]))
    return out


# ---------------- HellaSwag (lm-evaluation-harness `hellaswag` task, version 1.0) ----------------
def hs_preprocess(text: str) -> str:
    """lm_eval/tasks/hellaswag/utils.py:preprocess (WikiHow bracket artefacts removed)."""
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def hs_doc(doc: dict) -> dict:
    """lm_eval hellaswag process_docs: query = preprocess(activity_label + ': ' + ctx_a + ' ' + ctx_b.capitalize())."""
    ctx = doc["ctx_a"] + " " + doc["ctx_b"].capitalize()
    return {
        "query": hs_preprocess(doc["activity_label"] + ": " + ctx),
        "choices": [hs_preprocess(e) for e in doc["endings"]],
        "gold": int(doc["label"]),
    }


def hellaswag(n: int | None = None) -> list[dict]:
    rows = _read("hellaswag_val_locked.jsonl.gz")
    rows = sorted(rows, key=lambda r: r["order"])
    assert [r["order"] for r in rows] == list(range(len(rows)))
    if n is not None:
        rows = rows[:n]
    out = []
    for r in rows:
        d = hs_doc(r["example"])
        d.update(order=r["order"], source_row_index=r["source_row_index"], ind=r["example"].get("ind"))
        out.append(d)
    return out


def encode_pair(tok, context: str, continuation: str) -> tuple[list[int], list[int]]:
    """lm_eval HFLM._encode_pair: trailing context spaces move to the continuation; the continuation tokens are
    whole[len(context_enc):] so the boundary matches the joint tokenisation. No special tokens."""
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole = tok(context + continuation, add_special_tokens=False)["input_ids"]
    ctx = tok(context, add_special_tokens=False)["input_ids"]
    return ctx, whole[len(ctx):]


def hellaswag_requests(tok, docs: list[dict]) -> list[dict]:
    """One request per (example, ending): context = query, continuation = ' ' + choice (target_delimiter)."""
    reqs = []
    for d in docs:
        for j, ch in enumerate(d["choices"]):
            ctx, cont = encode_pair(tok, d["query"], " " + ch)
            assert len(cont) > 0
            reqs.append(dict(order=d["order"], choice=j, ctx=ctx, cont=cont, char_len=len(ch)))
    return reqs
