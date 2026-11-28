"""Task 3 prompts, chat formatting, the distillation prompt schedule and the prefix-bank position rule.

Prompts
  train: 500 GSM8K training questions (supplied IDs, locked rows in splits/common) + 300 short-form training
         instructions (course data repo) = the 800-prompt pool shared by both methods.
  test : 60 GSM8K test questions (ids GSM8K-<order:04d>) then the 60 short-form test prompts in file order
         (30 familiar-template, 30 shifted-template) = the 120 held-out prompts (index j as in the course bank script).
Formatting: tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True) with the
default Qwen system prompt, for every model and condition.
"""
from __future__ import annotations

import gzip
import json
import random
import re

import numpy as np

from pa4.common.paths import DATA_REPO, REPO

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def _read_jsonl(p):
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt", encoding="utf8") as f:
        return [json.loads(x) for x in f if x.strip()]


def gsm_gold(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


def load_prompts(cfg) -> dict:
    d = cfg["data"]
    tr = _read_jsonl(REPO / d["gsm8k_train"])
    te = _read_jsonl(REPO / d["gsm8k_test"])
    s_tr = _read_jsonl(DATA_REPO / d["short_train"])
    s_te = _read_jsonl(DATA_REPO / d["short_test"])
    train = [{"id": f"GSM8K-train-{r['order']:04d}", "cat": "math", "domain": "math", "text": r["example"]["question"],
              "gold": gsm_gold(r["example"]["answer"]), "source_row_index": r["source_row_index"]} for r in tr]
    train += [{"id": x["id"], "cat": "short", "domain": "familiar", "text": x["input"], "gold": x["answer"],
               "family": x["family"]} for x in s_tr]
    test = [{"id": f"GSM8K-{r['order']:04d}", "cat": "math", "domain": "math", "text": r["example"]["question"],
             "gold": gsm_gold(r["example"]["answer"]), "source_row_index": r["source_row_index"]} for r in te]
    test += [{"id": x["id"], "cat": "short", "domain": x["split"], "text": x["input"], "gold": x["answer"],
              "family": x["family"]} for x in s_te]
    for j, p in enumerate(test):
        p["j"] = j
    for i, p in enumerate(train):
        p["i"] = i
    return {"train": train, "test": test}


def template_of(text: str, answer: str) -> str:
    s = text.replace(answer, "<A>")
    s = re.sub(r"\d+", "<N>", s)
    s = re.sub(r"\b(" + "|".join(MONTHS) + r")\b", "<M>", s)
    return re.sub(r"\b[A-Z]{2}\b", "<C>", s)


def data_checks(P: dict) -> dict:
    """No test question/prompt in training; short-form template families: training templates == familiar test
    templates, shifted test templates never appear in training."""
    tr, te = P["train"], P["test"]
    tr_text = {p["text"] for p in tr}
    out = {"n_train_math": sum(p["cat"] == "math" for p in tr), "n_train_short": sum(p["cat"] == "short" for p in tr),
           "n_test_math": sum(p["domain"] == "math" for p in te), "n_test_familiar": sum(p["domain"] == "familiar" for p in te),
           "n_test_shifted": sum(p["domain"] == "shifted" for p in te),
           "test_prompts_in_training": sum(p["text"] in tr_text for p in te)}
    tt = {template_of(p["text"], p["gold"]) for p in tr if p["cat"] == "short"}
    fam = {template_of(p["text"], p["gold"]) for p in te if p["domain"] == "familiar"}
    sh = {template_of(p["text"], p["gold"]) for p in te if p["domain"] == "shifted"}
    out.update(train_templates=sorted(tt), familiar_templates=sorted(fam), shifted_templates=sorted(sh),
               familiar_equals_training_templates=fam == tt, shifted_templates_in_training=len(sh & tt),
               test_ids_unique=len({p["id"] for p in te}) == len(te))
    out["pass"] = (out["test_prompts_in_training"] == 0 and out["familiar_equals_training_templates"]
                   and out["shifted_templates_in_training"] == 0 and out["n_train_math"] == 500 and out["n_train_short"] == 300
                   and out["n_test_math"] == 60 and out["n_test_familiar"] == 30 and out["n_test_shifted"] == 30)
    return out


def chat_ids(tok, text: str) -> list[int]:
    ids = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True)
    return list(ids["input_ids"] if isinstance(ids, dict) else ids)


def chat_text(tok, text: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


# ============================================================================= distillation schedule
class Schedule:
    """Per category, a seeded permutation of the prompts (file order -> numpy PCG64(seed).permutation), traversed
    cyclically; prompts are reused once a category is exhausted. Category choice: the one with the smaller fraction of
    its quota consumed (ties -> math); a category whose quota is full is never chosen."""

    def __init__(self, train: list, seed: int, quota: dict, subset: dict | None = None):
        self.quota = dict(quota)
        self.order = {}
        for cat in ("math", "short"):
            items = [p for p in train if p["cat"] == cat]
            if subset and subset.get(cat):
                items = items[: subset[cat]]
            perm = np.random.Generator(np.random.PCG64(seed)).permutation(len(items)) if cat == "math" else \
                np.random.Generator(np.random.PCG64(seed + 1)).permutation(len(items))
            self.order[cat] = [items[k] for k in perm]
        self.ptr = {"math": 0, "short": 0}

    def next_category(self, used: dict) -> str | None:
        open_ = [c for c in ("math", "short") if used[c] < self.quota[c]]
        if not open_:
            return None
        return min(open_, key=lambda c: (used[c] / self.quota[c], c != "math"))

    def next_prompt(self, cat: str) -> tuple[dict, int]:
        k = self.ptr[cat]
        self.ptr[cat] += 1
        return self.order[cat][k % len(self.order[cat])], k

    def state(self) -> dict:
        return dict(self.ptr)

    def load_state(self, s: dict):
        self.ptr = dict(s)


# ============================================================================= prefix-bank rule (course script)
def bank_positions(pid: str, bank: str, seq_len: int, bins) -> list[int]:
    """Exactly the course script's rule: rng = random.Random(f'PA4-banks-v1:6304:{pid}:{bank}'); for each bin (lo, hi,
    n) sample min(n, |candidates|) of range(lo, min(hi, len) + 1), sorted. Position p = predicting response token p
    from the p-1 previous response tokens."""
    rng = random.Random(f"PA4-banks-v1:6304:{pid}:{bank}")
    out = []
    for lo, hi, n in bins:
        cand = list(range(lo, min(hi, seq_len) + 1))
        out.extend(sorted(rng.sample(cand, min(n, len(cand)))))
    return out


def bank_seed(bank: str, j: int) -> int:
    base = 6304 + 10007 * j
    if bank == "original_draft":
        return base + 123
    if bank.startswith("own_"):
        return base + 500 + 1 + ["own_off_s6304", "own_off_s6305", "own_on_s6304", "own_on_s6305"].index(bank)
    return base  # teacher and exact_spec_original_gamma4 (matched)


# ============================================================================= answer scoring (standalone accuracy)
SCORER_VERSION = "t3-v1"
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract_math(text: str) -> str | None:
    """Last \\boxed{...} content if present, else the whole response; then the last number in it (commas removed)."""
    seg = text
    i = text.rfind("\\boxed{")
    if i >= 0:
        depth, j = 0, i + len("\\boxed{")
        start = j
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                if depth == 0:
                    break
                depth -= 1
            j += 1
        seg = text[start:j]
    nums = _NUM.findall(seg)
    if not nums and seg is not text:
        nums = _NUM.findall(text)
    if not nums:
        return None
    return nums[-1].replace(",", "").rstrip(".")


def math_correct(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return False


_FAMILY_RE = {0: re.compile(r"^(" + "|".join(MONTHS) + r")$"), 1: re.compile(r"^\d+$"), 2: re.compile(r"^[A-Z]{2}$")}


def normalise_short(text: str) -> str:
    s = text.strip()
    s = s.strip("`*\"' ")
    if s.endswith("."):
        s = s[:-1]
    return s.strip()


def score_short(text: str, gold: str, family: int) -> dict:
    n = normalise_short(text)
    return {"normalised": n, "format_compliant": bool(_FAMILY_RE[family].match(n)), "exact": n == gold,
            "contains": re.search(r"(?<![A-Za-z0-9])" + re.escape(gold) + r"(?![A-Za-z0-9])", text) is not None,
            "empty": n == ""}
