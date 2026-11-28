"""Part C: KV-cache compression of Qwen2.5-1.5B-Instruct (FP16, SDPA) on the 180 supplied retrieval prompts.

Per prompt (identical procedure for every policy; policy order rotated by prompt index):
 1. chat-template the supplied user_text (default Qwen system prompt, add_generation_prompt=True), tokenise once;
    context = tokens before "QUESTION_BEGIN", suffix = "QUESTION_BEGIN ... <|im_start|>assistant\\n".
 2. FP16 prefill of the context -> full FP16 cache (the compression point; budget measured here).
 3. Reference: suffix forward on the full cache (ordinary DynamicCache). Its suffix queries are captured with
    forward pre-hooks (q_proj + the same rotary embedding) and masked FP32 attention against the rotary-positioned
    cached keys gives the question-aware importance (SnapKV-inspired simplified scoring; the model itself keeps
    using SDPA). The gold code / evidence offsets are never passed to any policy.
 4. Each policy compresses a copy of the context cache, then runs the suffix on the compressed cache (logical
    rotary positions, physical cache positions), greedy-decodes <= 12 tokens, and teacher-forces the gold code and
    the FP16 reference's own answer tokens.
Policies: sink_recent, question_aware (FP16 eviction); int4_token (token-wise K + V), int4_kivi (channel-wise K /
token-wise V, the budget reference); hybrid (FP16 sink/recent/question-aware + INT2 channel-K/token-V);
keepall (100 % retention through the editing path, C1 validation) and the unchanged FP16 reference.
"""
from __future__ import annotations

import gzip
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from pa4.common.paths import DATA_REPO
from pa4.task2 import kvcache as kc

POLICIES = ["sink_recent", "question_aware", "int4_token", "int4_kivi", "hybrid", "keepall"]


def log(*a):
    print(time.strftime("%H:%M:%S"), "[C]", *a, flush=True)


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


# ============================================================================= model / data
def load_model(cfg, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    c = cfg["part_c"]
    src = c["local_model_dir"] or c["repo"]
    kw = {} if c["local_model_dir"] else {"revision": c["revision"]}
    tok = AutoTokenizer.from_pretrained(src, **kw)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float16, attn_implementation=c["attn_implementation"], **kw)
    model.to(device).eval()
    return model, tok, time.time() - t0


def load_cases():
    path = Path(DATA_REPO) / "data" / "kv_retrieval" / "kv_retrieval_cases.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def prepare(tok, case, marker="QUESTION_BEGIN"):
    """Token ids, context/suffix split and the evidence token span (evaluation only)."""
    msgs = [{"role": "user", "content": case["user_text"]}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids_t = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    assert list(ids) == list(ids_t), "chat-template tokenisation mismatch"
    off = text.index(case["user_text"])
    q_char = off + case["user_text"].index(marker)
    starts = [a for a, b in enc["offset_mapping"]]
    split = next(i for i, (a, b) in enumerate(enc["offset_mapping"]) if a >= q_char)
    assert starts[split] == q_char, "question marker does not start a token"
    ea, eb = off + case["evidence_char_start"], off + case["evidence_char_end"]
    ev = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < eb and b > ea]
    assert ev and max(ev) < split, "evidence must lie in the context"
    return {"ids": ids, "split": split, "evidence_tokens": ev, "n_tokens": len(ids)}


def extract(text: str, pattern: str):
    m = re.search(pattern, text)
    return m.group(0) if m else None


# ============================================================================= forward helpers
def fwd(model, ids, cache, pos0: int, phys0: int, keep: int = 1):
    dev = model.device
    n = len(ids)
    x = torch.tensor([ids], device=dev)
    pos = torch.arange(pos0, pos0 + n, device=dev)[None]
    cp = torch.arange(phys0, phys0 + n, device=dev)
    out = model(input_ids=x, past_key_values=cache, position_ids=pos, cache_position=cp, use_cache=True, logits_to_keep=keep)
    return out.logits[0].float()


class QueryCapture:
    """Forward pre-hooks that record each layer's rotary-embedded queries (no change to the model's computation)."""

    def __init__(self, model):
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

        self.q, self.handles, self.rot = {}, [], apply_rotary_pos_emb
        for li, layer in enumerate(model.model.layers):
            self.handles.append(layer.self_attn.register_forward_pre_hook(self._hook(li), with_kwargs=True))

    def _hook(self, li):
        def h(mod, args, kwargs):
            hs = kwargs["hidden_states"]
            cos, sin = kwargs["position_embeddings"]
            q = mod.q_proj(hs).view(*hs.shape[:-1], -1, mod.head_dim).transpose(1, 2)
            self.q[li] = self.rot(q, q, cos, sin)[0]
        return h

    def remove(self):
        for h in self.handles:
            h.remove()


def importance_from(model, cap: QueryCapture, cache: DynamicCache, L: int) -> torch.Tensor:
    """(nl, Hkv, L) attention mass on context keys, softmax over context + causal suffix keys, FP32,
    summed over suffix queries and over the query heads of each KV group."""
    cfg = model.config
    g = cfg.num_attention_heads // cfg.num_key_value_heads
    imp = []
    for li, layer in enumerate(cache.layers):
        q = cap.q[li].float()  # (1, Hq, s, d)
        k = layer.keys.float()  # (1, Hkv, L + s, d)
        s = q.shape[-2]
        k = k.repeat_interleave(g, dim=1)
        sc = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        j = torch.arange(k.shape[-2], device=q.device)[None, :]
        i = torch.arange(s, device=q.device)[:, None] + L
        sc = sc.masked_fill(j > i, float("-inf"))
        p = torch.softmax(sc, dim=-1)[..., :L].sum(dim=-2)  # (1, Hq, L)
        imp.append(p[0].view(cfg.num_key_value_heads, g, L).sum(1))
    return torch.stack(imp)


def kl(p_logits, q_logits):
    """KL(P || Q) per row, P = FP16 reference, Q = policy (full vocabulary, FP32)."""
    lp, lq = F.log_softmax(p_logits, -1), F.log_softmax(q_logits, -1)
    return (lp.exp() * (lp - lq)).sum(-1)


def greedy(model, cache, first_logits, pos0, phys0, max_new, eos_ids):
    toks, logits = [], first_logits
    pos, phys = pos0, phys0
    for _ in range(max_new):
        nxt = int(logits.argmax())
        toks.append(nxt)
        if nxt in eos_ids:
            break
        logits = fwd(model, [nxt], cache, pos, phys)[-1]
        pos, phys = pos + 1, phys + 1
    return toks


def teacher_forced(model, cache, first_logits, tokens, pos0, phys0):
    """Logits predicting tokens[0..n-1]: row 0 = post-prefill logits, rows 1.. from one forward over tokens[:-1]."""
    if len(tokens) > 1:
        rest = fwd(model, tokens[:-1], cache, pos0, phys0, keep=len(tokens) - 1)
        return torch.cat([first_logits[None], rest], 0)
    return first_logits[None]


def nll(logits, tokens):
    lp = F.log_softmax(logits, -1)
    v = -lp[torch.arange(len(tokens)), torch.tensor(tokens, device=logits.device)]
    return float(v.sum()), float(v.mean())


# ============================================================================= one prompt
def evaluate_prompt(model, tok, case, cfg, prompt_index: int, keep_masks: bool = False) -> dict:
    c = cfg["part_c"]
    dev = model.device
    mc = model.config
    nl, hkv, dh = mc.num_hidden_layers, mc.num_key_value_heads, getattr(mc, "head_dim", mc.hidden_size // mc.num_attention_heads)
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")} - {None}
    pr = prepare(tok, case, c["question_marker"])
    ids, L = pr["ids"], pr["split"]
    ctx, suf = ids[:L], ids[L:]
    s = len(suf)
    gold = tok(case["code"], add_special_tokens=False)["input_ids"]
    row = {"id": case["id"], "index": prompt_index, "target_tokens": case["target_tokens"], "position": case["position"],
           "distractors": case["distractors"], "code": case["code"], "n_tokens": len(ids), "context_tokens": L,
           "suffix_tokens": s, "evidence_tokens": [min(pr["evidence_tokens"]), max(pr["evidence_tokens"]) + 1],
           "gold_tokens": gold}
    budget = kc.int_bytes(L, nl, hkv, dh, c["int4_bits"])
    full16 = kc.fp16_bytes(L, nl, hkv, dh)
    row.update(budget_bytes=budget, fp16_context_bytes=full16, budget_fraction=budget / full16)
    t_all = time.perf_counter()

    # ---- shared context prefill (compression point)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    _sync(dev)
    t0 = time.perf_counter()
    cache = DynamicCache()
    with torch.no_grad():
        fwd(model, ctx, cache, 0, 0)
    _sync(dev)
    row["context_prefill_seconds"] = time.perf_counter() - t0
    if dev.type == "cuda":
        row["context_prefill_peak_allocated_gb"] = torch.cuda.max_memory_allocated(dev) / 2**30
    kv_ctx = [(l.keys.clone(), l.values.clone()) for l in cache.layers]

    # ---- reference suffix pass (+ question-aware importance from its queries)
    cap = QueryCapture(model)
    _sync(dev)
    t0 = time.perf_counter()
    with torch.no_grad():
        ref_first = fwd(model, suf, cache, L, L)[-1]
    _sync(dev)
    t_suffix_full = time.perf_counter() - t0
    cap.remove()
    t0 = time.perf_counter()
    with torch.no_grad():
        imp = importance_from(model, cap, cache, L)
    _sync(dev)
    t_imp = time.perf_counter() - t0
    cap.q.clear()
    row["scoring"] = {"suffix_forward_full_cache_seconds": t_suffix_full, "importance_seconds": t_imp}
    ref_cache_tf = kc.clone_dynamic(cache)
    _sync(dev)
    t0 = time.perf_counter()
    with torch.no_grad():
        ref_gen = greedy(model, cache, ref_first, L + s, L + s, c["max_new_tokens"], eos)
    _sync(dev)
    ref_decode = time.perf_counter() - t0
    ref_answer = [t for t in ref_gen if t not in eos]
    with torch.no_grad():
        ref_tf_gold = teacher_forced(model, kc.clone_dynamic(ref_cache_tf), ref_first, gold, L + s, L + s)
        ref_tf_ref = teacher_forced(model, ref_cache_tf, ref_first, ref_answer or gold, L + s, L + s)
    text = tok.decode(ref_gen, skip_special_tokens=True)
    pred = extract(text, c["answer_regex"])
    row["fp16"] = {"generated": ref_gen, "text": text, "pred": pred, "correct": pred == case["code"],
                   "nll_gold": nll(ref_tf_gold, gold), "nll_ref_answer": nll(ref_tf_ref, ref_answer or gold),
                   "decode_seconds": ref_decode, "suffix_prefill_seconds": t_suffix_full, "n_generated": len(ref_gen),
                   "context_bytes": full16, "fraction_of_fp16": 1.0, "finite": bool(torch.isfinite(ref_first).all())}
    del cache

    # ---- policies
    ev = torch.arange(*row["evidence_tokens"], device=dev)
    order = POLICIES[prompt_index % len(POLICIES):] + POLICIES[: prompt_index % len(POLICIES)]
    row["policy_order"] = order
    for pol in order:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
        r = {}
        _sync(dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            if pol == "sink_recent":
                n = kc.eviction_positions(budget, nl, hkv, dh, 0)
                idx = kc.sink_recent_indices(L, int(n), c["sink"]).to(dev)
                pc = kc.build_eviction(kv_ctx, [idx] * nl, store_index=False)
                sel = idx[None, None].expand(nl, hkv, -1)
                r["fp16_positions"] = int(idx.numel())
            elif pol == "question_aware":
                n = int(kc.eviction_positions(budget, nl, hkv, dh, c["index_bytes"]))
                sel = kc.qa_indices(imp, n, c["sink"], c["recent"])
                pc = kc.build_eviction(kv_ctx, list(sel), store_index=True)
                r["fp16_positions"] = n
            elif pol == "int4_token":
                pc = kc.build_quant(kv_ctx, "token", "token", c["int4_bits"])
                sel = None
            elif pol == "int4_kivi":
                pc = kc.build_quant(kv_ctx, "channel", "token", c["int4_bits"])
                sel = None
            elif pol == "hybrid":
                n = kc.hybrid_choose(budget, L, nl, hkv, dh, c["hybrid_low_bits"], c["index_bytes"], c["sink"] + c["recent"])
                sel = kc.qa_indices(imp, n, c["sink"], c["recent"])
                pc = kc.build_hybrid(kv_ctx, list(sel), c["hybrid_low_bits"])
                r["fp16_positions"] = n
                r["low_bit_positions"] = L - n
                r["low_bit_complete_groups"] = (L - n) // 64
                r["fp16_remainder"] = (L - n) % 64
            elif pol == "keepall":
                pc = kc.build_keepall(kv_ctx)
                sel = None
        _sync(dev)
        r["compress_seconds"] = time.perf_counter() - t0
        if pol in ("question_aware", "hybrid"):
            r["scoring_seconds"] = t_suffix_full + t_imp
        nb = pc.nbytes()
        r["context_bytes"] = nb["total"]
        r["context_bytes_detail"] = nb
        r["fraction_of_fp16"] = nb["total"] / full16
        r["within_budget"] = pol == "keepall" or nb["total"] <= budget
        if pol == "int4_kivi":
            assert nb["total"] == budget, (nb, budget)
        if pol in ("int4_token", "int4_kivi", "hybrid"):
            r["reconstruction"] = {k: v for k, v in kc.reconstruction_errors(kv_ctx, pc, L).items() if k != "per_layer"}
        if sel is not None:
            inev = torch.isin(sel, ev)  # (nl, H, n)
            per = inev.sum(-1).float() / len(ev)  # fraction of evidence tokens retained per (layer, head)
            r["evidence_retained_mean"] = float(per.mean())
            r["evidence_retained_min"] = float(per.min())
            anyh = torch.zeros(len(ev), dtype=torch.bool, device=dev)
            allh = torch.ones(len(ev), dtype=torch.bool, device=dev)
            for li in range(nl):
                for h in range(hkv):
                    m = torch.isin(ev, sel[li, h])
                    anyh |= m
                    allh &= m
            r["evidence_retained_any_head"] = float(anyh.float().mean())
            r["evidence_retained_all_heads"] = float(allh.float().mean())
            if keep_masks:
                cnt = torch.zeros(L, device=dev)
                cnt.scatter_add_(0, sel.reshape(-1), torch.ones(sel.numel(), device=dev))
                r["selection_share_per_token"] = (cnt / (nl * hkv)).half().cpu().tolist()
        phys = pc.get_seq_length()
        _sync(dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            first = fwd(model, suf, pc, L, phys)[-1]
        _sync(dev)
        r["suffix_prefill_seconds"] = time.perf_counter() - t0
        r["finite"] = bool(torch.isfinite(first).all())
        r["kl_post_prefill"] = float(kl(ref_first[None], first[None])[0])
        tf_cache = pc.clone()
        _sync(dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            gen = greedy(model, pc, first, L + s, phys + s, c["max_new_tokens"], eos)
        _sync(dev)
        r["decode_seconds"] = time.perf_counter() - t0
        r["n_generated"] = len(gen)
        live = pc.nbytes()
        r["live_cache_bytes_end"] = live["total"]
        r["shared_suffix_generated_fp16_bytes"] = kc.fp16_bytes(s + max(0, len(gen) - 1), nl, hkv, dh)
        r["stream_flushes"] = int(sum(l.flushes for l in pc.layers))
        with torch.no_grad():
            tfg = teacher_forced(model, tf_cache.clone(), first, gold, L + s, phys + s)
            tfr = teacher_forced(model, tf_cache, first, ref_answer or gold, L + s, phys + s)
        r["nll_gold"] = nll(tfg, gold)
        r["nll_ref_answer"] = nll(tfr, ref_answer or gold)
        r["kl_teacher_forced_gold_mean"] = float(kl(ref_tf_gold, tfg).mean())
        r["kl_teacher_forced_ref_mean"] = float(kl(ref_tf_ref, tfr).mean())
        text = tok.decode(gen, skip_special_tokens=True)
        r.update(generated=gen, text=text, pred=extract(text, c["answer_regex"]))
        r["correct"] = r["pred"] == case["code"]
        r["same_as_fp16"] = gen == ref_gen
        if dev.type == "cuda":
            r["peak_allocated_gb"] = torch.cuda.max_memory_allocated(dev) / 2**30
        row[pol] = r
        del pc, tf_cache
    row["seconds_total"] = time.perf_counter() - t_all
    return row


# ============================================================================= C1 validation (subset)
def c1_checks(model, tok, cases, cfg, indices) -> list:
    """(i) full-forward vs split prefill/suffix logits; (ii) keep-all edited cache vs model.generate (greedy);
    (iii) evicted cache vs a full forward with the equivalent custom 4D mask (rotary positions + physical length)."""
    c = cfg["part_c"]
    dev = model.device
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    out = []
    for i in indices:
        case = cases[i]
        pr = prepare(tok, case, c["question_marker"])
        ids, L = pr["ids"], pr["split"]
        s = len(ids) - L
        r = {"id": case["id"], "context_tokens": L, "suffix_tokens": s}
        with torch.no_grad():
            full = model(input_ids=torch.tensor([ids], device=dev), logits_to_keep=s).logits[0].float()
            cache = DynamicCache()
            fwd(model, ids[:L], cache, 0, 0)
            kv = [(l.keys.clone(), l.values.clone()) for l in cache.layers]
            split = fwd(model, ids[L:], cache, L, L, keep=s)
        r["split_vs_full"] = {"max_abs_logit_diff": float((full - split).abs().max()),
                              "argmax_agree": float((full.argmax(-1) == split.argmax(-1)).float().mean()),
                              "kl_mean": float(kl(full, split).mean()), "finite": bool(torch.isfinite(split).all())}
        with torch.no_grad():
            g = model.generate(torch.tensor([ids], device=dev), attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=dev),
                               max_new_tokens=c["max_new_tokens"], do_sample=False, temperature=None, top_p=None, top_k=None,
                               repetition_penalty=1.0, eos_token_id=eos, pad_token_id=eos[-1])[0, len(ids):].tolist()
            pc = kc.build_keepall(kv)
            first = fwd(model, ids[L:], pc, L, pc.get_seq_length())[-1]
            ours = greedy(model, pc, first, len(ids), len(ids), c["max_new_tokens"], set(eos))
        r["keepall_vs_generate"] = {"generate": g, "ours": ours, "identical": g == ours,
                                    "post_prefill_max_abs_diff": float((first - split[-1]).abs().max()),
                                    "finite": bool(torch.isfinite(first).all())}
        # eviction equivalence: keep sink + recent + every 3rd position (shared), compare with masked full forward
        keep = torch.zeros(L, dtype=torch.bool)
        keep[:8] = True
        keep[-64:] = True
        keep[::3] = True
        idx = torch.nonzero(keep)[:, 0].to(dev)
        with torch.no_grad():
            pe = kc.build_eviction(kv, [idx] * len(kv), store_index=False)
            ev_logits = fwd(model, ids[L:], pe, L, pe.get_seq_length(), keep=s)
            n = len(ids)
            m = torch.tril(torch.ones(n, n, dtype=torch.bool, device=dev))
            m[L:, :L] &= keep.to(dev)[None, :]
            masked = model(input_ids=torch.tensor([ids], device=dev), attention_mask=m[None, None], logits_to_keep=s).logits[0].float()
        r["eviction_vs_masked_full"] = {"kept": int(idx.numel()), "physical_cache_len": int(pe.get_seq_length()),
                                        "max_abs_logit_diff": float((ev_logits - masked).abs().max()),
                                        "argmax_agree": float((ev_logits.argmax(-1) == masked.argmax(-1)).float().mean()),
                                        "kl_mean": float(kl(masked, ev_logits).mean())}
        # wrong rotary positions (physical instead of logical) must NOT match - shows the position bookkeeping matters
        with torch.no_grad():
            pe2 = kc.build_eviction(kv, [idx] * len(kv), store_index=False)
            bad = fwd(model, ids[L:], pe2, pe2.get_seq_length(), pe2.get_seq_length(), keep=s)
        r["eviction_with_physical_positions_max_abs_diff"] = float((bad - masked).abs().max())
        out.append(r)
        log(f"C1 {case['id']}: split-vs-full {r['split_vs_full']['max_abs_logit_diff']:.3f}, keepall==generate "
            f"{r['keepall_vs_generate']['identical']}, evict-vs-mask {r['eviction_vs_masked_full']['max_abs_logit_diff']:.3f} "
            f"(wrong positions {r['eviction_with_physical_positions_max_abs_diff']:.2f})")
        del cache, kv, pc, pe, pe2
    return out


# ============================================================================= C5 encode/decode benchmark
def benchmark(model, tok, cases, cfg) -> list:
    c = cfg["part_c"]
    bc = c["bench"]
    dev = model.device
    mc = model.config
    nl, hkv = mc.num_hidden_layers, mc.num_key_value_heads
    rows = []
    base_ids = prepare(tok, next(x for x in cases if x["target_tokens"] == max(y["target_tokens"] for y in cases)))["ids"]
    for L in bc["lengths"]:
        ids = (base_ids * (L // len(base_ids) + 1))[:L]
        for B in bc["batches"]:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            with torch.no_grad():
                cache = DynamicCache()
                for b in range(B):  # prefill one sequence at a time (prefill memory is not what is measured here)
                    cb = DynamicCache()
                    model(input_ids=torch.tensor([ids], device=dev), past_key_values=cb, use_cache=True, logits_to_keep=1)
                    if b == 0:
                        kv = [[l.keys, l.values] for l in cb.layers]
                    else:
                        for li, l in enumerate(cb.layers):
                            kv[li][0] = torch.cat([kv[li][0], l.keys], 0)
                            kv[li][1] = torch.cat([kv[li][1], l.values], 0)
                    del cb
            kv = [tuple(x) for x in kv]
            fp16_bytes = sum(k.numel() * 2 + v.numel() * 2 for k, v in kv)
            nxt = torch.full((B, 1), ids[-1], device=dev)
            pos = torch.full((B, 1), L, device=dev)
            cp = torch.tensor([L], device=dev)

            def step(cache_obj):
                model(input_ids=nxt, past_key_values=cache_obj, position_ids=pos, cache_position=cp, use_cache=True, logits_to_keep=1)

            def fp16_cache():
                d = DynamicCache()
                for li, (k, v) in enumerate(kv):
                    d.update(k, v, li)  # views: the timed step only concatenates the new token
                return d

            variants = {"fp16": None, "int4_token": ("token", "token", 4), "int4_kivi": ("channel", "token", 4),
                        "int2_kivi_lowbit_part": ("channel", "token", 2)}
            for name, spec in variants.items():
                r = {"L": L, "B": B, "variant": name, "reps": bc["reps"], "warmup": bc["warmup"], "fp16_bytes": fp16_bytes}
                try:
                    with torch.no_grad():
                        if spec is None:
                            mk = fp16_cache
                            r["serialized_bytes"] = fp16_bytes
                        else:
                            kl_, vl_, bits = spec
                            ts = []
                            for it in range(bc["warmup"] + bc["reps"]):
                                _sync(dev)
                                t0 = time.perf_counter()
                                pc = kc.build_quant(kv, kl_, vl_, bits, stream=True)
                                _sync(dev)
                                if it >= bc["warmup"]:
                                    ts.append((time.perf_counter() - t0) * 1e3)
                            r["pack_ms"] = {"median": float(np.median(ts)), "mean": float(np.mean(ts)), "std": float(np.std(ts))}
                            r["serialized_bytes"] = pc.nbytes()["total"]
                            ts = []
                            for it in range(bc["warmup"] + bc["reps"]):
                                _sync(dev)
                                t0 = time.perf_counter()
                                for l in pc.layers:
                                    kc.unpack_tokens(l.kpack)
                                    kc.unpack_tokens(l.vpack)
                                _sync(dev)
                                if it >= bc["warmup"]:
                                    ts.append((time.perf_counter() - t0) * 1e3)
                            r["unpack_ms"] = {"median": float(np.median(ts)), "mean": float(np.mean(ts)), "std": float(np.std(ts))}
                            mk = lambda: pc.clone()
                        ts, peaks = [], []
                        for it in range(bc["warmup"] + bc["reps"]):
                            co = mk()
                            _sync(dev)
                            if dev.type == "cuda":
                                torch.cuda.reset_peak_memory_stats(dev)
                                base = torch.cuda.memory_allocated(dev)
                            t0 = time.perf_counter()
                            step(co)
                            _sync(dev)
                            if it >= bc["warmup"]:
                                ts.append((time.perf_counter() - t0) * 1e3)
                                if dev.type == "cuda":
                                    peaks.append((torch.cuda.max_memory_allocated(dev) - base) / 2**30)
                            del co
                        r["decode_step_ms"] = {"median": float(np.median(ts)), "mean": float(np.mean(ts)), "std": float(np.std(ts))}
                        if peaks:
                            r["decode_step_peak_extra_allocated_gb"] = float(np.max(peaks))
                            r["model_weights_gb"] = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**30
                    r["status"] = "ok"
                except torch.cuda.OutOfMemoryError:
                    r["status"] = "oom"
                    torch.cuda.empty_cache()
                rows.append(r)
                log(f"bench L={L} B={B} {name}: step {r.get('decode_step_ms', {}).get('median', float('nan')):.1f} ms, "
                    f"pack {r.get('pack_ms', {}).get('median', float('nan')):.1f} ms, unpack {r.get('unpack_ms', {}).get('median', float('nan')):.1f} ms, "
                    f"bytes {r.get('serialized_bytes', 0) / 2**20:.1f} MB")
                if spec is not None:
                    del pc
            del kv
    return rows
