"""Model loading (locked revisions, FP16, SDPA, frozen), tokenizer / chat-template agreement, LoRA students, merging.

Merging (one rounding): for every adapted projection W_fp16 <- fp16( fp32(W_fp16) + (alpha / r) * B_fp32 @ A_fp32 ),
applied to a freshly loaded FP16 0.5B backbone from the saved adapter tensors (independent of PEFT's in-place merge).
"""
from __future__ import annotations

import time
from pathlib import Path

import torch

from pa4.task3 import data as D


def load_tok(cfg, role: str):
    from transformers import AutoTokenizer

    kw = {"revision": cfg["model_revisions"][role]} if cfg["model_revisions"][role] else {}
    return AutoTokenizer.from_pretrained(cfg["model_repos"][role], **kw)


def load_model(cfg, role: str, device, src: str | Path | None = None):
    """role in {'target', 'draft'}; src overrides the path (merged checkpoints). Returns (model, seconds)."""
    from transformers import AutoModelForCausalLM

    t0 = time.time()
    if src is None:
        kw = {"revision": cfg["model_revisions"][role]} if cfg["model_revisions"][role] else {}
        src = cfg["model_repos"][role]
    else:
        kw = {}
    m = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float16, attn_implementation=cfg["models"]["attn_implementation"], **kw)
    m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return m, time.time() - t0


def eos_ids(tok, cfg) -> set:
    ids = {tok.convert_tokens_to_ids(t) for t in cfg["format"]["eos_tokens"]}
    assert None not in ids and all(isinstance(i, int) for i in ids), ids
    return ids


def param_counts(model) -> dict:
    """Parameters counted once (tied embedding / lm_head shared storage counted once)."""
    seen, total = set(), 0
    for p in model.parameters():
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        total += p.numel()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_unique": total, "trainable": trainable,
            "tied_embeddings": bool(getattr(model.config, "tie_word_embeddings", False))}


def tokenizer_agreement(tok_t, tok_d, prompts: list[dict]) -> dict:
    """Token IDs and chat-template outputs must agree between the two models on every prompt (920)."""
    bad_ids, bad_txt = [], []
    for p in prompts:
        if D.chat_text(tok_t, p["text"]) != D.chat_text(tok_d, p["text"]):
            bad_txt.append(p["id"])
        if D.chat_ids(tok_t, p["text"]) != D.chat_ids(tok_d, p["text"]):
            bad_ids.append(p["id"])
    extra = ["Example 123", "Hello there", "A complicated example with 𝜋", "<|im_end|>", "  leading spaces\n\ttabs"]
    bad_plain = [s for s in extra if tok_t.encode(s) != tok_d.encode(s)]
    return {"n_prompts": len(prompts), "chat_text_mismatch": bad_txt, "chat_ids_mismatch": bad_ids,
            "plain_encode_mismatch": bad_plain, "len_target_tok": len(tok_t), "len_draft_tok": len(tok_d),
            "eos_target": tok_t.eos_token, "eos_draft": tok_d.eos_token,
            "special_tokens_equal": tok_t.all_special_tokens == tok_d.all_special_tokens,
            "example_chat_text": D.chat_text(tok_t, prompts[0]["text"]),
            "pass": not bad_txt and not bad_ids and not bad_plain and len(tok_t) == len(tok_d)}


# ============================================================================= LoRA
def lora_config(cfg):
    from peft import LoraConfig

    L = cfg["distill"]["lora"]
    return LoraConfig(r=L["r"], lora_alpha=L["alpha"], lora_dropout=L["dropout"], target_modules=list(L["target_modules"]),
                      bias=L["bias"], task_type="CAUSAL_LM")


def make_student(cfg, device, seed: int):
    """Fresh FP16 0.5B backbone (frozen) + FP32 LoRA adapters initialised under torch.manual_seed(seed)."""
    from peft import get_peft_model

    base, secs = load_model(cfg, "draft", device)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    m = get_peft_model(base, lora_config(cfg))
    for n, p in m.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
    return m, secs


def lora_state(model) -> dict:
    return {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if "lora_" in n}


def adapter_param_count(model) -> int:
    return sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)


def load_adapter_into(model, state: dict):
    named = dict(model.named_parameters())
    for n, t in state.items():
        named[n].data.copy_(t.to(named[n].device, named[n].dtype))


def merge_into_fresh(cfg, device, adapter_state: dict) -> tuple[torch.nn.Module, dict]:
    """Fresh FP16 backbone; W <- fp16(fp32(W) + scale * B @ A) for every adapted projection."""
    L = cfg["distill"]["lora"]
    scale = L["alpha"] / L["r"]
    t0 = time.time()
    base, load_s = load_model(cfg, "draft", device)
    mods = dict(base.named_modules())
    n_merged = 0
    with torch.no_grad():
        for k, A in adapter_state.items():
            if ".lora_A." not in k:
                continue
            Bk = k.replace(".lora_A.", ".lora_B.")
            B = adapter_state[Bk]
            # base_model.model.<module path>.lora_A.default.weight -> <module path>
            path = k.split("base_model.model.", 1)[1].split(".lora_A.")[0]
            lin = mods[path]
            W = lin.weight
            W.copy_((W.float() + scale * (B.to(W.device).float() @ A.to(W.device).float())).to(W.dtype))
            n_merged += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return base, {"merged_projections": n_merged, "scale": scale, "load_seconds": load_s, "merge_seconds": time.time() - t0 - load_s}


@torch.inference_mode()
def compare_logits(m1, m2, batch_ids: list[list[int]], device) -> dict:
    """Same prompt batch through both models (one at a time, no padding): logit / probability differences."""
    mx, mkl, agree, n = 0.0, 0.0, 0, 0
    kls = []
    for ids in batch_ids:
        x = torch.tensor([ids], device=device)
        a = m1(input_ids=x).logits[0].float()
        b = m2(input_ids=x).logits[0].float()
        mx = max(mx, float((a - b).abs().max()))
        la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
        kl = (la.exp() * (la - lb)).sum(-1)
        kls.append(kl)
        agree += int((a.argmax(-1) == b.argmax(-1)).sum())
        n += a.shape[0]
    kl = torch.cat(kls)
    return {"positions": n, "max_abs_logit_diff": mx, "mean_kl": float(kl.mean()), "max_kl": float(kl.max()),
            "argmax_agreement": agree / n}
