"""Model loading, eligible-projection enumeration, parameter accounting, restoring the unchanged FP16 weights,
and block-by-block execution on cached calibration activations.
"""
from __future__ import annotations

import time

import torch
from torch import nn

PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PARENT = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn", "o_proj": "self_attn",
          "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}


def load(cfg: dict, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mid = cfg["model"]["local_dir"] or cfg["model"]["id"]
    rev = cfg["model"]["revision"]
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(
        mid, revision=rev, dtype=torch.float16, attn_implementation=cfg["model"]["attn_implementation"])
    model.to(device).eval()
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok, time.perf_counter() - t0


def layers(model) -> nn.ModuleList:
    return model.model.layers


def proj(layer, name: str) -> nn.Linear:
    return getattr(getattr(layer, PARENT[name]), name)


def eligible(model) -> list[tuple[int, str, nn.Linear]]:
    """Every eligible projection, in (block, PROJS) order. Asserts they are plain nn.Linear modules."""
    out = []
    for i, layer in enumerate(layers(model)):
        for n in PROJS:
            m = proj(layer, n)
            assert isinstance(m, nn.Linear), (i, n, type(m))
            out.append((i, n, m))
    return out


def param_accounting(model) -> dict:
    """Parameter counts with shared/tied tensors counted once (by storage pointer)."""
    elig_ptrs = {m.weight.data_ptr() for _, _, m in eligible(model)}
    seen, total, elig, other = set(), 0, 0, {}
    for name, p in model.named_parameters(remove_duplicate=False):
        ptr = p.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        total += p.numel()
        if ptr in elig_ptrs:
            elig += p.numel()
        else:
            kind = ("embedding/lm_head" if "embed" in name or "lm_head" in name else
                    "norm" if "norm" in name else "bias" if name.endswith("bias") else "other")
            other[kind] = other.get(kind, 0) + p.numel()
    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    return {
        "unique_params": total,
        "eligible_weights": elig,
        "uncompressed_params": total - elig,
        "uncompressed_by_kind": other,
        "tied_embeddings": bool(tied),
        "config_tie_word_embeddings": bool(getattr(model.config, "tie_word_embeddings", False)),
        "num_eligible_matrices": len(elig_ptrs),
        "num_layers": len(layers(model)),
        "eligible_shapes": sorted({(n, tuple(m.weight.shape)) for _, n, m in eligible(model)}),
    }


def snapshot(model) -> dict:
    """CPU copy of every tensor of the unchanged FP16 model (restored before each condition)."""
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


@torch.no_grad()
def restore(model, snap: dict) -> None:
    sd = model.state_dict()
    for k, v in snap.items():
        sd[k].copy_(v, non_blocking=False)


@torch.no_grad()
def fingerprint(model) -> float:
    """Cheap checksum of all eligible weights + norms (detects an un-restored model)."""
    s = 0.0
    for k, v in model.state_dict().items():
        if k.endswith("weight") and ("proj" in k or "norm" in k):
            s += float(v.float().abs().sum())
    return s


# ---------------- block-by-block execution on calibration activations ----------------
class Blocks:
    """Runs decoder blocks one at a time on cached hidden states [n, L, H] (FP16, on the model's device).

    Attention uses the model's SDPA path with attention_mask=None (all calibration sequences have the same
    length and no padding -> plain causal attention); rotary position embeddings use positions 0..L-1.
    """

    def __init__(self, model, batch: int = 8):
        self.model = model
        self.batch = batch
        self.dev = next(model.parameters()).device
        self._pe = {}

    def pe(self, b: int, L: int):
        key = (b, L)
        if key not in self._pe:
            pos = torch.arange(L, device=self.dev).unsqueeze(0).expand(b, L)
            dummy = torch.zeros(b, L, 1, device=self.dev, dtype=torch.float16)
            self._pe[key] = (pos, self.model.model.rotary_emb(dummy, pos))
        return self._pe[key]

    @torch.no_grad()
    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.model.model.embed_tokens(ids[i:i + self.batch].to(self.dev))
                          for i in range(0, len(ids), self.batch)])

    @torch.no_grad()
    def run(self, layer, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        out = torch.empty_like(x) if out is None else out
        for i in range(0, len(x), self.batch):
            xb = x[i:i + self.batch]
            pos, pe = self.pe(xb.shape[0], xb.shape[1])
            y = layer(xb, attention_mask=None, position_ids=pos, position_embeddings=pe)
            out[i:i + self.batch] = y[0] if isinstance(y, tuple) else y
        return out

    @torch.no_grad()
    def run_attn(self, layer, x_ln: torch.Tensor) -> torch.Tensor:
        """self_attn module only, on post-input-layernorm activations."""
        out = torch.empty_like(x_ln)
        for i in range(0, len(x_ln), self.batch):
            xb = x_ln[i:i + self.batch]
            _, pe = self.pe(xb.shape[0], xb.shape[1])
            y = layer.self_attn(hidden_states=xb, position_embeddings=pe, attention_mask=None)
            out[i:i + self.batch] = y[0] if isinstance(y, tuple) else y
        return out

    @torch.no_grad()
    def run_module(self, fn, x: torch.Tensor, out_dim: int | None = None) -> torch.Tensor:
        outs = [fn(x[i:i + self.batch]) for i in range(0, len(x), self.batch)]
        return torch.cat(outs)


INPUT_OF = {"attn_in": "q_proj", "o_in": "o_proj", "mlp_in": "gate_proj", "down_in": "down_proj"}
INPUT_KEY = {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in", "o_proj": "o_in",
             "gate_proj": "mlp_in", "up_proj": "mlp_in", "down_proj": "down_in"}


class InputStats:
    """Forward hooks on the four distinct projection inputs of a block.

    gram=True    G = sum_t x_t x_t^T (FP32)  -> output errors tr(dW G dW^T); diag(G) = squared column norms
    sqnorm=True  sum_t x_t^2 per input feature (FP32) -> Wanda ||X_j||_2^2
    absmean=True sum_t |x_t| per feature -> AWQ activation scale
    raw=True     keep the inputs themselves (FP16), for AWQ's scale search
    """

    def __init__(self, layer, gram=False, sqnorm=False, absmean=False, raw=False):
        self.gram, self.sqnorm, self.absmean, self.raw = {}, {}, {}, {}
        self.tokens = 0
        self.handles = []
        for key, pname in INPUT_OF.items():
            mod = proj(layer, pname)
            self.handles.append(mod.register_forward_hook(self._hook(key, gram, sqnorm, absmean, raw)))

    def _hook(self, key, gram, sqnorm, absmean, raw):
        def fn(mod, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1])
            if key == "attn_in":
                self.tokens += x.shape[0]
            if gram:
                xf = x.float()
                g = xf.T @ xf
                self.gram[key] = self.gram[key] + g if key in self.gram else g
            if sqnorm:
                s = x.float().pow(2).sum(0)
                self.sqnorm[key] = self.sqnorm[key] + s if key in self.sqnorm else s
            if absmean:
                s = x.float().abs().sum(0)
                self.absmean[key] = self.absmean[key] + s if key in self.absmean else s
            if raw:
                self.raw.setdefault(key, []).append(inp[0].detach().clone())
        return fn

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []
        self.raw = {k: torch.cat(v) for k, v in self.raw.items()}
        if self.absmean:
            self.absmean = {k: v / self.tokens for k, v in self.absmean.items()}
        return self
