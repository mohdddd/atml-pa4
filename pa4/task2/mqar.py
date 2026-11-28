"""Part B: MQAR data (supplied generator / frozen files), the 2-block Transformer, training and evaluation.

Data
  * frozen test (9,216 = 1,024 per (K, regime)) and development (2,304 = 256 per cell) files are read from the course
    data repository with our own JSONL reader;
  * training examples come from the supplied generator `scripts/generate_mqar.py --split train`, run as a separate
    isolated process (`python -s -E`, cwd /tmp); stream for (K, regime, seed) = indices
    [(seed - 6304) * N, (seed - 6303) * N), N = 144,000 = 32 x 4,500 (one fresh example per sequence slot, no reuse).
Model (identical for every mechanism; only the attention operator changes)
  learned token embedding (256 x 128) x sqrt(128) + fixed sinusoidal positions -> 2 pre-LN blocks
  [x + Attn(LN(x)); x + MLP(LN(x)), MLP 128-512-128 GELU] -> final LN -> linear head to the 64 value classes.
  Loss: cross-entropy at the K marked query positions only (label = value ID - 128), mean over supervised queries.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pa4.common.paths import DATA_REPO
from pa4.task2 import mqar_ops as ops

VALUE_BASE = 128
REGIMES = ("near", "far", "mixed")
KS = (4, 8, 16)


# ============================================================================= data
def _records(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def to_arrays(rows: list[dict]) -> dict:
    K = rows[0]["K"]
    assert all(r["K"] == K for r in rows)
    return {
        "ids": np.array([r["id"] for r in rows]),
        "tokens": np.array([r["tokens"] for r in rows], dtype=np.int16),
        "qpos": np.array([r["query_positions"] for r in rows], dtype=np.int16),
        "ans": np.array([r["answer_ids"] for r in rows], dtype=np.int16),
        "src": np.array([r["source_positions"] for r in rows], dtype=np.int16),
        "dist": np.array([r["distances"] for r in rows], dtype=np.int16),
        "K": K,
    }


def frozen_cells(split: str, per_cell: int | None = None) -> dict:
    """{(K, regime): arrays} from data/mqar/mqar_<split>.jsonl.gz (split in {'test', 'development'}), file order."""
    path = Path(DATA_REPO) / "data" / "mqar" / f"mqar_{split}.jsonl.gz"
    cells: dict = {}
    for r in _records(path):
        key = (r["K"], r["regime"])
        if per_cell is not None and len(cells.get(key, [])) >= per_cell:
            continue
        cells.setdefault(key, []).append(r)
    return {k: to_arrays(v) for k, v in sorted(cells.items())}


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def generate_stream(K: int, regime: str, start: int, count: int, cache_dir: Path, n_proc: int = 4) -> dict:
    """Run the supplied generator (isolated subprocesses, in parallel chunks) and cache the arrays (.npz)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"train_K{K}_{regime}_{start}_{count}.npz"
    if out.exists():
        return dict(np.load(out, allow_pickle=False))
    import fcntl

    with open(str(out) + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if out.exists():
            return dict(np.load(out, allow_pickle=False))
        script = Path(DATA_REPO) / "scripts" / "generate_mqar.py"
        n_proc = max(1, min(n_proc, count // 1000 or 1))
        bounds = np.linspace(0, count, n_proc + 1).astype(int)
        procs, parts = [], []
        for a, b in zip(bounds[:-1], bounds[1:]):
            p = cache_dir / f"tmp_K{K}_{regime}_{start + a}_{b - a}.jsonl.gz"
            if p.exists():
                p.unlink()
            parts.append(p)
            procs.append(subprocess.Popen([sys.executable, "-s", "-E", str(script), "--split", "train", "--k", str(K),
                                           "--regime", regime, "--count", str(b - a), "--start-index", str(start + a),
                                           "--output", str(p)], cwd="/tmp", stdout=subprocess.DEVNULL,
                                          stderr=subprocess.PIPE))
        for pr in procs:
            _, err = pr.communicate()
            if pr.returncode != 0:
                raise RuntimeError(f"generator failed: {err.decode()[-500:]}")
        rows = [r for p in parts for r in _records(p)]
        for p in parts:
            p.unlink()
        assert len(rows) == count and rows[0]["id"].endswith(f"{start:05d}")
        arr = to_arrays(rows)
        arr.pop("ids")
        arr["first_id"] = np.array(rows[0]["id"])
        arr["last_id"] = np.array(rows[-1]["id"])
        validate_arrays(arr, regime)
        np.savez(out, **arr)
        return arr


def validate_arrays(a: dict, regime: str) -> None:
    """Our own re-check of the generator's invariants on a batch of arrays."""
    tok, q, s, y, d, K = a["tokens"].astype(int), a["qpos"].astype(int), a["src"].astype(int), a["ans"].astype(int), a["dist"].astype(int), int(a["K"])
    n = tok.shape[0]
    r = np.arange(n)[:, None]
    assert tok.shape[1] == 256 and q.shape[1] == K
    assert ((tok[r, q] == tok[r, s]) & (tok[r, s + 1] == y) & (q - s == d)).all()
    assert ((tok[:, : 2 * K : 2] >= 64) & (tok[:, : 2 * K : 2] < 128)).all() and ((tok[:, 1 : 2 * K : 2] >= 128) & (tok[:, 1 : 2 * K : 2] < 192)).all()
    filler = np.ones_like(tok, dtype=bool)
    filler[:, : 2 * K] = False
    filler[r, q] = False
    assert ((tok[filler] >= 2) & (tok[filler] < 64)).all(), "filler outside 2..63 (answer value in filler?)"
    assert all(len(set(row)) == K for row in q)
    if regime == "near":
        assert ((d >= 1) & (d < 64)).all()
    elif regime == "far":
        assert ((d >= 128) & (d <= 250)).all()
    else:
        assert ((d >= 1) & (d <= 250)).all()


def batch_tensors(a: dict, idx, device):
    tok = torch.as_tensor(a["tokens"][idx].astype(np.int64), device=device)
    q = torch.as_tensor(a["qpos"][idx].astype(np.int64), device=device)
    y = torch.as_tensor(a["ans"][idx].astype(np.int64) - VALUE_BASE, device=device)
    return tok, q, y


# ============================================================================= model
def sinusoidal(T: int, d: int, device=None) -> torch.Tensor:
    pos = torch.arange(T, device=device, dtype=torch.float32)[:, None]
    i = torch.arange(0, d, 2, device=device, dtype=torch.float32)
    ang = pos / torch.pow(10000.0, i / d)
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(ang), torch.cos(ang)
    return pe


class Attention(nn.Module):
    def __init__(self, mech: str, d_model: int, n_heads: int, cfg_b: dict, bias: bool):
        super().__init__()
        self.mech, self.h, self.dh = mech, n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.o = nn.Linear(d_model, d_model, bias=bias)
        self.W = cfg_b["window"]
        self.offsets = ops.offsets_from(cfg_b["dilated_offsets"])
        self.eps = cfg_b["linear_eps"]
        if mech == "delta":
            self.beta = nn.Linear(d_model, n_heads, bias=True)
        self.test_mask = None  # evaluation-only override for dense models: ("window", W) or ("topk", k)
        self._mask_cache = {}

    def _mask(self, kind, T, device):
        key = (kind, T, str(device))
        if key not in self._mask_cache:
            if kind == "window":
                self._mask_cache[key] = ops.window_mask(T, self.W, device)
            elif kind == "local_dilated":
                self._mask_cache[key] = ops.local_dilated_mask(T, self.W, self.offsets, self.h, device)
            elif kind.startswith("testwin"):
                self._mask_cache[key] = ops.window_mask(T, int(kind[7:]), device)
        return self._mask_cache[key]

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        m = self.mech
        if m == "dense" and self.test_mask is not None:
            kind, n = self.test_mask
            y = (ops.masked_sdpa(q, k, v, self._mask(f"testwin{n}", T, x.device)) if kind == "window"
                 else ops.topk_attention(q, k, v, n))
        elif m == "dense":
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif m == "sliding":
            y = ops.masked_sdpa(q, k, v, self._mask("window", T, x.device))
        elif m == "local_dilated":
            y = ops.masked_sdpa(q, k, v, self._mask("local_dilated", T, x.device))
        elif m == "linear":
            y = ops.linear_chunked(q, k, v, self.eps)
        elif m == "delta":
            beta = torch.sigmoid(self.beta(x)).transpose(1, 2)  # (B, H, T)
            y = ops.delta_parallel(q, k, v, beta)
        else:
            raise ValueError(m)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, mech, cfg_b):
        super().__init__()
        mc = cfg_b["model"]
        d = mc["d_model"]
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(mech, d, mc["n_heads"], cfg_b, mc["bias"])
        self.mlp = nn.Sequential(nn.Linear(d, mc["mlp_mult"] * d, bias=mc["bias"]), nn.GELU(),
                                 nn.Linear(mc["mlp_mult"] * d, d, bias=mc["bias"]))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class MQARModel(nn.Module):
    def __init__(self, mech: str, cfg_b: dict):
        super().__init__()
        mc = cfg_b["model"]
        self.mech = mech
        self.emb = nn.Embedding(cfg_b["vocab"], mc["d_model"])
        self.blocks = nn.ModuleList([Block(mech, cfg_b) for _ in range(mc["n_layers"])])
        self.ln_f = nn.LayerNorm(mc["d_model"])
        self.head = nn.Linear(mc["d_model"], cfg_b["n_values"])
        self.register_buffer("pe", sinusoidal(cfg_b["T"], mc["d_model"]), persistent=False)
        self.emb_scale = math.sqrt(mc["d_model"]) if mc.get("emb_scale", "sqrt_d") == "sqrt_d" else 1.0
        self.apply(self._init)

    @staticmethod
    def _init(m):  # GPT-2 style: N(0, 0.02) weights, zero biases, unit LayerNorm
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def set_test_mask(self, spec):
        for b in self.blocks:
            b.attn.test_mask = spec

    def forward(self, tok, qpos):
        T = tok.shape[1]
        pe = self.pe if self.pe.shape[0] == T else sinusoidal(T, self.pe.shape[1], tok.device)
        x = self.emb(tok) * self.emb_scale + pe[None]  # Vaswani et al.: embeddings x sqrt(d_model) + sinusoids
        for b in self.blocks:
            x = b(x)
        x = self.ln_f(x)
        xq = torch.gather(x, 1, qpos[..., None].expand(-1, -1, x.shape[-1]))  # (B, K, D) at the query positions
        return self.head(xq)  # (B, K, 64)


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================================= training
def lr_at(u: int, tc: dict) -> float:
    """LR for optimizer update u = 1..updates: linear warm-up to peak over `warmup`, then linear to final_lr_frac."""
    peak, w, n, f = tc["lr"], tc["warmup"], tc["updates"], tc["final_lr_frac"]
    if u <= w:
        return peak * u / w
    return peak * (1.0 - (1.0 - f) * (u - w) / max(1, n - w))


@torch.no_grad()
def evaluate(model, cells: dict, device, batch: int = 256, per_query: bool = False):
    """Accuracy and loss per (K, regime) cell; optional per-query records (distance kept from the data)."""
    model.eval()
    summ, rows = {}, []
    for (K, reg), a in cells.items():
        n = a["tokens"].shape[0]
        correct, loss_sum, nq = 0, 0.0, 0
        for s in range(0, n, batch):
            idx = np.arange(s, min(n, s + batch))
            tok, q, y = batch_tensors(a, idx, device)
            logits = model(tok, q)
            loss_sum += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum"))
            pred = logits.argmax(-1)
            ok = pred == y
            correct += int(ok.sum())
            nq += ok.numel()
            if per_query:
                okc, pc = ok.cpu().numpy(), pred.cpu().numpy()
                for bi, i in enumerate(idx):
                    for j in range(K):
                        rows.append((K, reg, int(i), j, int(a["qpos"][i, j]), int(a["src"][i, j]), int(a["dist"][i, j]),
                                     int(a["ans"][i, j]), int(pc[bi, j]) + VALUE_BASE, bool(okc[bi, j])))
        summ[f"K{K}_{reg}"] = {"K": K, "regime": reg, "acc": correct / nq, "loss": loss_sum / nq, "n_queries": nq,
                               "n_sequences": n}
    model.train()
    return summ, rows


PER_QUERY_COLS = ["K", "regime", "seq", "query", "query_pos", "source_pos", "distance", "answer_id", "pred_id", "correct"]


def curriculum_near_fraction(u: int, cur: dict, updates: int) -> float:
    """B3 curriculum: 1 until near_until, linear to 0 at ramp_end, 0 afterwards (scaled to `updates` / 4500)."""
    sc = updates / 4500.0
    a, b = cur["near_until"] * sc, cur["ramp_end"] * sc
    if u <= a:
        return 1.0
    if u >= b:
        return 0.0
    return 1.0 - (u - a) / (b - a)


def train_run(name: str, mech: str, K: int, regime: str, seed: int, cfg: dict, device, stream: dict,
              dev_cells: dict, log_cb=None, deadline: float | None = None) -> tuple:
    """Trains one model. Returns (model, curve rows, resources).
    regime 'curriculum': stream = {'near': arrays, 'mixed': arrays}; batch u holds round(B f(u)) near examples
    (consumed in order from the near stream) and the rest from the mixed stream (consumed in order)."""
    b, tc = cfg["part_b"], cfg["part_b"]["train"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MQARModel(mech, b).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], betas=tuple(tc["betas"]), eps=tc["eps"],
                            weight_decay=tc["weight_decay"])
    curve, acc_buf, loss_buf, gn_buf, step_ms = [], [], [], [], []
    cur = regime == "curriculum"
    if cur:
        cnt = {"near": 0, "mixed": 0}
        n_near_total = 0
    else:
        assert stream["tokens"].shape[0] >= tc["updates"] * tc["batch"], "training stream too short"
    t_train = time.perf_counter()
    eval_s = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for u in range(1, tc["updates"] + 1):
        if device.type == "cuda" and u % 50 == 0:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for g in opt.param_groups:
            g["lr"] = lr_at(u, tc)
        if cur:
            nn_ = int(round(tc["batch"] * curriculum_near_fraction(u, b["b3"]["curriculum"], tc["updates"])))
            parts = []
            for src, k_ in (("near", nn_), ("mixed", tc["batch"] - nn_)):
                if k_:
                    parts.append(batch_tensors(stream[src], np.arange(cnt[src], cnt[src] + k_), device))
                    cnt[src] += k_
            tok, q, y = (torch.cat([p_[i] for p_ in parts]) for i in range(3))
            n_near_total += nn_
        else:
            idx = np.arange((u - 1) * tc["batch"], u * tc["batch"])
            tok, q, y = batch_tensors(stream, idx, device)
        logits = model(tok, q)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["clip"])
        opt.step()
        loss_buf.append(loss.detach())
        acc_buf.append((logits.argmax(-1) == y).float().mean().detach())
        gn_buf.append(gn.detach())
        if u % 10 == 0:
            curve.append({"kind": "train", "update": u, "lr": lr_at(u, tc),
                          **({"near_fraction": curriculum_near_fraction(u, b["b3"]["curriculum"], tc["updates"])} if cur else {}),
                          "loss": float(torch.stack(loss_buf).mean()), "acc": float(torch.stack(acc_buf).mean()),
                          "grad_norm": float(torch.stack(gn_buf).mean()), "loss_finite": bool(torch.isfinite(torch.stack(loss_buf)).all())})
            loss_buf, acc_buf, gn_buf = [], [], []
        if device.type == "cuda" and u % 50 == 0:
            torch.cuda.synchronize(device)
            step_ms.append((time.perf_counter() - t0) * 1e3)
        if u in tc["eval_updates"]:
            te = time.perf_counter()
            summ, _ = evaluate(model, dev_cells, device, b["eval"]["batch"])
            eval_s += time.perf_counter() - te
            row = {"kind": "dev", "update": u, **{f"{k}_acc": v["acc"] for k, v in summ.items()},
                   **{f"{k}_loss": v["loss"] for k, v in summ.items()}}
            curve.append(row)
            if log_cb:
                last = [c for c in curve if c["kind"] == "train"]
                log_cb(f"{name} seed {seed} u={u} loss {last[-1]['loss'] if last else float('nan'):.3f} "
                       f"dev K{K} near/far/mixed {summ[f'K{K}_near']['acc']:.3f}/{summ[f'K{K}_far']['acc']:.3f}/{summ[f'K{K}_mixed']['acc']:.3f}")
        if deadline and time.time() > deadline:
            raise TimeoutError("deadline reached during training")
    train_s = time.perf_counter() - t_train - eval_s
    res = {"train_seconds": train_s, "dev_eval_seconds": eval_s, "updates": tc["updates"],
           "ms_per_update_mean": 1e3 * train_s / tc["updates"],
           "ms_per_update_sampled_median": float(np.median(step_ms)) if step_ms else None,
           "trainable_params": n_params(model)}
    if cur:
        res["curriculum_examples"] = {"near": cnt["near"], "mixed": cnt["mixed"]}
    if device.type == "cuda":
        res["peak_allocated_gb"] = torch.cuda.max_memory_allocated(device) / 2**30
        res["peak_reserved_gb"] = torch.cuda.max_memory_reserved(device) / 2**30
    return model, curve, res
