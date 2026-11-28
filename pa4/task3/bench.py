"""Steps 2 and 6: speculative vs target-only timing on the held-out prompts, isolated decode-cost microbenchmarks.

Protocol (every timed call): batch 1, the models already warm (per condition, `warmup_prompts` training prompts run
untimed first; first-call times recorded as warm setup), CUDA-synchronised timers around every part (see specdec):
  speculative : prefill | per round: draft proposal, target verification, acceptance/residual sampling, cache
                rollback/advance | host overhead = total - prefill - sum(parts)
  target-only : prefill | per step: target forward, sampling
Each (prompt, draft, gamma) speculative run has its own adjacent target-only run with the same seed; condition order
is rotated by prompt index (reversed in repetition 1) and the spec / target-only order alternates. Peak allocated
memory is measured per call (reset before) together with the static allocation of the loaded weights.
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from pa4.common.runlog import read_jsonl
from pa4.task3 import data as D
from pa4.task3 import models as M
from pa4.task3 import specdec as sd


def log(*a):
    print(time.strftime("%H:%M:%S"), "[bench]", *a, flush=True)


def weight_bytes(m) -> int:
    seen, n = set(), 0
    for p in m.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            n += p.numel() * p.element_size()
    return n


def _mem_reset(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        return torch.cuda.memory_allocated(dev)
    return 0


def _mem_peak(dev):
    return torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else 0


# ============================================================================= microbenchmark
def synthetic_ids(tok, train: list, L: int) -> list[int]:
    ids: list[int] = []
    k = 0
    while len(ids) < L:
        ids += tok.encode(train[k % len(train)]["text"] + "\n")
        k += 1
    return ids[:L]


@torch.inference_mode()
def microbench(cfg, models: dict, tok, train: list, dev) -> list[dict]:
    """Per model and prompt length L: prefill(L), single-token decode step after L, and a k-token verification pass
    (k = 1..5, then crop back) — medians over reps x steps."""
    mc = cfg["bench"]["micro"]
    tm = sd.Timers(dev)
    rows = []
    for name, m in models.items():
        R = sd.HFRunner(m, dev)
        a = tm.now()
        R.reset()
        R.feed(synthetic_ids(tok, train, 32), keep=1)  # first call of this model in the benchmark (warm setup)
        first = tm.now() - a
        for L in mc["prompt_lengths"]:
            ids = synthetic_ids(tok, train, L)
            pre, step, ver = [], [], {k: [] for k in mc["verify_tokens"]}
            for rep in range(mc["reps"] + 1):  # rep 0 = warm-up, discarded
                R.reset()
                a = tm.now()
                R.feed(ids, keep=1)
                b = tm.now()
                if rep:
                    pre.append(b - a)
                for s in range(mc["steps"]):
                    a = tm.now()
                    R.feed([ids[s % L]], keep=1)
                    b = tm.now()
                    if rep:
                        step.append(b - a)
                base = R.length
                for k in mc["verify_tokens"]:
                    a = tm.now()
                    R.feed(ids[:k], keep=k)
                    b = tm.now()
                    R.crop(base)
                    if rep:
                        ver[k].append(b - a)
            rows.append({"model": name, "prompt_len": L, "prefill_s": statistics.median(pre),
                         "decode_step_s": statistics.median(step), "first_call_s": first,
                         **{f"verify_{k}_s": statistics.median(v) for k, v in ver.items()},
                         "reps": mc["reps"], "steps": mc["steps"]})
            log(f"micro {name} L={L}: prefill {rows[-1]['prefill_s'] * 1e3:.1f} ms, step {rows[-1]['decode_step_s'] * 1e3:.1f} ms")
    return rows


# ============================================================================= paired benchmark
def _run_pair(kind_first: str, T, Dr, prompt, max_new, gamma, seed, eos, dev, ignore_eos, rows: dict, tok=None):
    for kind in ([kind_first, "target_only" if kind_first == "spec" else "spec"]):
        static = _mem_reset(dev)
        tm = sd.Timers(dev)
        rng = np.random.Generator(np.random.PCG64(seed))
        if kind == "spec":
            r = sd.speculative(T, Dr, prompt, max_new, gamma, rng, eos, tm, ignore_eos=ignore_eos)
        else:
            r = sd.target_only(T, prompt, max_new, rng, eos, tm, ignore_eos=ignore_eos)
        s = r.summary()
        t = r.timings
        parts = ["draft_proposal", "target_verification", "acceptance_sampling", "cache_rollback"] if kind == "spec" else ["target_step", "sampling"]
        s.update({f"t_{k}": t.get(k, 0.0) for k in parts})
        s.update(t_prefill=t["prefill"], t_total=t["total"], t_host=t["total"] - t["prefill"] - sum(t.get(k, 0.0) for k in parts),
                 tokens_per_s=s["n_tokens"] / t["total"], decode_tokens_per_s=s["n_tokens"] / max(t["total"] - t["prefill"], 1e-9),
                 peak_alloc_bytes=_mem_peak(dev), static_alloc_bytes=static, tokens=r.tokens,
                 full_rounds=[x["g"] == gamma for x in r.rounds].count(True) if kind == "spec" else None)
        if kind == "spec":
            s["round_kinds"] = [x["kind"][0] for x in r.rounds]
            s["round_accepted"] = [x["accepted"] for x in r.rounds]
            s["round_g"] = [x["g"] for x in r.rounds]
        if tok is not None:
            s["text"] = tok.decode(r.tokens, skip_special_tokens=False)
        rows[kind] = s
        rows[f"{kind}_order"] = 0 if kind == kind_first else 1


def run_benchmark(cfg, name: str, conditions: list, target, tok, prompts: list, rep: int, max_new: int, dev, out: Path,
                  train: list, ignore_eos: bool = False, deadline: float = float("inf"), guard_s: float = 900) -> str:
    """conditions: list of (draft_name, draft_model, gamma). Appends one row per (prompt, condition) to `out`."""
    eos = M.eos_ids(tok, cfg)
    T = sd.HFRunner(target, dev)
    runners = {dn: sd.HFRunner(dm, dev) for dn, dm, _ in conditions}
    done = {(r["prompt_id"], r["draft"], r["gamma"]) for r in read_jsonl(out)} if out.exists() else set()
    wb = {"target": weight_bytes(target), **{dn: weight_bytes(dm) for dn, dm, _ in conditions}}
    # warm-up (untimed for the report; durations recorded)
    warm = []
    for dn, dm, g in conditions:
        for k in range(cfg["bench"]["warmup_prompts"]):
            wp = D.chat_ids(tok, train[k]["text"])
            tm = sd.Timers(dev)
            a = tm.now()
            sd.speculative(T, runners[dn], wp, max_new, g, np.random.Generator(np.random.PCG64(k)), eos)
            b = tm.now()
            sd.target_only(T, wp, max_new, np.random.Generator(np.random.PCG64(k)), eos)
            c = tm.now()
            warm.append({"draft": dn, "gamma": g, "k": k, "spec_s": b - a, "target_only_s": c - b})
    (out.parent / f"{out.stem}_warmup.json").write_text(json.dumps({"warmup": warm, "weight_bytes": wb}, indent=1))
    C = len(conditions)
    for pi, p in enumerate(prompts):
        if time.time() > deadline - guard_s:
            log(f"{name}: deadline guard")
            return "preempted"
        s0 = pi % C
        order = conditions[s0:] + conditions[:s0]
        if rep % 2 == 1:
            order = order[::-1]
        prompt = D.chat_ids(tok, p["text"])
        seed = 6304 + 1000 * rep + p["j"]
        new_rows = []
        for ci, (dn, dm, g) in enumerate(order):
            if (p["id"], dn, g) in done:
                continue
            first = "spec" if (pi + ci + rep) % 2 == 0 else "target_only"
            rows = {}
            _run_pair(first, T, runners[dn], prompt, max_new, g, seed, eos, dev, ignore_eos, rows, tok)
            new_rows.append({"bench": name, "rep": rep, "prompt_id": p["id"], "j": p["j"], "domain": p["domain"],
                             "draft": dn, "gamma": g, "seed": seed, "order_index": ci, "first": first, "prompt_len": len(prompt),
                             "max_new": max_new, "ignore_eos": ignore_eos, "weight_bytes_target": wb["target"],
                             "weight_bytes_draft": wb[dn], "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
                             **rows})
        with open(out, "a") as f:
            for r in new_rows:
                f.write(json.dumps(r) + "\n")
        if new_rows and pi % 10 == 0:
            r = new_rows[0]
            log(f"{name} rep{rep} {pi + 1}/{len(prompts)} {p['id']} {r['draft']} g{r['gamma']}: "
                f"spec {r['spec']['tokens_per_s']:.1f} tok/s vs target {r['target_only']['tokens_per_s']:.1f} tok/s")
    return "done"
