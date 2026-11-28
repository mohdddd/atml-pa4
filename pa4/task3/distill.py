"""Steps 3-4: off-policy and on-policy distillation of the 0.5B student (LoRA) against the frozen 1.5B teacher.

Objective (both methods): forward KL(p_T(.|h) || q_phi(.|h)) over the full common vocabulary for every supervised
response prefix h, summed over the prefixes of an optimizer update and divided by that update's supervised tokens.
The sampled token is never used as a hard label.

Budget: 40,000 teacher-scored response tokens per run (30,000 math + 10,000 short form), exactly 256 per optimizer
update (156 updates of 256 + 1 of 64). Microbatch 1 (one presentation per forward/backward); a response that crosses an
update boundary is split and its remainder re-forwarded with the updated student. If a category quota ends mid-
response only the permitted prefix is scored (quota_truncated).

Prefix sources:
  off_policy: a frozen pool of one teacher response per training prompt (T = 1, caps 192 / 32), prepared first and
              counted in the cost; when the schedule re-presents a prompt, its pool response is reused.
  on_policy : a fresh response from the current student checkpoint (no gradient through generation) for every
              presentation, scored by the teacher.
Both methods use the same Schedule (data.Schedule) at a given seed and the same LoRA initialisation (seed).
Precision: FP16 frozen backbones, FP32 LoRA parameters and AdamW states, FP16 autocast, dynamic GradScaler (unscale
before clipping to global norm 1.0). Skipped (overflowed) updates are recorded.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from pa4.common.runlog import read_jsonl, write_json, write_jsonl
from pa4.task3 import data as D
from pa4.task3 import models as M
from pa4.task3 import specdec as sd


def log(*a):
    print(time.strftime("%H:%M:%S"), "[distill]", *a, flush=True)


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


# ============================================================================= teacher pool (off-policy)
def build_pool(cfg, teacher, tok, train: list, seed: int, dev, out: Path) -> dict:
    """One T=1 teacher response per training prompt (rollout seed = seed*100000 + prompt index). Resumable per batch."""
    eos = M.eos_ids(tok, cfg)
    caps = cfg["distill"]["caps"]
    have = {r["source_id"]: r for r in read_jsonl(out)} if out.exists() else {}
    t0 = time.time()
    secs = 0.0
    for cat in ("math", "short"):
        items = [p for p in train if p["cat"] == cat and p["id"] not in have]
        bs = cfg["distill"]["pool_batch"][cat]
        for b in range(0, len(items), bs):
            chunk = items[b:b + bs]
            _sync(dev)
            a = time.time()
            res = sd.batch_sample(teacher, [D.chat_ids(tok, p["text"]) for p in chunk], [seed * 100000 + p["i"] for p in chunk],
                                  caps[cat], eos, tok.pad_token_id or tok.eos_token_id, dev)
            _sync(dev)
            dt = time.time() - a
            secs += dt
            rows = [{"source_id": p["id"], "cat": cat, "i": p["i"], "rollout_seed": seed * 100000 + p["i"],
                     "response_ids": r["tokens"], "finish": r["finish"], "len": len(r["tokens"]),
                     "batch_seconds": dt, "batch_size": len(chunk)} for p, r in zip(chunk, res)]
            with open(out, "a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
                    have[r["source_id"]] = r
            log(f"pool s{seed} {cat} {b + len(chunk)}/{len(items)} ({dt:.1f}s)")
    return {"pool": have, "teacher_generation_seconds_this_session": secs, "wall": time.time() - t0}


# ============================================================================= scoring
@torch.inference_mode()
def teacher_logp(teacher, prompt: list[int], resp: list[int], n: int, dev) -> torch.Tensor:
    """log p_T(. | prompt, resp[:t]) for t = 0..n-1 (fp32, [n, V]); one forward over prompt + resp[:n-1]."""
    x = torch.tensor([prompt + resp[:n - 1]], device=dev)
    lg = teacher(input_ids=x, logits_to_keep=n).logits[0]
    return torch.log_softmax(lg.float(), -1)


def kl_sum(student, prompt: list[int], resp: list[int], start: int, end: int, lpT: torch.Tensor, dev) -> torch.Tensor:
    """sum_{t=start}^{end-1} KL(p_T(.|h_t) || q(.|h_t)) with gradients (autocast fp16 forward)."""
    x = torch.tensor([prompt + resp[:end - 1]], device=dev)
    with torch.autocast("cuda" if dev.type == "cuda" else "cpu", dtype=torch.float16, enabled=dev.type == "cuda"):
        lg = student(input_ids=x, logits_to_keep=end - start).logits[0]
    lq = torch.log_softmax(lg.float(), -1)
    lp = lpT[start:end]
    return (lp.exp() * (lp - lq)).sum()


# ============================================================================= training run
def update_size(cfg, upd: int) -> int:
    tot = sum(cfg["distill"]["quota"].values())
    return min(cfg["distill"]["tokens_per_update"], tot - cfg["distill"]["tokens_per_update"] * upd)


def n_updates(cfg) -> int:
    tot, k = sum(cfg["distill"]["quota"].values()), cfg["distill"]["tokens_per_update"]
    return -(-tot // k)


class Recovery:
    def __init__(self, run: str, local: Path):
        self.run, self.local = run, local
        self.local.mkdir(parents=True, exist_ok=True)

    def save(self, state: dict, upd: int):
        p = self.local / "state.pt"
        torch.save(state, p.with_suffix(".tmp"))
        os.replace(p.with_suffix(".tmp"), p)
        try:
            from pa4.common import hub

            name = f"atml-pa4-rec-t3-{self.run}".replace("_", "-")
            hub.upload(p, f"u{upd:04d}/state.pt", name=name, message=f"recovery {self.run} u{upd}")
            hub.prune_recovery(name, f"u{upd:04d}")
        except Exception as e:  # never kill training
            log("hub recovery upload failed (harmless):", e)

    def load(self) -> dict | None:
        p = self.local / "state.pt"
        if not p.exists():
            try:
                from pa4.common import hub

                name = f"atml-pa4-rec-t3-{self.run}".replace("_", "-")
                files = sorted(f for f in hub.list_files(name) if f.endswith("state.pt"))
                if files:
                    got = hub.download(files[-1], self.local / "_dl", name=name)
                    if got:
                        os.replace(got, p)
            except Exception as e:
                log("hub recovery lookup failed:", e)
        return torch.load(p, weights_only=False) if p.exists() else None


def _truncate_jsonl(path: Path, n: int):
    if not path.exists():
        return
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[:n]))


def train_run(cfg, method: str, seed: int, teacher, tok, train: list, dev, out: Path, scratch: Path,
              deadline: float = float("inf"), guard_s: float = 900, _stop_after: int | None = None) -> dict:
    """Returns the resources dict. Writes out/{train_log.jsonl, presentations.jsonl, resources.json, adapter.pt}."""
    run = f"{'off' if method == 'off_policy' else 'on'}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    eos = M.eos_ids(tok, cfg)
    caps, quota = cfg["distill"]["caps"], cfg["distill"]["quota"]
    oc = cfg["distill"]["optimizer"]
    rec = Recovery(("dry-" if cfg["is_dry_run"] or cfg["is_tiny_local"] else "") + run, scratch / "rec" / run)
    tl_path, pr_path = out / "train_log.jsonl", out / "presentations.jsonl"
    times = {k: 0.0 for k in ("teacher_generation", "student_rollout", "teacher_scoring", "student_forward_backward",
                              "optimizer_step", "recovery_checkpoint")}
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    pool = None
    pool_info = {}
    if method == "off_policy":
        pool_path = out.parent / f"pool_s{seed}.jsonl"
        sub = cfg["subset"]["train_prompts"]
        items = [p for p in train if not sub or (p["cat"] == "math" and p["i"] < sub["math"]) or
                 (p["cat"] == "short" and p["i"] - 500 < sub["short"])]
        r = build_pool(cfg, teacher, tok, items, seed, dev, pool_path)
        pool = r["pool"]
        rows = read_jsonl(pool_path)
        pool_info = {"n_responses": len(rows), "teacher_generation_seconds_total": sum(
            x["batch_seconds"] / x["batch_size"] for x in rows), "pool_file": pool_path.name,
            "pool_tokens": {c: sum(x["len"] for x in rows if x["cat"] == c) for c in ("math", "short")},
            "pool_eos_fraction": {c: float(np.mean([x["finish"] == "eos" for x in rows if x["cat"] == c])) for c in ("math", "short")}}
        times["teacher_generation"] = pool_info["teacher_generation_seconds_total"]
    student, load_s = M.make_student(cfg, dev, seed)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=oc["lr"], weight_decay=oc["weight_decay"], betas=tuple(oc["betas"]), eps=oc["eps"])
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    sched = D.Schedule(train, seed, quota, cfg["subset"]["train_prompts"])
    used = {"math": 0, "short": 0}
    upd, pres_idx, pending, acc = 0, 0, None, 0
    n_skipped, cum = 0, 0
    st = rec.load()
    if st is not None:
        M.load_adapter_into(student, st["lora"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        sched.load_state(st["sched"])
        used, upd, pres_idx, pending = st["used"], st["upd"], st["pres_idx"], st["pending"]
        n_skipped, times, cum = st["n_skipped"], st["times"], st["cum"]
        _truncate_jsonl(tl_path, st["n_log"])
        _truncate_jsonl(pr_path, st["n_pres"])
        log(f"{run}: resumed at update {upd}")
    else:
        for p in (tl_path, pr_path):
            p.unlink(missing_ok=True)
    U = n_updates(cfg)
    t_start = time.time()
    upd_stats = {"math": 0, "short": 0, "kl": 0.0, "pres": 0}

    def n_lines(p):
        return len(p.read_text().splitlines()) if p.exists() else 0

    while upd < U:
        if time.time() > deadline - guard_s or (_stop_after is not None and upd >= _stop_after):  # _stop_after: tests only
            log(f"{run}: deadline guard at update {upd}")
            return {"status": "preempted", "update": upd}
        # ---------------------------------------------------------------- next presentation
        if pending is None:
            cat = sched.next_category(used)
            assert cat is not None
            p, k = sched.next_prompt(cat)
            prompt = D.chat_ids(tok, p["text"])
            if method == "off_policy":
                pr = pool[p["id"]]
                resp, finish, rseed, pol = pr["response_ids"], pr["finish"], pr["rollout_seed"], "teacher_pool"
                roll_s = 0.0
            else:
                rseed = seed * 100000 + 20000 + pres_idx
                _sync(dev)
                a = time.perf_counter()
                with torch.autocast("cuda" if dev.type == "cuda" else "cpu", dtype=torch.float16, enabled=dev.type == "cuda"):
                    g = sd.target_only(sd.HFRunner(student, dev), prompt, caps[cat], np.random.Generator(np.random.PCG64(rseed)), eos)
                _sync(dev)
                roll_s = time.perf_counter() - a
                times["student_rollout"] += roll_s
                resp, finish, pol = g.tokens, g.finish, f"update_{upd}"
            n_allowed = min(len(resp), quota[cat] - used[cat])
            pending = {"source_id": p["id"], "cat": cat, "sched_index": k, "rollout_seed": rseed, "policy": pol,
                       "prompt": prompt, "response_ids": list(resp), "finish": finish, "n": n_allowed, "start": 0,
                       "quota_truncated": n_allowed < len(resp), "rollout_seconds": roll_s, "updates": [], "idx": pres_idx}
            pres_idx += 1
        pd_ = pending
        if "lpT" not in pd_:
            _sync(dev)
            a = time.perf_counter()
            pd_["lpT"] = teacher_logp(teacher, pd_["prompt"], pd_["response_ids"], pd_["n"], dev)
            _sync(dev)
            times["teacher_scoring"] += time.perf_counter() - a
        # ---------------------------------------------------------------- consume into the current update
        N = update_size(cfg, upd)
        take = min(pd_["n"] - pd_["start"], N - acc)
        _sync(dev)
        a = time.perf_counter()
        ks = kl_sum(student, pd_["prompt"], pd_["response_ids"], pd_["start"], pd_["start"] + take, pd_["lpT"], dev)
        scaler.scale(ks / N).backward()
        _sync(dev)
        times["student_forward_backward"] += time.perf_counter() - a
        upd_stats["kl"] += float(ks.detach())
        upd_stats[pd_["cat"]] += take
        upd_stats["pres"] += 1
        used[pd_["cat"]] += take
        acc += take
        pd_["start"] += take
        pd_["updates"].append(upd)
        if pd_["start"] >= pd_["n"]:
            row = {k: v for k, v in pd_.items() if k not in ("lpT", "prompt", "start")}
            row.update(resp_len=len(pd_["response_ids"]), n_scored=pd_["n"], prompt_len=len(pd_["prompt"]))
            with open(pr_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            pending = None
        # ---------------------------------------------------------------- optimizer update
        if acc == N:
            _sync(dev)
            a = time.perf_counter()
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(params, cfg["distill"]["grad_clip"]))
            s0 = scaler.get_scale() if scaler.is_enabled() else 1.0
            scaler.step(opt)
            scaler.update()
            s1 = scaler.get_scale() if scaler.is_enabled() else 1.0
            opt.zero_grad(set_to_none=True)
            _sync(dev)
            times["optimizer_step"] += time.perf_counter() - a
            skipped = (s1 < s0) or not np.isfinite(gn)
            n_skipped += int(skipped)
            cum += N
            row = {"update": upd, "tokens": N, "math_tokens": upd_stats["math"], "short_tokens": upd_stats["short"],
                   "presentations": upd_stats["pres"], "kl_per_token": upd_stats["kl"] / N, "lr": opt.param_groups[0]["lr"],
                   "grad_norm_preclip": gn, "scale_before": s0, "scale_after": s1, "skipped": bool(skipped),
                   "cum_tokens": cum, "cum_math": used["math"], "cum_short": used["short"],
                   "elapsed_s": time.time() - t_start, "peak_alloc_gb": torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else 0.0,
                   **{f"t_{k}": v for k, v in times.items()}}
            with open(tl_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            if upd % 10 == 0 or upd == U - 1:
                log(f"{run} u{upd + 1}/{U} kl={row['kl_per_token']:.4f} gn={gn:.3f} scale={s1:.0f} math={used['math']} short={used['short']}")
            upd += 1
            acc = 0
            upd_stats = {"math": 0, "short": 0, "kl": 0.0, "pres": 0}
            if upd % cfg["distill"]["recovery_every_updates"] == 0 and upd < U:
                a = time.perf_counter()
                pend = None if pending is None else {k: v for k, v in pending.items() if k != "lpT"}
                rec.save({"lora": M.lora_state(student), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                          "sched": sched.state(), "used": used, "upd": upd, "pres_idx": pres_idx, "pending": pend,
                          "n_skipped": n_skipped, "times": times, "cum": cum, "n_log": n_lines(tl_path),
                          "n_pres": n_lines(pr_path)}, upd)
                times["recovery_checkpoint"] += time.perf_counter() - a
    assert pending is None and used == quota, (used, quota)
    state = M.lora_state(student)
    torch.save(state, out / "adapter.pt")  # FP32 LoRA tensors (~4.3 MB); PEFT-format copy goes to the Hub at merge time
    (rec.local / "state.pt").unlink(missing_ok=True)
    pres = read_jsonl(pr_path)
    res = {"run": run, "method": method, "seed": seed, "status": "done", "updates": upd, "skipped_updates": n_skipped,
           "scored_tokens": dict(used), "presentations": len(pres),
           "quota_truncated_presentations": sum(r["quota_truncated"] for r in pres),
           "split_presentations": sum(len(set(r["updates"])) > 1 for r in pres),
           "response_lengths": {c: {"mean": float(np.mean([r["resp_len"] for r in pres if r["cat"] == c])),
                                    "eos_fraction": float(np.mean([r["finish"] == "eos" for r in pres if r["cat"] == c])),
                                    "n": sum(r["cat"] == c for r in pres)} for c in ("math", "short")},
           "seconds": dict(times), "train_loop_wall_s_this_session": time.time() - t_start, "student_load_s": load_s,
           "peak_alloc_gb": torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else None,
           "peak_reserved_gb": torch.cuda.max_memory_reserved(dev) / 2**30 if dev.type == "cuda" else None,
           "adapter_params": M.adapter_param_count(student), "student_params": M.param_counts(student),
           "pool": pool_info, "final_scale": scaler.get_scale() if scaler.is_enabled() else None}
    res["seconds"]["total_accounted"] = sum(times.values())
    write_json(out / "resources.json", res)
    del student, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res
