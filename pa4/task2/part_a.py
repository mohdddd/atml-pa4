"""Part A runner: A1 correctness/causality/edge cases, A2 tile sweep, A3 benchmark + backend table.

Outputs (results/task2/a/):
  correctness.jsonl   one row per (dtype, L, method): output / dQ / dK / dV error vs the dense FP32 reference
  tiles.jsonl         tiled forward (+backward) error across (block_q, block_k), dtypes, L incl. a non-multiple
  causality.json      max |change| of outputs at rows <= t after perturbing keys/values at positions > t
  edge_cases.json     all-masked rows and extreme-score inputs
  bench.jsonl         forward-only and forward+backward latency (reps, mean/median/std ms), peak allocated /
                      reserved memory, status (ok / oom / skipped_infeasible / unsupported: <error>)
  backends.json       dispatched SDPA backend for every (dtype, L) and which forced backends run
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from pa4.common.runlog import write_json, write_jsonl
from pa4.task2.attention import (BACKENDS, dense_attention, dense_bytes, detect_backend, sdpa_attention,
                                 tiled_attention, tiled_intermediate_elements)

DT = {"float16": torch.float16, "float32": torch.float32}


def log(*a):
    print(time.strftime("%H:%M:%S"), "[A]", *a, flush=True)


def inputs(cfg, L, dtype, device, seed_offset=0):
    a = cfg["part_a"]
    g = torch.Generator(device="cpu").manual_seed(a["input_seed"] + 1000 * seed_offset + L)
    shp = (a["B"], a["H"], L, a["d"])
    t = [torch.randn(shp, generator=g) for _ in range(4)]  # q, k, v, dO in FP32
    return [x.to(device=device, dtype=dtype) for x in t]


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _free_bytes(dev):
    if dev.type != "cuda":
        return 8 * 2**30
    torch.cuda.empty_cache()  # cached-but-unused blocks count as free for this estimate
    free, total = torch.cuda.mem_get_info(dev)
    return free


def _err(x, ref):
    x, ref = x.double(), ref.double()
    fin = bool(torch.isfinite(x).all())
    diff = (x - ref).abs()
    return {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
            "rel_fro": float(diff.norm() / ref.norm().clamp_min(1e-30)), "finite": fin}


METHODS = ["dense", "tiled_autograd", "tiled_recompute", "sdpa"]


def run_method(name, q, k, v, tile, key_padding=None, backend="default"):
    if name == "dense":
        return dense_attention(q, k, v, key_padding=key_padding)
    if name == "tiled_autograd":
        return tiled_attention(q, k, v, *tile, key_padding=key_padding, backward="autograd")
    if name == "tiled_recompute":
        return tiled_attention(q, k, v, *tile, key_padding=key_padding, backward="recompute")
    if name.startswith("sdpa"):
        return sdpa_attention(q, k, v, backend=backend)
    raise ValueError(name)


def _fwd_bwd(name, q, k, v, do, tile, backend="default"):
    qq, kk, vv = [t.detach().clone().requires_grad_() for t in (q, k, v)]
    o = run_method(name, qq, kk, vv, tile, backend=backend)
    o.backward(do)
    return o.detach(), qq.grad, kk.grad, vv.grad


def correctness(cfg, dev):
    a = cfg["part_a"]
    rows, tiles = [], []
    tile = tuple(a["bench_tile"])
    for L in a["lengths"]:
        # dense FP32 reference on the FP32 tensors; each dtype's inputs are the reference inputs rounded to dtype,
        # and the reference is recomputed on the rounded values so errors measure computation, not input rounding
        for dname in a["dtypes"]:
            q, k, v, do = inputs(cfg, L, DT[dname], dev)
            est = dense_bytes(a["B"], a["H"], L, 4)
            ref, ref_kind = None, None
            for kind in ("fwdbwd", "fwd"):  # full reference if it fits, else forward-only (outputs, no grads)
                if est[kind] >= a["reference_max_bytes_frac"] * _free_bytes(dev):
                    continue
                try:
                    if kind == "fwdbwd":
                        ref = _fwd_bwd("dense", q.float(), k.float(), v.float(), do.float(), tile)
                    else:
                        with torch.no_grad():
                            ref = (dense_attention(q.float(), k.float(), v.float()),)
                    ref_kind = kind
                    break
                except torch.cuda.OutOfMemoryError:
                    ref = None
                    torch.cuda.empty_cache()
            if ref is None:
                rows.append({"dtype": dname, "L": L, "method": "reference_fp32", "status": "skipped_infeasible",
                             "estimated_gb": est["fwd"] / 2**30})
                log(f"L={L} {dname}: FP32 dense reference infeasible (est. {est['fwd'] / 2**30:.1f} GB), no error rows")
                continue
            for m in METHODS:
                r = {"dtype": dname, "L": L, "method": m, "reference": ref_kind}
                try:
                    if ref_kind == "fwdbwd":
                        o, dq, dk, dv = _fwd_bwd(m, q, k, v, do, tile)
                        r.update(status="ok", out=_err(o, ref[0]), dq=_err(dq, ref[1]), dk=_err(dk, ref[2]), dv=_err(dv, ref[3]))
                        del dq, dk, dv
                    else:
                        if m == "dense" and dense_bytes(a["B"], a["H"], L, q.element_size())["fwd"] > 0.8 * _free_bytes(dev):
                            r["status"] = "skipped_infeasible"
                            rows.append(r)
                            continue
                        with torch.no_grad():
                            o = run_method(m, q, k, v, tile)
                        r.update(status="ok", out=_err(o, ref[0]), note="forward-only reference (backward reference infeasible)")
                    if m == "sdpa":
                        r["backend"] = detect_backend(lambda: sdpa_attention(q, k, v))
                    del o
                except torch.cuda.OutOfMemoryError:
                    r["status"] = "oom"
                    torch.cuda.empty_cache()
                except RuntimeError as e:
                    r["status"] = f"error: {str(e)[:200]}"
                rows.append(r)
            log(f"L={L} {dname} (ref {ref_kind}): " + ", ".join(
                f"{r['method']} out {r['out']['max_abs']:.2e}" + (f" dq {r['dq']['max_abs']:.2e}" if "dq" in r else "")
                for r in rows[-len(METHODS):] if r.get("status") == "ok"))
            del ref
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    # tile-size sweep (A2): several tile shapes, both dtypes, a length that is not a multiple of any tile
    for L in sorted({min(a["lengths"]), 1000 if max(a["lengths"]) >= 1024 else 100}):
        for dname in a["dtypes"]:
            q, k, v, do = inputs(cfg, L, DT[dname], dev, seed_offset=1)
            ref = _fwd_bwd("dense", q.float(), k.float(), v.float(), do.float(), tile)
            for bq, bk in a["tile_sizes"]:
                for bw in ("autograd", "recompute"):
                    qq, kk, vv = [t.detach().clone().requires_grad_() for t in (q, k, v)]
                    o = tiled_attention(qq, kk, vv, bq, bk, backward=bw)
                    o.backward(do)
                    tiles.append({"dtype": dname, "L": L, "block_q": bq, "block_k": bk, "backward": bw,
                                  "out": _err(o.detach(), ref[0]), "dq": _err(qq.grad, ref[1]),
                                  "dk": _err(kk.grad, ref[2]), "dv": _err(vv.grad, ref[3]),
                                  "max_intermediate_elements": tiled_intermediate_elements(a["B"], a["H"], bq, bk, a["d"])})
    return rows, tiles


def causality(cfg, dev):
    a = cfg["part_a"]
    out = []
    L = min(1024, max(a["lengths"]))
    t = L // 2
    for dname in a["dtypes"]:
        q, k, v, _ = inputs(cfg, L, DT[dname], dev)
        g = torch.Generator(device="cpu").manual_seed(a["input_seed"] + 7)
        k2, v2 = k.clone(), v.clone()
        k2[:, :, t + 1:] = (10 * torch.randn(k2[:, :, t + 1:].shape, generator=g)).to(k2)
        v2[:, :, t + 1:] = (10 * torch.randn(v2[:, :, t + 1:].shape, generator=g)).to(v2)
        for m in METHODS:
            with torch.no_grad():
                o1 = run_method(m, q, k, v, tuple(a["bench_tile"]))
                o2 = run_method(m, q, k2, v2, tuple(a["bench_tile"]))
            out.append({"dtype": dname, "L": L, "t": t, "method": m,
                        "max_abs_change_rows_le_t": float((o1[:, :, :t + 1] - o2[:, :, :t + 1]).abs().max()),
                        "max_abs_change_rows_gt_t": float((o1[:, :, t + 1:] - o2[:, :, t + 1:]).abs().max())})
    return out


def edge_cases(cfg, dev):
    a = cfg["part_a"]
    e = a["edge_cases"]
    L = min(1024, max(a["lengths"]))
    tile = tuple(a["bench_tile"])
    res = {"L": L, "all_masked": [], "extreme": []}
    n0 = e["masked_prefix"]
    for dname in a["dtypes"]:
        q, k, v, do = inputs(cfg, L, DT[dname], dev)
        kp = torch.ones(a["B"], L, dtype=torch.bool, device=dev)
        kp[:, :n0] = False  # keys 0..n0-1 invalid -> query rows 0..n0-1 see no key
        ref_o = dense_attention(q.double().cpu(), k.double().cpu(), v.double().cpu(), key_padding=kp.cpu()).to(dev)
        for m in ("dense", "tiled_autograd", "tiled_recompute"):
            qq, kk, vv = [t.detach().clone().requires_grad_() for t in (q, k, v)]
            o = run_method(m, qq, kk, vv, tile, key_padding=kp)
            o.backward(do)
            res["all_masked"].append({"dtype": dname, "method": m, "masked_rows": n0,
                                      "masked_rows_output_max_abs": float(o[:, :, :n0].abs().max()),
                                      "other_rows": _err(o[:, :, n0:].detach(), ref_o[:, :, n0:]),
                                      "grads_finite": bool(all(torch.isfinite(g).all() for g in (qq.grad, kk.grad, vv.grad)))})
        mask = torch.tril(torch.ones(L, L, dtype=torch.bool, device=dev))[None, None] & kp[:, None, None, :]
        for bname in ["default", *BACKENDS]:
            r = {"dtype": dname, "method": f"sdpa_{bname}_boolmask", "masked_rows": n0}
            try:
                with torch.no_grad():
                    o = sdpa_attention(q, k, v, attn_mask=mask, backend=bname)
                r.update(masked_rows_nan_fraction=float(torch.isnan(o[:, :, :n0]).float().mean()),
                         masked_rows_output_max_abs=float(torch.nan_to_num(o[:, :, :n0]).abs().max()),
                         other_rows=_err(o[:, :, n0:], ref_o[:, :, n0:]), status="ok")
            except RuntimeError as ex:
                r["status"] = f"unsupported: {str(ex).splitlines()[0][:160]}"
            res["all_masked"].append(r)
        for sc in e["extreme_scales"]:
            qs, ks = (q.float() * sc), (k.float() * sc)
            ref = dense_attention(qs.double().cpu(), ks.double().cpu(), v.double().cpu()).to(dev)
            for m in METHODS:
                r = {"dtype": dname, "scale": sc, "method": m}
                try:
                    with torch.no_grad():
                        o = run_method(m, qs.to(DT[dname]), ks.to(DT[dname]), v, tile)
                    r.update(status="ok", out=_err(o, ref), nan_fraction=float(torch.isnan(o).float().mean()))
                except RuntimeError as ex:
                    r["status"] = f"error: {str(ex)[:160]}"
                res["extreme"].append(r)
            log(f"extreme x{sc} {dname}: " + ", ".join(f"{r['method']} {r['out']['max_abs']:.2e} (finite={r['out']['finite']})"
                                                      for r in res["extreme"][-len(METHODS):] if r.get("status") == "ok"))
    return res


# ----------------------------------------------------------------------------- benchmark (A3)
BENCH = ["dense", "tiled_autograd", "tiled_recompute", "sdpa_default", "sdpa_flash", "sdpa_efficient", "sdpa_math", "sdpa_cudnn"]


def _time(fn, dev, reps, warmup):
    for _ in range(warmup):
        fn()
    _sync(dev)
    ts = []
    for _ in range(reps):
        _sync(dev)
        t0 = time.perf_counter()
        fn()
        _sync(dev)
        ts.append((time.perf_counter() - t0) * 1e3)
    return {"reps": reps, "warmup": warmup, "mean_ms": float(np.mean(ts)), "median_ms": float(np.median(ts)),
            "std_ms": float(np.std(ts)), "min_ms": float(np.min(ts)), "times_ms": ts}


def _peak(fn, dev):
    if dev.type != "cuda":
        fn()
        return {}
    _sync(dev)
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    fn()
    _sync(dev)
    return {"peak_allocated_gb": torch.cuda.max_memory_allocated(dev) / 2**30,
            "peak_reserved_gb": torch.cuda.max_memory_reserved(dev) / 2**30,
            "peak_allocated_above_inputs_gb": (torch.cuda.max_memory_allocated(dev) - base) / 2**30,
            "inputs_gb": base / 2**30}


def benchmark(cfg, dev, deadline=None):
    a = cfg["part_a"]
    tile = tuple(a["bench_tile"])
    rows, backends = [], []
    for dname in a["dtypes"]:
        for L in a["lengths"]:
            q, k, v, do = inputs(cfg, L, DT[dname], dev)
            bk = {"dtype": dname, "L": L, "dispatched": detect_backend(lambda: sdpa_attention(q, k, v))}
            for m in BENCH:
                if deadline and time.time() > deadline:
                    log("deadline reached in benchmark")
                    return rows, backends
                backend = m.split("_", 1)[1] if m.startswith("sdpa") else "default"
                base = "sdpa" if m.startswith("sdpa") else m
                if m.startswith("sdpa_") and backend != "default" and backend not in BACKENDS:
                    rows.append({"dtype": dname, "L": L, "method": m, "status": "unsupported: backend not in this torch"})
                    continue
                r = {"dtype": dname, "L": L, "method": m, "tile": list(tile) if m.startswith("tiled") else None}
                est = dense_bytes(a["B"], a["H"], L, q.element_size())
                infeasible_dense = (m in ("dense", "sdpa_math") and est["fwd"] > 0.9 * _free_bytes(dev))
                if infeasible_dense:
                    r.update(status="skipped_infeasible", estimated_fwd_gb=est["fwd"] / 2**30)
                    rows.append(r)
                    continue
                q1, k1, v1 = [t.detach().clone().requires_grad_() for t in (q, k, v)]

                def fwd():
                    with torch.no_grad():
                        return run_method(base, q, k, v, tile, backend=backend)

                def fwdbwd():
                    o = run_method(base, q1, k1, v1, tile, backend=backend)
                    o.backward(do)
                    q1.grad = k1.grad = v1.grad = None

                for phase, fn in (("forward", fwd), ("forward_backward", fwdbwd)):
                    try:
                        if phase == "forward" and m.startswith("sdpa"):
                            r["backend_detected"] = detect_backend(fn)
                        r[phase] = {**_time(fn, dev, a["reps"], a["warmup"]), **_peak(fn, dev), "status": "ok"}
                    except torch.cuda.OutOfMemoryError:
                        r[phase] = {"status": "oom"}
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
                    except RuntimeError as ex:
                        r[phase] = {"status": f"unsupported: {str(ex).splitlines()[0][:200]}"}
                        if phase == "forward":
                            r["forward_backward"] = {"status": "not attempted (forward unsupported)"}
                            break
                r["status"] = r["forward"]["status"]
                rows.append(r)
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                f, fb = r.get("forward", {}), r.get("forward_backward", {})
                log(f"{dname} L={L} {m}: fwd {f.get('median_ms', float('nan')):.2f} ms [{f.get('status')}], "
                    f"fwd+bwd {fb.get('median_ms', float('nan')):.2f} ms [{fb.get('status')}], "
                    f"peak {fb.get('peak_allocated_gb', f.get('peak_allocated_gb', float('nan')))}")
            bk["forced"] = {r["method"]: {"status": r["status"], "detected": r.get("backend_detected"),
                                          "forward_backward": r.get("forward_backward", {}).get("status")}
                            for r in rows if r["L"] == L and r["dtype"] == dname and r["method"].startswith("sdpa_")}
            backends.append(bk)
            del q, k, v, do
    return rows, backends


def run(cfg, dev, outdir, deadline=None):
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows, tiles = correctness(cfg, dev)
    write_jsonl(outdir / "correctness.jsonl", rows)
    write_jsonl(outdir / "tiles.jsonl", tiles)
    write_json(outdir / "causality.json", causality(cfg, dev))
    write_json(outdir / "edge_cases.json", edge_cases(cfg, dev))
    t1 = time.time()
    bench, backends = benchmark(cfg, dev, deadline)
    write_jsonl(outdir / "bench.jsonl", bench)
    write_json(outdir / "backends.json", backends)
    return {"correctness_seconds": t1 - t0, "benchmark_seconds": time.time() - t1}
