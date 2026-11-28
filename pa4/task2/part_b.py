"""Part B jobs: data check, one training run (+ final evaluation, test-time masks), forward-only sweep, runtime.

results/task2/b/
  data_check.json                 supplied generator / validator output, checksums, our invariant re-checks
  <run>/seed<s>/                  config_resolved.yaml, curve.jsonl (train every 10 updates + dev at checkpoints),
                                  metrics.json (final test + dev per (K, regime) cell), resources.json,
                                  test_per_query.parquet, test_per_query_<mask>.parquet (dense models only),
                                  final.safetensors (FP32 final checkpoint, ~1.8 MB)
  sweep.jsonl                     forward-only operator sweep T in {256, 1024, 4096, 8192}
  runtime.jsonl                   per-mechanism training-step and inference time at B=32, T=256 on one GPU
  theory.json                     attended pairs / accessible positions / state elements at T=256
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from pa4.common.paths import DATA_REPO, SCRATCH
from pa4.common.runlog import save_config, write_json, write_jsonl
from pa4.task2 import mqar
from pa4.task2 import mqar_ops as ops


def log(*a):
    print(time.strftime("%H:%M:%S"), "[B]", *a, flush=True)


# ----------------------------------------------------------------------------- data check (before any training)
def data_check(cfg, outdir: Path) -> dict:
    root = Path(DATA_REPO)
    res = {"data_repo": str(root)}
    for name, script in (("generator_selfcheck", "scripts/mqar_generator.py"), ("validate_assets", "scripts/validate_assets.py")):
        p = subprocess.run([sys.executable, "-s", "-E", str(root / script)], cwd="/tmp", capture_output=True, text=True)
        res[name] = {"returncode": p.returncode, "stdout_tail": p.stdout.strip().splitlines()[-8:], "stderr_tail": p.stderr.strip()[-400:]}
    assert res["generator_selfcheck"]["returncode"] == 0, res["generator_selfcheck"]
    sums = json.loads((root / "SHA256SUMS.json").read_text())
    res["checksums"] = {f: {"expected": sums[f], "actual": mqar.file_sha256(root / f), "ok": mqar.file_sha256(root / f) == sums[f]}
                        for f in ("data/mqar/mqar_test.jsonl.gz", "data/mqar/mqar_development.jsonl.gz",
                                  "scripts/mqar_generator.py", "scripts/generate_mqar.py")}
    assert all(v["ok"] for v in res["checksums"].values()), res["checksums"]
    cells = {}
    hashes = {}
    for split in ("test", "development"):
        c = mqar.frozen_cells(split)
        hs = set()
        for (K, reg), a in c.items():
            mqar.validate_arrays(a, reg)
            d = a["dist"].astype(int)
            cells[f"{split}_K{K}_{reg}"] = {"n_sequences": int(a["tokens"].shape[0]), "n_queries": int(d.size),
                                             "dist_min": int(d.min()), "dist_max": int(d.max()),
                                             "frac_dist_not_div4": float((d % 4 != 0).mean()),
                                             "frac_dist_eq_128": float((d == 128).mean()),
                                             "bins": {f"[{lo},{hi})": int(((d >= lo) & (d < hi)).sum())
                                                      for lo, hi in zip([0, 32, 64, 128], [32, 64, 128, 256])}}
            hs |= {t.tobytes() for t in a["tokens"]}
        hashes[split] = hs
    res["cells"] = cells
    res["test_dev_sequence_overlap"] = len(hashes["test"] & hashes["development"])
    res["receptive_field_W64_two_layers"] = 2 * (cfg["part_b"]["window"] - 1)
    write_json(outdir / "data_check.json", res)
    return res


def stream_for(cfg, K: int, regime: str, seed: int) -> dict:
    n = cfg["part_b"]["train"]["stream_per_seed"]
    start = (seed - cfg["seed"]) * n
    need = cfg["part_b"]["train"]["updates"] * cfg["part_b"]["train"]["batch"]
    return mqar.generate_stream(K, regime, start, max(n, need), SCRATCH / "mqar_streams")


def _test_hashes(cells):
    return {t.tobytes() for a in cells.values() for t in a["tokens"]}


# ----------------------------------------------------------------------------- one training run
def train_job(cfg, run: str, seed: int, outdir: Path, device, test_cells, dev_cells, deadline=None) -> dict:
    import pandas as pd
    from safetensors.torch import save_file

    b = cfg["part_b"]
    mech, K, regime = b["runs"][run]
    d = outdir / run / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if regime == "curriculum":  # B3: near and mixed supplied training streams of this seed
        stream = {r: stream_for(cfg, K, r, seed) for r in ("near", "mixed")}
        toks = [stream["near"]["tokens"], stream["mixed"]["tokens"]]
        first_last = {r: (str(stream[r]["first_id"]), str(stream[r]["last_id"])) for r in stream}
    else:
        stream = stream_for(cfg, K, regime, seed)
        toks = [stream["tokens"]]
        first_last = (str(stream["first_id"]), str(stream["last_id"]))
    gen_s = time.perf_counter() - t0
    th = _test_hashes(test_cells)
    overlap = sum(len({t.tobytes() for t in tk} & th) for tk in toks)
    model, curve, res = mqar.train_run(run, mech, K, regime, seed, cfg, device, stream, dev_cells, log_cb=log, deadline=deadline)
    res.update(stream_seconds=gen_s, stream_ids=first_last,
               stream_test_sequence_overlap=overlap, mechanism=mech, K_train=K, regime_train=regime, seed=seed)
    write_jsonl(d / "curve.jsonl", curve)
    te = time.perf_counter()
    test, rows = mqar.evaluate(model, test_cells, device, b["eval"]["batch"], per_query=True)
    res["test_eval_seconds"] = time.perf_counter() - te
    dev, _ = mqar.evaluate(model, dev_cells, device, b["eval"]["batch"])
    pd.DataFrame(rows, columns=mqar.PER_QUERY_COLS).to_parquet(d / "test_per_query.parquet", index=False)
    metrics = {"run": run, "seed": seed, "mechanism": mech, "K_train": K, "regime_train": regime,
               "final_update": b["train"]["updates"], "test": test, "dev": dev, "test_time_masks": {}}
    if mech == "dense":
        for mname, spec in b["test_time_masks"].items():
            model.set_test_mask((spec["kind"], spec["W"] if spec["kind"] == "window" else spec["k"]))
            tm, trows = mqar.evaluate(model, test_cells, device, b["eval"]["batch"], per_query=True)
            metrics["test_time_masks"][mname] = tm
            pd.DataFrame(trows, columns=mqar.PER_QUERY_COLS).to_parquet(d / f"test_per_query_{mname}.parquet", index=False)
        model.set_test_mask(None)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(d / "final.safetensors"))
    res["checkpoint_mb"] = (d / "final.safetensors").stat().st_size / 2**20
    write_json(d / "metrics.json", metrics)
    write_json(d / "resources.json", res)
    save_config(d / "config_resolved.yaml", {"run": run, "seed": seed, "mechanism": mech, "K": K, "regime": regime,
                                             "part_b": b, "seed_global": cfg["seed"]})
    own = test[f"K{K}_mixed"]["acc"], test[f"K{K}_near"]["acc"], test[f"K{K}_far"]["acc"]  # noqa
    log(f"{run} seed {seed}: test K{K} mixed/near/far {own[0]:.3f}/{own[1]:.3f}/{own[2]:.3f}; "
        f"{res['ms_per_update_mean']:.1f} ms/update, {res['train_seconds']:.0f} s")
    return metrics


# ----------------------------------------------------------------------------- theory at T = 256
def theory(cfg) -> dict:
    b = cfg["part_b"]
    mc = b["model"]
    T, W, H, dh = b["T"], b["window"], mc["n_heads"], mc["d_head"]
    off = ops.offsets_from(b["dilated_offsets"])
    out = {"T": T, "window": W, "receptive_field_two_layer_window": 2 * (W - 1), "per_mechanism": {}}
    for mech in ("dense", "sliding", "local_dilated", "linear", "delta"):
        st = ops.state_elements_per_layer(mech, T, W, max(off), H, dh)
        out["per_mechanism"][mech] = {**ops.accessible_positions(mech, T, W, off, H), "state": st,
                                      "state_bytes_fp32_per_layer": 4 * st["elements"],
                                      "state_bytes_fp16_per_layer": 2 * st["elements"]}
    out["per_mechanism"]["topk64_testtime"] = {**ops.accessible_positions("topk", T, W, off, H),
                                               "note": "selection needs all causal scores (T(T+1)/2 per head)"}
    return out


# ----------------------------------------------------------------------------- forward-only sweep
SWEEP = {
    "dense_sdpa_causal": lambda q, k, v, c: torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True),
    "sliding_densemask_sdpa": lambda q, k, v, c: ops.masked_sdpa(q, k, v, ops.window_mask(q.shape[-2], c["W"], q.device)),
    "sliding_blocked": lambda q, k, v, c: ops.sliding_blocked(q, k, v, c["W"]),
    "localdil_densemask_sdpa": lambda q, k, v, c: ops.masked_sdpa(q, k, v, ops.local_dilated_mask(q.shape[-2], c["W"], c["off"], q.shape[1], q.device)),
    "localdil_structured": lambda q, k, v, c: ops.local_dilated_structured(q, k, v, c["W"], c["off"]),
    "topk64_dense_scores": lambda q, k, v, c: ops.topk_attention(q, k, v, 64),
    "linear_chunked": lambda q, k, v, c: ops.linear_chunked(q, k, v),
    "linear_prefix_tensor": lambda q, k, v, c: ops.linear_prefix(q, k, v),
    "linear_recurrent": lambda q, k, v, c: ops.linear_recurrent(q, k, v),
    "delta_parallel_trisolve": lambda q, k, v, c: ops.delta_parallel(q, k, v, c["beta"]),
    "delta_recurrent": lambda q, k, v, c: ops.delta_recurrent(q, k, v, c["beta"]),
}
SWEEP_NOTES = {
    "sliding_densemask_sdpa": "explicit dense T x T boolean mask (correctness implementation, used in training)",
    "localdil_densemask_sdpa": "explicit dense (H, T, T) boolean mask (correctness implementation, used in training)",
    "topk64_dense_scores": "computes all causal scores before top-k selection (quadratic)",
    "linear_prefix_tensor": "materialises the (B, H, T, d, d) prefix tensor",
    "delta_parallel_trisolve": "T x T Gram matrix + triangular solve (training form; quadratic)",
    "linear_recurrent": "token loop with persistent state (inference form)",
    "delta_recurrent": "token loop with persistent state (inference form)",
}


def sweep(cfg, device, reps=10, warmup=3) -> list:
    b = cfg["part_b"]
    H, dh = b["model"]["n_heads"], b["model"]["d_head"]
    B = 4
    rows = []
    for T in b["sweep_T"]:
        g = torch.Generator(device="cpu").manual_seed(cfg["seed"] + T)
        q, k, v = [torch.randn(B, H, T, dh, generator=g).to(device) for _ in range(3)]
        c = {"W": b["window"], "off": ops.offsets_from(b["dilated_offsets"]),
             "beta": torch.rand(B, H, T, generator=g).to(device)}
        for name, fn in SWEEP.items():
            r = {"T": T, "B": B, "H": H, "d": dh, "dtype": "float32", "impl": name, "note": SWEEP_NOTES.get(name, "")}
            nrep = reps if not name.endswith("recurrent") or T <= 1024 else max(2, reps // 5)
            try:
                with torch.no_grad():
                    for _ in range(warmup if nrep == reps else 1):
                        fn(q, k, v, c)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                        torch.cuda.empty_cache()
                        base = torch.cuda.memory_allocated(device)
                        torch.cuda.reset_peak_memory_stats(device)
                    ts = []
                    for _ in range(nrep):
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        t0 = time.perf_counter()
                        fn(q, k, v, c)
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        ts.append((time.perf_counter() - t0) * 1e3)
                r.update(status="ok", reps=nrep, median_ms=float(np.median(ts)), mean_ms=float(np.mean(ts)), std_ms=float(np.std(ts)))
                if device.type == "cuda":
                    r["peak_allocated_above_inputs_gb"] = (torch.cuda.max_memory_allocated(device) - base) / 2**30
                    r["peak_reserved_gb"] = torch.cuda.max_memory_reserved(device) / 2**30
            except torch.cuda.OutOfMemoryError:
                r["status"] = "oom"
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            except RuntimeError as e:
                r["status"] = f"error: {str(e).splitlines()[0][:200]}"
            rows.append(r)
            log(f"sweep T={T} {name}: {r.get('median_ms', float('nan')):.2f} ms {r['status']}")
    return rows


def runtime(cfg, device, reps=20, warmup=5) -> list:
    """Training-step (fwd + bwd + AdamW) and eval-forward time per mechanism, B=32, T=256, same GPU, sequential."""
    b = cfg["part_b"]
    rows = []
    a = mqar.frozen_cells("development", per_cell=b["train"]["batch"])[(16, "mixed")]
    tok, q, y = mqar.batch_tensors(a, np.arange(min(b["train"]["batch"], a["tokens"].shape[0])), device)
    for mech in ("dense", "sliding", "local_dilated", "linear", "delta"):
        torch.manual_seed(cfg["seed"])
        model = mqar.MQARModel(mech, b).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

        def step():
            loss = torch.nn.functional.cross_entropy(model(tok, q).reshape(-1, b["n_values"]), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        def infer():
            with torch.no_grad():
                model(tok, q)

        r = {"mechanism": mech, "B": int(tok.shape[0]), "T": int(tok.shape[1]), "params": mqar.n_params(model)}
        for nm, fn in (("train_step", step), ("inference_forward", infer)):
            for _ in range(warmup):
                fn()
            ts = []
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            for _ in range(reps):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                fn()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                ts.append((time.perf_counter() - t0) * 1e3)
            r[nm] = {"reps": reps, "median_ms": float(np.median(ts)), "mean_ms": float(np.mean(ts)), "std_ms": float(np.std(ts))}
            if device.type == "cuda":
                r[nm]["peak_allocated_gb"] = torch.cuda.max_memory_allocated(device) / 2**30
        rows.append(r)
        log(f"runtime {mech}: train step {r['train_step']['median_ms']:.2f} ms, forward {r['inference_forward']['median_ms']:.2f} ms")
    return rows
