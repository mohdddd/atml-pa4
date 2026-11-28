"""Task 1 pipeline: every compression condition, its evaluation, diagnostics and resource measurements.

    python -m pa4.task1.pipeline run                 # both queues (one per GPU if two are visible), then aggregate
    python -m pa4.task1.pipeline worker --queue prune
    python -m pa4.task1.pipeline worker --queue quant

Queues (order matters; later jobs read earlier results):
  prune: fp16, p1_s25/50/75, p2_s25/50/75 (+ dense-path diagnostics), p2_24, p3_dev (selection), p3_s50/75
  quant: q1_b8/4/3, q2_b8/4/3, q2_b2 (sensitivity probe), fisher, q3_dev (selection), q3_int4, q3_int3
Each condition starts from the saved unchanged FP16 weights (checked by a fingerprint), and writes
results/task1/<cond>/ (metrics, resources, diagnostics, per-window and per-example outputs, resolved config)
plus a done marker results/task1/_status/<cond>.done. Finished conditions are skipped on rerun.
P3/Q3 allocations are selected on the development set only and frozen to <p3|q3>_dev/selection.json
before the corresponding final condition is built and evaluated.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from pa4.common.envinfo import env_report
from pa4.common.gitsync import push
from pa4.common.paths import REPO, WORK
from pa4.common.runlog import read_json, read_jsonl, save_config, write_json, write_jsonl
from pa4.common.seed import set_seed
from pa4.task1 import alloc, config, data, evaluate, modeling, prune, quant, resources
from pa4.task1.diagnostics import diag_pass
from pa4.task1.fisher import fisher_traces
from pa4.task1.modeling import PROJS

QUEUES = {
    "prune": ["fp16", "p1_s25", "p1_s50", "p1_s75", "p2_s25", "p2_s50", "p2_s75", "p2_24", "p3_dev", "p3_s50", "p3_s75"],
    "quant": ["q1_b8", "q1_b4", "q1_b3", "q2_b8", "q2_b4", "q2_b3", "q2_b2", "fisher", "q3_dev", "q3_int4", "q3_int3"],
}
SPARS = {"s25": 0.25, "s50": 0.50, "s75": 0.75}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def key(lp):
    return f"{lp[0]}.{lp[1]}"


class Ctx:
    def __init__(self):
        self.cfg = cfg = config.load()
        set_seed(cfg["seed"])
        self.dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.root = config.results_root()
        self.status = self.root / "_status"
        self.status.mkdir(parents=True, exist_ok=True)
        self.model, self.tok, self.load_s = modeling.load(cfg, self.dev)
        self.snap = modeling.snapshot(self.model)
        self.fp = modeling.fingerprint(self.model)
        self.acct = modeling.param_accounting(self.model)
        self.blocks = modeling.Blocks(self.model, batch=8)
        dr = cfg["dry_run"] if cfg["is_dry_run"] else None
        dc = cfg["data"]
        self.calib_ids, self.calib_rows = data.token_sequences(dc["calibration"], dr["calib_n"] if dr else None)
        self.dev_ids, self.dev_rows = data.token_sequences(dc["development"], dr["dev_n"] if dr else None)
        assert not set(self.calib_rows) & set(self.dev_rows), "calibration and development rows overlap"
        nw = dr["ppl_windows"] if dr else None
        self.windows = {"wikitext2": data.eval_windows(dc["wikitext2_test"], nw),
                        "c4_validation": data.eval_windows(dc["c4_validation"], nw)}
        self.hs_docs = data.hellaswag(dr["hellaswag_n"] if dr else None)
        self.hs_diag_n = dc["hellaswag_diag_n"]
        self.golds = {d["order"]: d["gold"] for d in self.hs_docs}
        self.hs_reqs = data.hellaswag_requests(self.tok, self.hs_docs)
        self.uniform_zeros = {s: sum(int(round(s * m.weight.shape[1])) * m.weight.shape[0]
                                     for _, _, m in modeling.eligible(self.model)) for s in SPARS.values()}
        log(f"loaded model in {self.load_s:.0f}s on {self.dev}; calib {tuple(self.calib_ids.shape)}, "
            f"dev {tuple(self.dev_ids.shape)}, windows {[len(v) for v in self.windows.values()]}, hellaswag {len(self.hs_docs)}")

    # ---------------------------------------------------------------- helpers
    def done(self, name):
        return (self.status / f"{name}.done").exists()

    def mark(self, name, seconds, paths):
        write_json(self.status / f"{name}.done", {"seconds": seconds, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
        push([*paths, self.status / f"{name}.done"], f"task1{'_dryrun' if self.cfg['is_dry_run'] else ''}: {name}")

    def fresh(self):
        modeling.restore(self.model, self.snap)
        fp = modeling.fingerprint(self.model)
        assert abs(fp - self.fp) <= 1e-6 * abs(self.fp), "model not restored to the unchanged FP16 weights"
        if self.dev.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.dev)

    def peak(self):
        return torch.cuda.max_memory_allocated(self.dev) / 2**30 if self.dev.startswith("cuda") else None

    def mats(self, packed=None):
        out = {}
        for li, p, m in modeling.eligible(self.model):
            r = {"shape": tuple(m.weight.shape), "zeros": int((m.weight == 0).sum())}
            if packed is not None:
                r["packed"] = packed[(li, p)]
            out[(li, p)] = r
        return out

    # ---------------------------------------------------------------- one condition
    def condition(self, name, compress, kind, test=True, extra_paths=()):
        if self.done(name):
            log(f"skip {name} (done)")
            return
        log(f"=== {name} ===")
        d = self.root / name
        d.mkdir(parents=True, exist_ok=True)
        t_all = time.perf_counter()
        self.fresh()
        t0 = time.perf_counter()
        info = compress() or {}
        comp_s = time.perf_counter() - t0
        comp_peak = self.peak()
        log(f"{name}: compressed in {comp_s:.1f}s")
        t0 = time.perf_counter()
        diag = diag_pass(self.model, self.snap, self.blocks, self.calib_ids, info.get("eff"))
        diag_s = time.perf_counter() - t0
        calib = evaluate.sequence_nll(self.model, self.calib_ids)
        devn = evaluate.sequence_nll(self.model, self.dev_ids)
        metrics = {"condition": name, "calibration": calib, "development": devn}
        res = {"compression_seconds": comp_s, "compression_peak_allocated_gb": comp_peak, "diagnostic_seconds": diag_s}
        if test:
            t0 = time.perf_counter()
            for suite, wins in self.windows.items():
                summ, per = evaluate.perplexity(self.model, wins, self.cfg["eval"]["ppl_batch"])
                metrics[suite] = summ
                write_jsonl(d / f"ppl_{suite}.jsonl.gz", per)
            full = name in self.cfg["eval"]["full_hellaswag"]
            reqs = self.hs_reqs if full else [r for r in self.hs_reqs if r["order"] < self.hs_diag_n]
            rows = evaluate.hellaswag(self.model, reqs, self.cfg["eval"]["hellaswag_batch"])
            for r in rows:
                r["gold"] = self.golds[r["order"]]
            write_jsonl(d / "hellaswag.jsonl.gz", rows)
            metrics["hellaswag_diag"] = evaluate.hellaswag_summary(rows, self.golds, self.hs_diag_n)
            if full:
                metrics["hellaswag_full"] = evaluate.hellaswag_summary(rows, self.golds)
            res["evaluation_seconds"] = time.perf_counter() - t0
            if self.dev.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(self.dev)
            res["latency"] = resources.latency(self.model, self.cfg)
        res["storage"] = resources.storage(self.acct, self.mats(info.get("packed")), kind)
        res["total_seconds"] = time.perf_counter() - t_all
        write_json(d / "metrics.json", metrics)
        write_json(d / "resources.json", res)
        write_json(d / "diag.json", diag)
        if "extra" in info:
            write_json(d / "extra.json", info["extra"])
        save_config(d / "config_resolved.yaml", self.cfg)
        msg = ", ".join(f"{s} ppl {metrics[s]['ppl']:.3f}" for s in self.windows if s in metrics)
        log(f"{name}: dev nll {devn['mean_nll']:.4f}; {msg}; {res['total_seconds']:.0f}s")
        self.mark(name, res["total_seconds"], [d, *extra_paths])

    # ---------------------------------------------------------------- compression methods
    def uniform_k(self, s):
        return lambda li, p, do, di: prune.uniform_row_counts(do, di, s)

    def job(self, name):
        cfg = self.cfg
        if name == "fp16":
            self.baseline_checks()
            return self.condition(name, lambda: {}, "fp16")
        if name.startswith("p1_"):
            s = SPARS[name[3:]]
            return self.condition(name, lambda: {"extra": {"pruned_per_matrix": {key(k): v for k, v in
                                                 prune.magnitude_prune(self.model, s).items()}}}, "sparse")
        if name in ("p2_s25", "p2_s50", "p2_s75"):
            s = SPARS[name[3:]]

            def c():
                r = prune.wanda_prune(self.model, self.blocks, self.calib_ids, self.uniform_k(s), extras={
                    "owl_M": cfg["p3"]["sensitivity_candidates"]["owl"]["M"], "isolated_targets": [s], "overlap_sparsity": s})
                return {"extra": {"pruned_per_matrix": {key(k): v for k, v in r["pruned"].items()}, "dense_path": r["extras"]}}
            return self.condition(name, c, "sparse")
        if name == "p2_24":
            st = cfg["pruning"]["structured_24"]

            def c():
                r = prune.wanda_prune(self.model, self.blocks, self.calib_ids, None, structured=(st["n"], st["m"]))
                return {"extra": {"pruned_per_matrix": {key(k): v for k, v in r["pruned"].items()}}}
            return self.condition(name, c, "sparse")
        if name == "p3_dev":
            return self.p3_dev()
        if name in ("p3_s50", "p3_s75"):
            S = SPARS[name[3:]]
            sel = read_json(self.root / "p3_dev" / "selection.json")[str(S)]
            k = self.p3_counts(np.array(sel["block_sparsity"]), S)

            def c():
                r = prune.wanda_prune(self.model, self.blocks, self.calib_ids, lambda li, p, do, di: torch.from_numpy(k[(li, p)]))
                return {"extra": {"selection": sel, "pruned_per_matrix": {key(kk): v for kk, v in r["pruned"].items()},
                                  "target_zeros": self.uniform_zeros[S]}}
            return self.condition(name, c, "sparse")
        if name.startswith("q1_"):
            b = int(name[4:])
            return self.condition(name, lambda: {"packed": quant.rtn_quantize(self.model, self.bits_uniform(b))}, "quant")
        if name.startswith("q2_"):
            b = int(name[4:])
            return self.condition(name, lambda: self.awq(self.bits_uniform(b)), "quant", test=(b != 2))
        if name == "fisher":
            return self.fisher()
        if name == "q3_dev":
            return self.q3_dev()
        if name in ("q3_int4", "q3_int3"):
            sel = read_json(self.root / "q3_dev" / "selection.json")[name]
            bits = {(int(k.split(".")[0]), k.split(".")[1]): b for k, b in sel["bits"].items()}

            def c():
                r = self.awq(bits)
                r["extra"]["selection"] = {k: v for k, v in sel.items() if k != "bits"}
                return r
            return self.condition(name, c, "quant")
        raise KeyError(name)

    def bits_uniform(self, b):
        return {(li, p): b for li, p, _ in modeling.eligible(self.model)}

    def awq(self, bits):
        """Q2/Q3: AWQ scale search + folding, full-model FP check, then the Q1 quantizer."""
        ids = self.calib_ids[:2]
        ref_h = self.model.model(input_ids=ids.to(self.dev)).last_hidden_state.float()
        ref_nll = evaluate.sequence_nll(self.model, ids)["mean_nll"]
        r = quant.awq_scale(self.model, self.blocks, self.calib_ids, bits, self.cfg["quantization"]["awq"]["alpha_grid"])
        h = self.model.model(input_ids=ids.to(self.dev)).last_hidden_state.float()
        check = {"sequences": 2, "last_hidden_rel_err": float((h - ref_h).pow(2).sum() / ref_h.pow(2).sum()),
                 "last_hidden_max_abs": float((h - ref_h).abs().max()),
                 "nll_unchanged": ref_nll, "nll_rescaled_unquantized": evaluate.sequence_nll(self.model, ids)["mean_nll"]}
        del ref_h, h
        packed = quant.rtn_quantize(self.model, bits)
        extra = {"fp_rescale_check": check, "blocks": r["blocks"], "bits": {key(k): v for k, v in bits.items()},
                 "alpha_grid": self.cfg["quantization"]["awq"]["alpha_grid"]}
        return {"packed": packed, "eff": r["eff"], "extra": extra}

    # ---------------------------------------------------------------- P3
    def p3_scores(self, S):
        ex = read_json(self.root / f"p2_s{int(S * 100)}" / "extra.json")["dense_path"]
        out = {f"owl_M{M}": np.array([b["owl_ratio"][str(M)] for b in ex])
               for M in self.cfg["p3"]["sensitivity_candidates"]["owl"]["M"]}
        out["isolated_block_error"] = np.log(np.array([b["isolated_block_rel_err"][str(S)] for b in ex]))
        return out

    def p3_counts(self, s_block, S):
        shapes = [(li, p, *m.weight.shape) for li, p, m in modeling.eligible(self.model)]
        return alloc.integer_zero_counts(s_block, shapes, self.uniform_zeros[S])

    def p3_alloc(self, score, S, lam):
        lo, hi = self.cfg["p3"]["bounds"]
        L = len(score)
        n = np.array([sum(modeling.proj(self.model.model.layers[l], p).weight.numel() for p in PROJS) for l in range(L)])
        return alloc.project_sparsities(alloc.owl_sparsities(score, S, lam), n, S, lo, hi)

    def p3_dev(self):
        name = "p3_dev"
        if self.done(name):
            return log("skip p3_dev (done)")
        d = self.root / name
        d.mkdir(parents=True, exist_ok=True)
        cand_f = d / "candidates.jsonl"
        have = {(r["target"], r["measure"], r["lambda"]) for r in (read_jsonl(cand_f) if cand_f.exists() else [])}
        t_all = time.perf_counter()
        for S in self.cfg["p3"]["targets"]:
            for measure, score in self.p3_scores(S).items():
                for lam in self.cfg["p3"]["lambda"]:
                    if (S, measure, lam) in have:
                        continue
                    s_block = self.p3_alloc(score, S, lam)
                    k = self.p3_counts(s_block, S)
                    self.fresh()
                    t0 = time.perf_counter()
                    prune.wanda_prune(self.model, self.blocks, self.calib_ids, lambda li, p, do, di: torch.from_numpy(k[(li, p)]))
                    zeros = sum(int((m.weight == 0).sum()) for _, _, m in modeling.eligible(self.model))
                    row = dict(target=S, measure=measure, **{"lambda": lam}, block_sparsity=s_block.tolist(),
                               score=score.tolist(), target_zeros=self.uniform_zeros[S], zeroed_weights=zeros,
                               development=evaluate.sequence_nll(self.model, self.dev_ids) | {"per_seq_nll_sum": None},
                               seconds=time.perf_counter() - t0)
                    with open(cand_f, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    log(f"p3_dev S={S} {measure} lam={lam}: dev nll {row['development']['mean_nll']:.4f}")
        rows = read_jsonl(cand_f)
        sel = {}
        for S in self.cfg["p3"]["targets"]:
            cand = sorted([r for r in rows if r["target"] == S], key=lambda r: (r["development"]["mean_nll"], r["measure"], r["lambda"]))
            sel[str(S)] = {k: cand[0][k] for k in ("target", "measure", "lambda", "block_sparsity", "score", "development")}
            sel[str(S)]["rule"] = "min development-set mean NLL over all candidates (ties: measure name, lambda)"
        write_json(d / "selection.json", sel)
        self.mark(name, time.perf_counter() - t_all, [d])

    # ---------------------------------------------------------------- Q3
    def fisher(self):
        name = "fisher"
        if self.done(name):
            return log("skip fisher (done)")
        d = self.root / name
        self.fresh()
        n = self.cfg["dry_run"]["fisher_n"] if self.cfg["is_dry_run"] else len(self.calib_ids)
        r = fisher_traces(self.model, self.calib_ids[:n])
        r["peak_allocated_gb"] = self.peak()
        write_json(d / "fisher.json", r)
        log(f"fisher: {n} sequences in {r['seconds']:.0f}s, overflow retries {r['overflow_retries']}")
        self.mark(name, r["seconds"], [d])

    def q3_sens(self):
        diag = {b: {(r["layer"], r["proj"]): r for r in read_json(self.root / f"q2_b{b}" / "diag.json")["proj"]}
                for b in self.cfg["q3"]["bits_allowed"]}
        fis = {(r["layer"], r["proj"]): r["mean_fisher"] for r in read_json(self.root / "fisher" / "fisher.json")["rows"]}
        units = list(diag[self.cfg["q3"]["bits_allowed"][0]])
        return {
            "fisher_trace": {u: {b: fis[u] * diag[b][u]["w_sq_err"] for b in diag} for u in units},
            "output_error": {u: {b: diag[b][u]["rel_out_err"] for b in diag} for u in units},
        }

    def q3_dev(self):
        name = "q3_dev"
        if self.done(name):
            return log("skip q3_dev (done)")
        d = self.root / name
        d.mkdir(parents=True, exist_ok=True)
        cand_f = d / "candidates.jsonl"
        have = {(r["budget_name"], r["measure"]) for r in (read_jsonl(cand_f) if cand_f.exists() else [])}
        allowed = self.cfg["q3"]["bits_allowed"]
        shapes = {(li, p): tuple(m.weight.shape) for li, p, m in modeling.eligible(self.model)}
        nbytes = {u: {b: quant.matrix_bytes(*sh, b)["total"] for b in allowed} for u, sh in shapes.items()}
        sens = self.q3_sens()
        t_all = time.perf_counter()
        for bname, ref in self.cfg["q3"]["budgets"].items():
            ref_store = read_json(self.root / ref / "resources.json")["storage"]
            budget = ref_store["packed_eligible_bytes"]
            for measure, sv in sens.items():
                if (bname, measure) in have:
                    continue
                bits, used = alloc.greedy_bits(sv, nbytes, budget, allowed)
                self.fresh()
                t0 = time.perf_counter()
                self.awq(bits)
                row = dict(budget_name=bname, reference=ref, measure=measure, budget_eligible_bytes=budget,
                           used_eligible_bytes=used, reference_total_bytes=ref_store["packed_total_bytes"],
                           total_bytes=used + ref_store["uncompressed_param_bytes"],
                           bits={key(u): b for u, b in bits.items()},
                           development=evaluate.sequence_nll(self.model, self.dev_ids) | {"per_seq_nll_sum": None},
                           seconds=time.perf_counter() - t0)
                assert row["total_bytes"] <= row["reference_total_bytes"]
                with open(cand_f, "a") as f:
                    f.write(json.dumps(row) + "\n")
                log(f"q3_dev {bname} {measure}: dev nll {row['development']['mean_nll']:.4f}, bytes {used}/{budget}")
        rows = read_jsonl(cand_f)
        sel = {}
        for bname in self.cfg["q3"]["budgets"]:
            cand = sorted([r for r in rows if r["budget_name"] == bname], key=lambda r: (r["development"]["mean_nll"], r["measure"]))
            sel[bname] = cand[0] | {"rule": "min development-set mean NLL over sensitivity measures (ties: name)"}
        write_json(d / "selection.json", sel)
        write_json(d / "sensitivity.json", {m: [{"unit": key(u), **{str(b): v for b, v in sv[u].items()}} for u in sv] for m, sv in sens.items()})
        self.mark(name, time.perf_counter() - t_all, [d])

    # ---------------------------------------------------------------- baseline checks (Step 1)
    @torch.no_grad()
    def baseline_checks(self):
        d = self.root / "fp16"
        acct = self.acct
        el = modeling.eligible(self.model)
        w = self.windows["wikitext2"][0]
        ids = torch.tensor([w["token_ids"]], device=self.dev)
        hf = float(self.model(input_ids=ids, labels=ids).loss)  # HF mean NLL over all targets 1..L-1
        ours = evaluate.perplexity(self.model, [w])[1][0]
        checks = {
            "param_accounting": acct,
            "eligible_count_ok": len(el) == 7 * acct["num_layers"],
            "eligible_names": sorted({p for _, p, _ in el}),
            "tied_counted_once": acct["tied_embeddings"],
            "eligible_excludes": "embed_tokens, lm_head (tied), norms, biases",
            "window0_hf_loss": hf, "window0_our_mean_nll": ours["nll_sum"] / ours["n"],
            "window0_full_targets": w["start"] == 1 and w["end"] == len(w["token_ids"]),
            "scored_tokens": {s: sum(x["n"] for x in v) for s, v in self.windows.items()},
            "hellaswag_examples": len(self.hs_docs), "hellaswag_requests": len(self.hs_reqs),
            "hellaswag_format_example": {"context": self.hs_docs[0]["query"], "continuations": [" " + c for c in self.hs_docs[0]["choices"]]},
            "uniform_zero_targets": {str(k): v for k, v in self.uniform_zeros.items()},
        }
        assert checks["eligible_count_ok"]
        if checks["window0_full_targets"]:
            assert abs(hf - checks["window0_our_mean_nll"]) < 2e-3, (hf, checks["window0_our_mean_nll"])
        write_json(d / "checks.json", checks)


def worker(queue: str):
    ctx = Ctx()
    write_json(ctx.root / f"run_info_{queue}.json", {
        "env": env_report(), "model": ctx.cfg["model"], "load_seconds": ctx.load_s,
        "calibration_source_rows": ctx.calib_rows, "development_source_rows": ctx.dev_rows,
        "torch": torch.__version__, "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
    push([ctx.root / f"run_info_{queue}.json"], f"task1: run info ({queue} worker)")
    deadline = float(os.environ.get("PA4_DEADLINE", "inf"))
    for name in QUEUES[queue]:
        if time.time() > deadline - 15 * 60:
            log(f"deadline close: stopping before {name}")
            return 3
        t0 = time.time()
        ctx.job(name)
        log(f"{name} finished in {time.time() - t0:.0f}s")
    return 0


def run():
    root = config.results_root()
    logs = WORK / "task1_logs"
    logs.mkdir(parents=True, exist_ok=True)
    ngpu = torch.cuda.device_count()
    cfg = config.load()
    if not cfg["model"]["local_dir"]:  # download once before the two workers start
        from huggingface_hub import snapshot_download

        snapshot_download(cfg["model"]["id"], revision=cfg["model"]["revision"])
    procs = []
    if ngpu >= 2:
        for i, q in enumerate(QUEUES):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i))
            f = open(logs / f"{q}.log", "a")
            procs.append((q, subprocess.Popen([sys.executable, "-u", "-m", "pa4.task1.pipeline", "worker", "--queue", q],
                                             env=env, stdout=f, stderr=subprocess.STDOUT, cwd=REPO)))
        while any(p.poll() is None for _, p in procs):
            time.sleep(60)
            log("status:", sorted(x.stem for x in (root / "_status").glob("*.done")))
        codes = {q: p.returncode for q, p in procs}
    else:
        codes = {}
        for q in QUEUES:
            codes[q] = subprocess.run([sys.executable, "-u", "-m", "pa4.task1.pipeline", "worker", "--queue", q], cwd=REPO).returncode
    log("worker exit codes:", codes)
    try:
        from pa4.task1 import aggregate

        aggregate.main()
        push([root / "summary", REPO / "figures" / ("task1_dryrun" if config.dry_run() else "task1")], "task1: summary and figures")
    except Exception:
        traceback.print_exc()
    all_done = all((root / "_status" / f"{n}.done").exists() for q in QUEUES.values() for n in q)
    if all_done:
        write_json(root / "_status" / "all.done", {"finished": time.strftime("%Y-%m-%d %H:%M:%S")})
        push([root / "_status"], "task1: all conditions done")
    log("all done" if all_done else "NOT all conditions finished - rerun the notebook to continue")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "worker", "aggregate"])
    ap.add_argument("--queue", choices=list(QUEUES))
    a = ap.parse_args()
    if a.cmd == "run":
        run()
    elif a.cmd == "worker":
        sys.exit(worker(a.queue))
    else:
        from pa4.task1 import aggregate

        aggregate.main()


if __name__ == "__main__":
    main()
