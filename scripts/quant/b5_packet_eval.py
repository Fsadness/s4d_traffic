#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""B5：packet 早退 ε=0.5（conf-static）统一评估。

FP（无量化全精度）、PTQ/W4A6、QAT/W4A6 的 fake 与 true int8：
  - 在 valid 上按 ε=0.5 重新搜索 conf-static（每个模型独立标定）；
  - 在 test 上离线 replay 评估 full/exit 精度与步数；
  - 在 batch=1/8/32 上测运行时早退时延（quant: bucket graph + 预热门控前
    不分 chunk；FP: 原生 streaming ragged）。

用法：
    python scripts/quant/b5_packet_eval.py --dataset cic_packet \
        --data-dir /root/autodl-tmp/datasets/NetMamba --device cuda
"""

import argparse
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402
torch.multiprocessing.set_sharing_strategy("file_system")

from fast_exit.convert import build_source_model  # noqa: E402
from fast_exit.quant_convert import build_quant_source_model  # noqa: E402
from policies.conf_step_exit import (  # noqa: E402
    StaticConfidenceStepExit, simulate_exit_fast,
)
from quant.data import load_experiment_config, make_loader  # noqa: E402
from quant.int_backend import (  # noqa: E402
    ChunkGraphEarlyExit, ChunkedRecurrenceBackend,
)
from quant.model import load_quant_checkpoint  # noqa: E402
from quant.true_quant import to_true_quant  # noqa: E402

RHO_GRID = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
TAU_GRID = (0.90, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9995)
PAT_GRID = (1, 2, 3, 5)

PRESETS = {
    "cic_packet": {
        "exp": "/root/autodl-tmp/experiments/packet/s4d_classification/20261029_035428",
        "ptq_json": "quant_gelu/ptq_paper_w4a6.json",
        "ptq_int8_json": "quant_gelu/ptq_uniform.json",
        "ptq_label": "paper_w4a6",
        "qat": "quant_qat_paper-w4a6/quant_best.pth",
    },
    "and_packet": {
        "exp": "/root/autodl-tmp/experiments/android_packet/s4d_classification/20261029_054705",
        "ptq_json": "quant_gelu/ptq_paper_w4a6.json",
        "ptq_int8_json": "quant_gelu/ptq_uniform.json",
        "ptq_label": "paper_w4a6",
        "qat": "quant_qat_paper-w4a6/quant_best.pth",
    },
}


def build_fp(exp, device):
    model, cfg, _ = build_source_model(exp, device=device)
    model.eval()
    model.debug = True
    return model, cfg


def build_quant(exp, cfg, dataset, variant, true, device, data_dir):
    spec = PRESETS[dataset]
    if variant == "ptq_w4a6":
        model, _, _ = build_quant_source_model(
            exp, ptq_json=os.path.join(exp, spec["ptq_json"]),
            ptq_label=spec["ptq_label"], data_dir=data_dir, device=device)
        model.streaming = False
    elif variant == "ptq_int8":
        model, _, _ = build_quant_source_model(
            exp, ptq_json=os.path.join(exp, spec["ptq_int8_json"]),
            ptq_label="uniform-A8", data_dir=data_dir, device=device)
        model.streaming = False
    elif variant == "qat_w4a6":
        model = load_quant_checkpoint(
            os.path.join(exp, spec["qat"]), map_location=device,
            streaming=False)
    else:
        raise ValueError(variant)
    model.eval()
    model.set_quantization(True)
    model.set_observing(False)
    model.prepare_for_inference()
    if true:
        to_true_quant(model, fixed_point_bits=22)
    return model, cfg


def load_cfg(exp):
    return load_experiment_config(exp)


@torch.no_grad()
def collect_traces(model, loader, device):
    conf, margin, pred, correct = [], [], [], []
    for x, y in loader:
        logits = model.forward_prefix_logits(x.to(device, non_blocking=True))
        probs = torch.softmax(logits.float(), dim=-1)
        c, p = probs.max(dim=-1)
        top2 = probs.topk(2, dim=-1).values
        conf.append(c.cpu())
        margin.append((top2[:, :, 0] - top2[:, :, 1]).cpu())
        pred.append(p.cpu())
        correct.append(p.eq(y.to(device).unsqueeze(1)).cpu())
    return {
        "conf": torch.cat(conf),
        "margin": torch.cat(margin),
        "pred": torch.cat(pred),
        "correct": torch.cat(correct),
    }


def eval_policy(pol, tr, L):
    exits, _ = simulate_exit_fast(pol, tr["conf"], tr["margin"], tr["pred"], L)
    ar = torch.arange(tr["correct"].shape[0], device=tr["conf"].device)
    idx = (exits - 1).long()
    acc = float(tr["correct"][ar, idx].float().mean() * 100)
    full_acc = float(tr["correct"][:, -1].float().mean() * 100)
    steps = exits.float()
    return {
        "full_acc": round(full_acc, 4),
        "exit_acc": round(acc, 4),
        "delta_pp": round(full_acc - acc, 4),
        "mean_steps": round(float(steps.mean()), 3),
        "p95_steps": round(float(torch.quantile(steps, 0.95)), 3),
        "work_pct": round(100.0 * float(steps.mean()) / L, 3),
        "early_exit_ratio": round(float((steps < L).float().mean() * 100), 3),
    }


def search_conf_static(valid, L, eps):
    full_acc = float(valid["correct"][:, -1].float().mean() * 100)
    rows = []
    for tau in TAU_GRID:
        for n in PAT_GRID:
            for rho in RHO_GRID:
                pol = StaticConfidenceStepExit(
                    tau=tau, patience=n, rho_min=rho, rho_max=1.0)
                m = eval_policy(pol, valid, L)
                feasible = m["delta_pp"] <= eps + 1e-9
                rows.append((feasible, m, {"tau": tau, "patience": n,
                                           "rho_min": rho, "rho_max": 1.0}))
    feas = [r for r in rows if r[0]]
    if feas:
        _, m, params = min(feas, key=lambda r: (r[1]["mean_steps"],
                                                 r[1]["p95_steps"]))
        return params, m, 1
    _, m, params = min(rows, key=lambda r: (r[1]["delta_pp"],
                                             r[1]["mean_steps"]))
    return params, m, 0


def runtime_quant(model, mode, params, batches, device, chunk, buckets,
                  gate_len, labels=None):
    be = ChunkedRecurrenceBackend(model, mode=mode, chunk_size=chunk,
                                  fixed_point_bits=22)
    ge = ChunkGraphEarlyExit(be, buckets=buckets, warmup=2,
                             gate_len=gate_len)
    # warmup
    ge.forward_early(batches[0][0], family="conf-static", params=params,
                     chunk_size=chunk)
    torch.cuda.synchronize()
    ps, ss = [], []
    t0 = time.perf_counter()
    for x, _ in batches:
        out = ge.forward_early(x, family="conf-static", params=params,
                               chunk_size=chunk)
        ps.append(out["final_logits"].argmax(-1).cpu())
        ss.append(out["steps"].cpu())
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    n = sum(x.shape[0] for x, _ in batches)
    res = {
        "latency_ms_per_sample": round(dt * 1000.0 / max(n, 1), 4),
        "n": n,
        "capture_errors": {f"{b}@{t}": r["error"]
                           for (b, t), r in ge.recs.items() if r["error"]},
    }
    if labels is not None:
        pred = torch.cat(ps)
        y = labels if isinstance(labels, torch.Tensor) else torch.cat(labels)
        res["runtime_exit_acc"] = round(float(pred.eq(y).float().mean() * 100), 4)
        res["runtime_mean_steps"] = round(float(torch.cat(ss).float().mean()), 3)
    return res


def runtime_fp(model, params, batches, labels=None, sync_every=8):
    from early_exit.config import policy_from_params
    pol = policy_from_params("conf-static", params)
    model.early_stop_strategy = pol
    model.debug = True

    def run(x):
        return model.forward_stream_ragged(x, early_stop=True,
                                           sync_every=sync_every)

    run(batches[0][0])
    torch.cuda.synchronize()
    ps, ss = [], []
    t0 = time.perf_counter()
    for x, _ in batches:
        final, info = run(x)
        ps.append(final.argmax(-1).cpu())
        ss.append(info["stop_step"].cpu())
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    n = sum(x.shape[0] for x, _ in batches)
    res = {
        "latency_ms_per_sample": round(dt * 1000.0 / max(n, 1), 4),
        "n": n,
    }
    if labels is not None:
        pred = torch.cat(ps)
        y = labels if isinstance(labels, torch.Tensor) else torch.cat(labels)
        res["runtime_exit_acc"] = round(float(pred.eq(y).float().mean() * 100), 4)
        res["runtime_mean_steps"] = round(
            float((torch.cat(ss) + 1).float().mean()), 3)
    return res


def latency_batches(cfg, split, data_dir, B, max_samples, seed=0):
    loader = make_loader(cfg, split=split, data_dir=data_dir, batch_size=B,
                         num_workers=0, max_samples=max_samples, seed=seed)
    xs, ys = [], []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    return list(zip(xs, ys)), torch.cat(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(PRESETS), default="cic_packet")
    ap.add_argument("--data-dir", default="/root/autodl-tmp/datasets/NetMamba")
    ap.add_argument("--variants", default="ptq_w4a6,qat_w4a6")
    ap.add_argument("--skip-fp", action="store_true")
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--batch-sizes", default="1,8,32")
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--latency-samples", type=int, default=512)
    ap.add_argument("--trace-batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    exp = PRESETS[args.dataset]["exp"]
    device = args.device
    cfg = load_cfg(exp)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    batches_sizes = [int(b) for b in args.batch_sizes.split(",")]
    res = {"dataset": args.dataset, "exp": exp, "eps": args.eps,
           "chunk_size": args.chunk_size, "latency_samples": args.latency_samples,
           "models": {}}
    print(f"[dataset] {args.dataset} exp={exp}", flush=True)

    def trace_loader(split):
        return make_loader(cfg, split=split, data_dir=args.data_dir,
                           batch_size=args.trace_batch_size, num_workers=4,
                           max_samples=None, seed=0)

    def add_model(name, model, mode, runtime_kind, valid_tr, test_tr):
        L = int(valid_tr["conf"].shape[1])
        valid_tr = {k: v.to(device) for k, v in valid_tr.items()}
        test_tr = {k: v.to(device) for k, v in test_tr.items()}
        params, vm, feasible = search_conf_static(valid_tr, L, args.eps)
        tm = eval_policy(
            StaticConfidenceStepExit(**params), test_tr, L)
        gate_len = max(0, int(math.ceil(params["rho_min"] * L)) - 1)
        row = {
            "mode": mode,
            "runtime": runtime_kind,
            "chunk_size": args.chunk_size,
            "gate_len": gate_len,
            "valid_policy_feasible": feasible,
            "valid": vm,
            "test": tm,
            "policy": params,
            "batches": {},
        }
        print(json.dumps({"model": name, "policy": params,
                          "valid": vm, "test": tm,
                          "gate_len": gate_len}, ensure_ascii=False), flush=True)
        for B in batches_sizes:
            batches, labels = latency_batches(
                cfg, "test", args.data_dir, B, args.latency_samples, seed=0)
            batches = [(x.to(device), y) for x, y in batches]
            if runtime_kind == "quant":
                r = runtime_quant(
                    model, mode, params, batches, device,
                    args.chunk_size, (1, 2, 4, 8, 16, 32), gate_len, labels)
            else:
                r = runtime_fp(model, params, batches, labels)
            row["batches"][str(B)] = r
            print(json.dumps({"model": name, "B": B, **r},
                             ensure_ascii=False), flush=True)
        res["models"][name] = row
        return row

    # FP（无量化全精度）
    if not args.skip_fp:
        fp_model, _ = build_fp(exp, device)
        valid_fp = collect_traces(fp_model, trace_loader("valid"), device)
        test_fp = collect_traces(fp_model, trace_loader("test"), device)
        add_model("FP", fp_model, "fp", "fp", valid_fp, test_fp)
        del fp_model, valid_fp, test_fp
        torch.cuda.empty_cache()

    # PTQ / QAT quant-fake + quant-true
    for variant in variants:
        tag = {"ptq_w4a6": "PTQ-W4A6", "ptq_int8": "PTQ-INT8",
               "qat_w4a6": "QAT-W4A6"}[variant]
        for true in (False, True):
            name = f"{tag}-{'true' if true else 'fake'}"
            model, _ = build_quant(exp, cfg, args.dataset, variant, true,
                                   device, args.data_dir)
            valid_tr = collect_traces(model, trace_loader("valid"), device)
            test_tr = collect_traces(model, trace_loader("test"), device)
            mode = "int8" if true else "fp32_fake"
            add_model(name, model, mode, "quant", valid_tr, test_tr)
            del model, valid_tr, test_tr
            torch.cuda.empty_cache()

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"[Saved] {args.out}")
    return res


if __name__ == "__main__":
    main()
