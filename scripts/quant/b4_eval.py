#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Phase B4：chunked early-exit 的 bucket CUDA Graph 对照。

对比同一 policy/chunk 下：
  - eager chunked（B3 ChunkedRecurrenceBackend）
  - bucket-graph chunked（B4 ChunkGraphEarlyExit）
  - int8 vs fp32_fake

用法：
    python scripts/quant/b4_eval.py --source <exp> --quant-ckpt <quant_best.pth> \
        --data-dir <data> --split test --chunk-size 32 --early-batch-size 32
"""

import argparse
import json
import math
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

from fast_exit.quant_convert import build_quant_source_model  # noqa: E402
from quant.data import load_experiment_config, make_loader  # noqa: E402
from quant.int_backend import (  # noqa: E402
    ChunkGraphEarlyExit,
    ChunkedRecurrenceBackend,
)
from quant.model import load_quant_checkpoint  # noqa: E402


def build_model(args, device):
    if args.quant_ckpt:
        m = load_quant_checkpoint(args.quant_ckpt, map_location=device,
                                  streaming=False)
    else:
        m, _, _ = build_quant_source_model(
            args.source, ptq_json=args.ptq_json, ptq_label=args.ptq_label,
            fp_ckpt=args.fp_ckpt, data_dir=args.data_dir, device=device)
        m.streaming = False
    m.eval(); m.set_quantization(True); m.set_observing(False)
    m.prepare_for_inference()
    return m


@torch.no_grad()
def run_batches(backend, batches, family, params, chunk):
    backend.forward_early(batches[0][0], family=family, params=params,
                          chunk_size=chunk)
    torch.cuda.synchronize()
    ps, ss, cs, ys = [], [], [], []
    t0 = time.perf_counter()
    for x, y in batches:
        out = backend.forward_early(x, family=family, params=params,
                                    chunk_size=chunk)
        ps.append(out["final_logits"].argmax(-1).cpu())
        ss.append(out["steps"].cpu())
        cs.append(out["computed_steps"].cpu())
        ys.append(y)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return (torch.cat(ps), torch.cat(ss), torch.cat(cs), torch.cat(ys), dt)


def metrics(pred, steps, comp, y, L, full_acc, fake_pred, dt):
    acc = float(pred.eq(y).float().mean() * 100)
    return {
        "exit_acc": round(acc, 4),
        "delta_pp": round(acc - full_acc, 4),
        "agree_fake": round(float(pred.eq(fake_pred).float().mean() * 100), 4),
        "mean_steps": round(float(steps.float().mean()), 3),
        "p95_steps": round(float(torch.quantile(steps.float(), 0.95)), 3),
        "mean_computed_steps": round(float(comp.float().mean()), 3),
        "work_pct_policy": round(100.0 * float(steps.float().mean()) / L, 3),
        "work_pct_computed": round(100.0 * float(comp.float().mean()) / L, 3),
        "early_exit_ratio": round(float((steps < L).float().mean() * 100), 3),
        "latency_ms_per_sample": round(dt * 1000.0 / max(len(y), 1), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--quant-ckpt", default=None)
    ap.add_argument("--ptq-json", default=None)
    ap.add_argument("--ptq-label", default=None)
    ap.add_argument("--fp-ckpt", default=None)
    ap.add_argument("--data-dir", default="/root/autodl-tmp/datasets/NetMamba")
    ap.add_argument("--split", choices=["valid", "test"], default="test")
    ap.add_argument("--modes", default="fp32_fake,int8",
                    help="内部 mode：fp32_fake=quant-fake，int8=quant-true")
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--early-batch-size", type=int, default=32)
    ap.add_argument("--buckets", default="1,2,4,8,16,32")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--policy-family", default="conf-static")
    ap.add_argument("--policy-params",
                    default='{"tau":0.999,"patience":2,"rho_min":0.2,"rho_max":1.0}')
    ap.add_argument("--clip", type=float, default=None)
    ap.add_argument("--fixed-point-bits", type=int, default=0)
    ap.add_argument("--gate-len", type=int, default=-1,
                    help="-1=按 policy rho_min 自动取 t_min-1；0=不分 prefix")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = args.device
    model = build_model(args, device)
    cfg = load_experiment_config(args.source)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    policy_params = json.loads(args.policy_params or "{}")
    buckets = sorted(int(b) for b in args.buckets.split(","))
    if args.early_batch_size not in buckets:
        buckets = sorted(set(buckets) | {args.early_batch_size})

    loader = make_loader(
        cfg, split=args.split, data_dir=args.data_dir,
        batch_size=args.early_batch_size, num_workers=4,
        max_samples=(args.max_samples or None), seed=0)
    batches = [(x.to(device), y) for x, y in loader]
    L = int(batches[0][0].shape[1])
    gate_len = args.gate_len
    if gate_len < 0:
        if args.policy_family == "conf-static":
            t_min = max(1, int(math.ceil(
                float(policy_params.get("rho_min", 0.1)) * L)))
            gate_len = max(0, t_min - 1)
        else:
            gate_len = 0
    with torch.no_grad():
        fp, y = [], []
        for x, yy in batches:
            fp.append(model(x).argmax(-1).cpu()); y.append(yy)
        fake_pred = torch.cat(fp); y = torch.cat(y)
    full_acc = float(fake_pred.eq(y).float().mean() * 100)
    res = {"source": os.path.abspath(args.source), "split": args.split,
           "n": int(y.numel()), "full_acc": round(full_acc, 4),
           "chunk_size": args.chunk_size, "policy": args.policy_family,
           "policy_params": policy_params, "buckets": buckets, "modes": {}}
    res["gate_len"] = gate_len
    print(f"[data] n={y.numel()} L={L} fake_full_acc={full_acc:.2f}%", flush=True)
    for mode in modes:
        be = ChunkedRecurrenceBackend(
            model, mode=mode, clip=args.clip, chunk_size=args.chunk_size,
            fixed_point_bits=(args.fixed_point_bits or None))
        print(f"[backend] {mode}: {be.describe()}", flush=True)
        row = {}
        # eager chunked
        pred, steps, comp, _, dt = run_batches(
            be, batches, args.policy_family, policy_params, args.chunk_size)
        row["eager"] = metrics(pred, steps, comp, y, L, full_acc, fake_pred, dt)
        print(json.dumps({"mode": mode, "variant": "eager",
                          **row["eager"]}, ensure_ascii=False), flush=True)
        # bucket graph
        t_cap = time.perf_counter()
        ge = ChunkGraphEarlyExit(be, buckets=buckets, warmup=2,
                                 gate_len=gate_len)
        row["graph_capture_s"] = round(time.perf_counter() - t_cap, 3)
        row["graph_errors"] = {str(k): v for k, v in
                               ge.recs.items() if v.get("error")}
        pred, steps, comp, _, dt = run_batches(
            ge, batches, args.policy_family, policy_params, args.chunk_size)
        row["graph"] = metrics(pred, steps, comp, y, L, full_acc, fake_pred, dt)
        print(json.dumps({"mode": mode, "variant": "graph",
                          **row["graph"],
                          "capture_s": row["graph_capture_s"],
                          "graph_errors": row["graph_errors"]},
                         ensure_ascii=False), flush=True)
        res["modes"][mode] = row
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"[Saved] {args.out}")


if __name__ == "__main__":
    main()
