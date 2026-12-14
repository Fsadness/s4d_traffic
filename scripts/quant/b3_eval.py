#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Phase B3：B2 backend 的 CUDA Graph + chunked early-exit 评估。

- graph：固定 (B,L) 的整模型 B2 forward CUDA Graph vs eager（B=1/8/32）
- early：chunked kernel（状态输入/输出）+ 逐 token 策略 + active batch 压缩；
  对比 chunked int8 与 chunked fake 的精度/步数/时延。

用法：
    python scripts/quant/b3_eval.py --source <exp> --quant-ckpt <quant_best.pth> \
        --data-dir <data> --split test --task both --device cuda
"""

import argparse
import json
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
    ChunkedRecurrenceBackend,
    CudaGraphBackend,
    CudaRecurrenceBackend,
)
from quant.model import load_quant_checkpoint  # noqa: E402


def build_model(args, device):
    if args.quant_ckpt:
        m = load_quant_checkpoint(args.quant_ckpt, map_location=device,
                                  streaming=False)
    else:
        m, _, _ = build_quant_source_model(
            args.source, ptq_json=args.ptq_json, ptq_label=args.ptq_label,
            fp_ckpt=args.fp_ckpt, data_dir=args.data_dir, device=device,
        )
        m.streaming = False
    m.eval(); m.set_quantization(True); m.set_observing(False)
    m.prepare_for_inference()
    return m


@torch.no_grad()
def full_preds(model_or_fn, batches, device):
    ps, ys = [], []
    for x, y in batches:
        logits = model_or_fn(x)
        ps.append(logits.argmax(-1).cpu())
        ys.append(y)
    return torch.cat(ps), torch.cat(ys)


@torch.no_grad()
def run_early(model, backend, batches, device, family, params, chunk):
    # 预热一次（不计入），避免首个 batch 的冷启动影响时延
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


@torch.no_grad()
def _time_batches(fn, batches, warmup, repeats):
    for x in batches[:warmup]:
        fn(x)
    torch.cuda.synchronize()
    ts = []
    for _ in range(repeats):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for x in batches:
            fn(x)
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) / max(len(batches), 1))
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--quant-ckpt", default=None)
    ap.add_argument("--ptq-json", default=None)
    ap.add_argument("--ptq-label", default=None)
    ap.add_argument("--fp-ckpt", default=None)
    ap.add_argument("--data-dir", default="/root/autodl-tmp/datasets/NetMamba")
    ap.add_argument("--split", choices=["valid", "test"], default="test")
    ap.add_argument("--task", choices=["both", "early", "graph"], default="both")
    ap.add_argument("--modes", default="fp32_fake,int8",
                    help="内部 mode：fp32_fake=quant-fake，int8=quant-true")
    ap.add_argument("--chunk-size", type=int, default=16)
    ap.add_argument("--early-batch-size", type=int, default=32)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--policy-family", default="conf-static")
    ap.add_argument("--policy-params",
                    default='{"tau":0.999,"patience":2,"rho_min":0.2,"rho_max":1.0}')
    ap.add_argument("--batch-sizes", default="1,8,32")
    ap.add_argument("--max-batches", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--clip", type=float, default=None)
    ap.add_argument("--fixed-point-bits", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = args.device
    model = build_model(args, device)
    cfg = load_experiment_config(args.source)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    policy_params = json.loads(args.policy_params or "{}")
    res = {"source": os.path.abspath(args.source), "split": args.split,
           "chunk_size": args.chunk_size, "policy": args.policy_family,
           "policy_params": policy_params}

    # ---------------- early exit ----------------
    if args.task in ("both", "early"):
        loader = make_loader(
            cfg, split=args.split, data_dir=args.data_dir,
            batch_size=args.early_batch_size, num_workers=4,
            max_samples=(args.max_samples or None), seed=0,
        )
        batches = [(x.to(device), y) for x, y in loader]
        fake_pred, y = full_preds(lambda x: model(x), batches, device)
        full_acc = float(fake_pred.eq(y).float().mean() * 100)
        L = int(batches[0][0].shape[1])
        early_rows = {"n": int(y.numel()), "full_acc": round(full_acc, 4),
                      "modes": {}}
        for mode in modes:
            be = ChunkedRecurrenceBackend(
                model, mode=mode, clip=args.clip, chunk_size=args.chunk_size,
                fixed_point_bits=(args.fixed_point_bits or None))
            print(f"[early] {mode}: {be.describe()}", flush=True)
            pred, steps, comp, yy, dt = run_early(
                model, be, batches, device, args.policy_family,
                policy_params, args.chunk_size)
            acc = float(pred.eq(yy).float().mean() * 100)
            row = {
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
            early_rows["modes"][mode] = row
            print(json.dumps({"mode": mode, **row}, ensure_ascii=False), flush=True)
        res["early"] = early_rows

    # ---------------- CUDA Graph full model ----------------
    if args.task in ("both", "graph"):
        graph_rows = []
        for B in [int(v) for v in args.batch_sizes.split(",")]:
            bloader = make_loader(
                cfg, split=args.split, data_dir=args.data_dir, batch_size=B,
                num_workers=0, max_samples=B * args.max_batches, seed=0)
            batches = [x.to(device) for x, _ in bloader if x.size(0) == B]
            if not batches:
                continue
            L = int(batches[0].shape[1])
            d_in = int(batches[0].shape[2])
            row = {"batch_size": B, "seq_len": L}
            row["fake_eager_ms_per_batch"] = _time_batches(
                lambda x: model(x), batches, args.warmup, args.repeats)
            for mode in modes:
                be = CudaRecurrenceBackend(
                    model, mode=mode, clip=args.clip,
                    fixed_point_bits=(args.fixed_point_bits or None))
                t_e = _time_batches(be.forward_logits, batches,
                                    args.warmup, args.repeats)
                g = CudaGraphBackend(be, batch_size=B, seq_len=L,
                                     d_input=d_in, device=device)
                t_g = _time_batches(g.predict, batches, args.warmup, args.repeats)
                row[f"{mode}_eager_ms"] = t_e
                row[f"{mode}_graph_ms"] = t_g
                row[f"{mode}_graph_error"] = g.graph_error
                row[f"{mode}_graph_backend"] = g.backend_kind
                row[f"{mode}_eager_vs_fake"] = t_e / max(row["fake_eager_ms_per_batch"], 1e-12)
                row[f"{mode}_graph_vs_fake"] = t_g / max(row["fake_eager_ms_per_batch"], 1e-12)
            graph_rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        res["graph"] = graph_rows

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"[Saved] {args.out}")
    return res


if __name__ == "__main__":
    main()
