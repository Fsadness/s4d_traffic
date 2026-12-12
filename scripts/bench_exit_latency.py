#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""bench_exit_latency.py — 真实延迟：conv 全段 / recurrent 全段 / early-exit。

三个对照必须同时报：
  1. conv 全段（端到端部署基线）
  2. recurrent 全段（流式基线）
  3. early-exit（batch=1 与 ragged batching）

关键量：
  break_even_steps = T_conv_per_sample / (T_recurrent_per_sample / L)
  若 early-exit 的平均步数大于它，则相对 conv 全段没有延迟收益。

用法：
    python scripts/bench_exit_latency.py <exp_dir> --split valid --max-samples 256 \
        --batch-sizes 1 8 32 64 --exit-policy conf-annealed \
        --tau-hi 0.999 --tau-lo 0.99 --gamma 2.0 --patience 2 --rho-min 0.6
"""

import argparse
import json
import os
import statistics
import sys
import time

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from datasets.dataloader import build_loaders  # noqa: E402
from datasets.specs import infer_d_input  # noqa: E402
from engine.checkpoint import load_fp_checkpoint  # noqa: E402
from models.networks.s4d_classification import Model  # noqa: E402
from policies import build_exit_policy, build_policy_from_args  # noqa: E402


def build_model(cfg, d_input, n_classes, device, kind, policy, debug=False):
    streaming = kind != "conv"
    model = Model(
        d_input=d_input, d_output=n_classes, d_model=cfg.d_model,
        n_layers=cfg.n_layers, dropout=cfg.dropout, prenorm=cfg.prenorm,
        lr=cfg.lr, kernel_type="conv" if kind == "conv" else "recurrent",
        streaming=streaming,
        early_stop_strategy=policy if streaming else None,
        debug=debug, record_history=False,
    )
    model, _ = load_fp_checkpoint(model, os.path.join(cfg._exp_dir, "best.pth"),
                                  device=device, strict=True)
    model.eval()
    return model


def make_batches(x, bs):
    if bs > x.size(0):
        return []
    n = (x.size(0) // bs) * bs
    return [x[i:i + bs] for i in range(0, n, bs)]


def time_cuda(fn, batches, warmup, repeats):
    if not batches:
        return float("nan")
    for b in batches[:1]:
        fn(b)
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for b in batches:
            fn(b)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def time_cpu(fn, batches, warmup, repeats):
    if not batches:
        return float("nan")
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for b in batches:
            fn(b)
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir")
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--max-samples", type=int, default=256)
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 32, 64])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--exit-policy", default="conf-static",
                    choices=["none", "conf-static", "margin-static", "combo-static",
                             "conf-annealed", "conf-3stage"])
    ap.add_argument("--tau", type=float, default=0.999)
    ap.add_argument("--tau-margin", type=float, default=0.8)
    ap.add_argument("--tau-conf", type=float, default=0.98)
    ap.add_argument("--tau-hi", type=float, default=0.999)
    ap.add_argument("--tau-lo", type=float, default=0.95)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--rho-min", type=float, default=0.10)
    ap.add_argument("--rho-max", type=float, default=1.0)
    ap.add_argument("--stable-pred", action="store_true")
    ap.add_argument("--sync-every", type=int, default=8,
                    help="ragged batching 每 k 步同步/压缩一次（1=严格逐步）")
    args = ap.parse_args()

    exp_dir = os.path.abspath(args.exp_dir)
    with open(os.path.join(exp_dir, "config.yaml"), "r", encoding="utf-8") as f:
        cfg = argparse.Namespace(**yaml.safe_load(f))
    cfg.mode = "finetune"
    cfg.batch_size = 64
    cfg.num_workers = 0
    cfg._exp_dir = exp_dir
    if not hasattr(cfg, "tokenizer"):
        cfg.tokenizer = "pixel"

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    bundle = build_loaders(cfg, splits=(args.split,),
                           max_samples=args.max_samples)[args.split]
    d_input = infer_d_input(cfg)

    xs = []
    with torch.no_grad():
        for x, _ in bundle.loader:
            xs.append(x)
            if sum(t.size(0) for t in xs) >= args.max_samples:
                break
    x = torch.cat(xs, dim=0)[: args.max_samples].to(device)
    n = x.size(0)
    L = x.size(1)
    print(f"[info] {cfg.dataset}/{getattr(cfg, 'tokenizer', 'pixel')} "
          f"split={args.split} n={n} L={L} device={device}")

    policy = build_policy_from_args(args)
    if policy is None:
        policy = build_exit_policy("none")
    print(f"[policy] {policy.describe()}")

    conv = build_model(cfg, d_input, bundle.num_classes, device, "conv", None)
    rec = build_model(cfg, d_input, bundle.num_classes, device, "recur", None)
    pol = build_model(cfg, d_input, bundle.num_classes, device, "recur", policy)

    rows = []
    for bs in args.batch_sizes:
        batches = make_batches(x, bs)
        if not batches:
            continue
        n_used = sum(b.size(0) for b in batches)
        timer = time_cuda if device == "cuda" else time_cpu

        t_conv = timer(lambda b: conv(b), batches, args.warmup, args.repeats)
        # recurrent 全段用无同步的精确逐步路径，代表“不做早退时”的最小递推开销
        t_rec = timer(lambda b: rec.forward_step_logits(b), batches,
                      args.warmup, args.repeats)
        t_pol = timer(lambda b: pol.forward_stream_ragged(b, sync_every=args.sync_every),
                      batches, args.warmup, args.repeats)

        # 平均步数（只跑一遍）
        steps = 0
        with torch.no_grad():
            for b in batches:
                pol.forward_stream_ragged(b, sync_every=args.sync_every)
                steps += int((pol._stop_step + 1).sum().item())
        avg_steps = steps / n_used

        conv_ms = t_conv / n_used
        rec_ms = t_rec / n_used
        pol_ms = t_pol / n_used
        c_step_us = rec_ms * 1000.0 / L
        break_even = conv_ms / max(c_step_us / 1000.0, 1e-12)
        rows.append(dict(
            exp_dir=exp_dir, dataset=cfg.dataset,
            tokenizer=getattr(cfg, "tokenizer", "pixel"),
            split=args.split, batch_size=bs, n=n_used, L=L,
            policy=policy.describe(), avg_steps=round(avg_steps, 3),
            work_pct=round(100.0 * avg_steps / L, 3),
            conv_ms_per_sample=round(conv_ms, 4),
            recurrent_ms_per_sample=round(rec_ms, 4),
            policy_ms_per_sample=round(pol_ms, 4),
            speedup_vs_conv=round(conv_ms / max(pol_ms, 1e-12), 3),
            speedup_vs_recurrent=round(rec_ms / max(pol_ms, 1e-12), 3),
            c_step_us=round(c_step_us, 4),
            break_even_steps=round(break_even, 1),
        ))
        print(f"bs={bs:3d} steps={avg_steps:7.1f} ({100*avg_steps/L:5.1f}%) "
              f"conv={conv_ms:7.3f} rec={rec_ms:7.3f} pol={pol_ms:7.3f} ms/sample "
              f"speedup conv={conv_ms/max(pol_ms,1e-12):.2f}x rec={rec_ms/max(pol_ms,1e-12):.2f}x "
              f"break_even={break_even:.0f}")

    out_dir = args.out_dir or os.path.join(exp_dir, "exit_latency")
    os.makedirs(out_dir, exist_ok=True)
    import csv
    path = os.path.join(out_dir, "latency.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, "latency.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"[saved] {path}")


if __name__ == "__main__":
    main()
