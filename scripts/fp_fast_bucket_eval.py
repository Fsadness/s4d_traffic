#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""FP fast 的 batch / bucket CUDA Graph 评估。

复用 `fast_exit.FastBucketExitModel`（内部为每个 bucket 构造
`FastS4DExitModel(batch_size=B)`，并复用 `GraphStepper._ensure_graph` 捕获单步图）。

对比三种运行方式：
- batch_noexit：固定 batch B，policy=none，全段图；
- batch_exit：固定 batch B，早退策略，但不切 bucket（无法因退出减少 batch）；
- bucket_exit：active batch 桶图 + 早退策略，按最小可用 bucket 切换。

默认使用 B5 在 valid 上标定的 FP 策略（CIC: tau=.9995,n=1,rho=.25；
Android: tau=.9,n=1,rho=.1）。
"""

import argparse
import json
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

from fast_exit.bucket import FastBucketExitModel  # noqa: E402
from fast_exit.convert import convert_fast_model  # noqa: E402
from fast_exit.model import FastS4DExitModel  # noqa: E402
from quant.data import load_experiment_config, make_loader  # noqa: E402

torch.multiprocessing.set_sharing_strategy("file_system")

PRESETS = {
    "cic_packet": {
        "exp": "/root/autodl-tmp/experiments/packet/s4d_classification/20261029_035428",
        "policy": {"tau": 0.9995, "patience": 1, "rho_min": 0.25, "rho_max": 1.0},
    },
    "and_packet": {
        "exp": "/root/autodl-tmp/experiments/android_packet/s4d_classification/20261029_054705",
        "policy": {"tau": 0.9, "patience": 1, "rho_min": 0.1, "rho_max": 1.0},
    },
}


def load_payload(args, exp, policy):
    if args.fast and os.path.isfile(args.fast):
        payload = torch.load(args.fast, map_location="cpu")
    else:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"family": "conf-static", "params": policy}, f)
            pj = f.name
        out = args.fast_out or os.path.join(
            tempfile.gettempdir(), f"fp_fast_{args.dataset}.pth")
        try:
            payload, _ = convert_fast_model(
                exp, out, policy_json=pj, backend="pytorch",
                device=args.device)
        finally:
            os.unlink(pj)
    return payload


def make_payloads(payload, policy):
    p_none = dict(payload)
    p_none["exit_policy"] = {"family": "none", "params": {}}
    p_exit = dict(payload)
    p_exit["exit_policy"] = {"family": "conf-static", "params": dict(policy)}
    return p_none, p_exit


def load_batches(cfg, data_dir, B, max_samples):
    loader = make_loader(cfg, split="test", data_dir=data_dir, batch_size=B,
                         num_workers=0, max_samples=max_samples, seed=0)
    xs, ys = [], []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    return [(x, y) for x, y in zip(xs, ys)], torch.cat(ys)


@torch.no_grad()
def run_model(model, batches, labels, warmup=1):
    model.predict(batches[0][0])
    torch.cuda.synchronize()
    ps, ss = [], []
    t0 = time.perf_counter()
    for x, _ in batches:
        final, info = model.predict(x)
        ps.append(final.argmax(-1).cpu())
        ss.append(info["steps"].cpu())
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    n = sum(x.shape[0] for x, _ in batches)
    pred = torch.cat(ps)
    steps = torch.cat(ss)
    return {
        "latency_ms_per_sample": round(dt * 1000.0 / max(n, 1), 4),
        "n": n,
        "acc": round(float(pred.eq(labels).float().mean() * 100), 4),
        "mean_steps": round(float(steps.float().mean()), 3),
        "pred": pred,
        "steps": steps,
    }


@torch.no_grad()
def parity_check(payload, policy, batches, device, chunk_size=32):
    """B=8 bucket 结果 vs 逐样本 B=1 fast 结果（数值/步数一致）。"""
    if not batches:
        return None
    x = batches[0][0][:8]
    x1 = FastS4DExitModel(payload, device=device, backend="cuda_graph",
                          batch_size=1)
    bucket = FastBucketExitModel(payload, device=device,
                                 buckets=(1, 2, 4, 8, 16, 32),
                                 chunk_size=chunk_size)
    finals, stops = [], []
    for i in range(x.shape[0]):
        f, info = x1.predict(x[i:i + 1])
        finals.append(f)
        s = info["steps"]
        stops.append(int(s) if not torch.is_tensor(s) else int(s.item()))
    f8, info8 = bucket.predict(x)
    fd = float((torch.cat(finals) - f8).abs().max().item())
    s8 = [int(v) for v in info8["steps"].tolist()]
    return {"max_abs_diff": fd, "stop_match": stops == s8,
            "b1_steps": stops, "b8_steps": s8}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(PRESETS), default="cic_packet")
    ap.add_argument("--data-dir", default="/root/autodl-tmp/datasets/NetMamba")
    ap.add_argument("--fast", default=None)
    ap.add_argument("--fast-out", default=None)
    ap.add_argument("--batch-sizes", default="1,8,32")
    ap.add_argument("--latency-samples", type=int, default=512)
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--buckets", default="1,2,4,8,16,32")
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--rho-min", type=float, default=None)
    ap.add_argument("--full-eval", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    preset = PRESETS[args.dataset]
    exp = preset["exp"]
    policy = dict(preset["policy"])
    if args.tau is not None:
        policy["tau"] = args.tau
    if args.patience is not None:
        policy["patience"] = args.patience
    if args.rho_min is not None:
        policy["rho_min"] = args.rho_min
    cfg = load_experiment_config(exp)
    payload = load_payload(args, exp, policy)
    payload_none, payload_exit = make_payloads(payload, policy)
    buckets = sorted(int(b) for b in args.buckets.split(","))
    res = {"dataset": args.dataset, "exp": exp, "policy": policy,
           "chunk_size": args.chunk_size, "buckets": buckets,
           "latency_samples": args.latency_samples, "modes": {}}
    print(json.dumps({"dataset": args.dataset, "policy": policy,
                      "L": int(payload["config"]["seq_len"]),
                      "chunk_size": args.chunk_size}, ensure_ascii=False),
          flush=True)

    # parity (B=8 vs per-sample B=1)
    pbatches, _ = load_batches(cfg, args.data_dir, 8, min(8, args.latency_samples))
    parity = parity_check(payload_exit, policy, pbatches, args.device,
                          chunk_size=args.chunk_size)
    res["parity"] = parity
    print(json.dumps({"parity": parity}, ensure_ascii=False), flush=True)

    for B in [int(b) for b in args.batch_sizes.split(",")]:
        batches, labels = load_batches(cfg, args.data_dir, B,
                                       args.latency_samples)
        batches = [(x.to(args.device), y) for x, y in batches]
        row = {}
        # batch no early exit
        m = FastBucketExitModel(payload_none, device=args.device,
                                buckets=(B,), chunk_size=args.chunk_size)
        r = run_model(m, batches, labels)
        row["batch_noexit"] = {k: v for k, v in r.items()
                               if k not in ("pred", "steps")}
        # fixed-batch early exit (no bucket switching)
        m = FastBucketExitModel(payload_exit, device=args.device,
                                buckets=(B,), chunk_size=args.chunk_size)
        r = run_model(m, batches, labels)
        row["batch_exit"] = {k: v for k, v in r.items()
                             if k not in ("pred", "steps")}
        # active-batch bucket graph
        m = FastBucketExitModel(payload_exit, device=args.device,
                                buckets=buckets, chunk_size=args.chunk_size)
        r = run_model(m, batches, labels)
        row["bucket_exit"] = {k: v for k, v in r.items()
                              if k not in ("pred", "steps")}
        res["modes"][str(B)] = row
        print(json.dumps({"B": B, **row}, ensure_ascii=False), flush=True)

    if args.full_eval:
        fb, fl = load_batches(cfg, args.data_dir, 32, None)
        fb = [(x.to(args.device), y) for x, y in fb]
        m = FastBucketExitModel(payload_exit, device=args.device,
                                buckets=buckets, chunk_size=args.chunk_size)
        r = run_model(m, fb, fl)
        res["full_eval_b32"] = {k: v for k, v in r.items()
                                if k not in ("pred", "steps")}
        print(json.dumps({"full_eval_b32": res["full_eval_b32"]},
                         ensure_ascii=False), flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"[Saved] {args.out}")


if __name__ == "__main__":
    main()
