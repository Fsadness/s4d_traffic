#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Phase B2：B0/B1 kernel 接入整模型 forward 的精度与时延对比。

fake 模型（PTQ/QAT）保持原样；backend 用自定义 kernel 替换每层 SSM 递推，
层尾（D/激活/Conv/GLU/LN/池化/decoder）仍 PyTorch。

用法：
    python scripts/quant/b2_eval.py --source <exp> --quant-ckpt <quant_best.pth> \
        --data-dir <data> --split test --batch-sizes 1,8,32 --device cuda
"""

import argparse
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

from fast_exit.quant_convert import build_quant_source_model  # noqa: E402
from quant.data import load_experiment_config, make_loader  # noqa: E402
from quant.int_backend import (  # noqa: E402
    CudaRecurrenceBackend, mode_path_name,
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
def eval_preds(fn, loader, device):
    ps, ys = [], []
    for x, y in loader:
        logits = fn(x.to(device, non_blocking=True))
        ps.append(logits.argmax(-1).cpu())
        ys.append(y)
    return torch.cat(ps), torch.cat(ys)


def _time(fn, batches, warmup=3, repeats=10):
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
    ap.add_argument("--batch-sizes", default="1,8,32")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--max-batches", type=int, default=2)
    ap.add_argument("--modes", default="fp32_state,fp32_fake,int8",
                    help="内部模式；统一路径名：fp32_state=quant-fp32-state, "
                         "fp32_fake=quant-fake, int8=quant-true；旧 fp32 仍兼容")
    ap.add_argument("--clip", type=float, default=None,
                    help="quant-true/quant-fp32-state clip(±c)；默认 cfg.state_clip；0=关闭")
    ap.add_argument("--fixed-point-bits", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = args.device
    model = build_model(args, device)
    cfg = load_experiment_config(args.source)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    backends = {}
    for mode in modes:
        be = CudaRecurrenceBackend(model, mode=mode, clip=args.clip,
                                   fixed_point_bits=(args.fixed_point_bits or None))
        backends[mode] = be
        print(f"[backend] {mode_path_name(mode)} ({mode}): {be.describe()}",
              flush=True)

    # ---- accuracy ----
    loader = make_loader(cfg, split=args.split, data_dir=args.data_dir,
                         batch_size=max(32, 64), num_workers=4,
                         max_samples=(args.max_samples or None), seed=0)
    fake_pred, y = eval_preds(lambda x: model(x), loader, device)
    fake_acc = float(fake_pred.eq(y).float().mean() * 100)
    acc_rows = {"fake_acc": round(fake_acc, 4), "n": int(y.numel())}
    print(f"[acc] quant-fake (eager)={fake_acc:.2f}% n={y.numel()}", flush=True)
    for mode in modes:
        pred, _ = eval_preds(backends[mode].forward_logits, loader, device)
        acc = float(pred.eq(y).float().mean() * 100)
        agree = float(pred.eq(fake_pred).float().mean() * 100)
        acc_rows[mode] = {"acc": round(acc, 4),
                          "delta_pp": round(acc - fake_acc, 4),
                          "agree_fake": round(agree, 4)}
        print(f"[acc] {mode_path_name(mode)} ({mode}): acc={acc:.2f}% "
              f"delta={acc-fake_acc:+.2f}pp "
              f"agree={agree:.2f}%", flush=True)

    # ---- latency ----
    lat = []
    for B in [int(x) for x in args.batch_sizes.split(",")]:
        bloader = make_loader(cfg, split=args.split, data_dir=args.data_dir,
                              batch_size=B, num_workers=0,
                              max_samples=B * args.max_batches, seed=0)
        batches = [x.to(device) for x, _ in bloader if x.size(0) == B]
        if not batches:
            continue
        L = batches[0].shape[1]
        row = {"batch_size": B, "seq_len": L}
        row["fake_ms_per_batch"] = _time(lambda x: model(x), batches,
                                         args.warmup, args.repeats)
        row["fake_ms_per_sample"] = row["fake_ms_per_batch"] / B
        row["fake_us_per_step"] = row["fake_ms_per_batch"] * 1000.0 / L
        for mode in modes:
            t = _time(backends[mode].forward_logits, batches,
                      args.warmup, args.repeats)
            row[f"{mode}_ms_per_batch"] = t
            row[f"{mode}_ms_per_sample"] = t / B
            row[f"{mode}_us_per_step"] = t * 1000.0 / L
            row[f"{mode}_vs_fake"] = t / max(row["fake_ms_per_batch"], 1e-12)
        lat.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    out = {"source": os.path.abspath(args.source), "split": args.split,
           "accuracy": acc_rows, "latency": lat}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"[Saved] {args.out}")
    return out


if __name__ == "__main__":
    main()
