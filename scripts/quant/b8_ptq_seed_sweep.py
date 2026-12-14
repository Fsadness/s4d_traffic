#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""B8：CIC packet 三个训练 seed 的 PTQ 位宽扫描（基线 INT16）。

每次仅改变一个参数组，其余参数组保持 INT16：
  A、B、C、D、state x、activation act、other 非 SSM 权重
  × {INT8, INT6, INT4, INT2}
另有全 INT16 基线。

PTQ 协议与仓库既有 PTQ 一致：
  per-head、asymmetric、static、percentile=99.999、GELU（不使用 qGELU）、
  param_mode=continuous、state_clip=50、valid 4×32=128 样本校准。
测试使用固定 512 样本子集（test seed=0）；三个模型 seed 共用同一
测试/校准子集，以隔离训练 seed 的影响。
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

from quant import QuantConfig  # noqa: E402
from quant.calibrate import calibrate_model  # noqa: E402
from quant.data import load_experiment_config, make_loader  # noqa: E402
from quant.evaluate import evaluate  # noqa: E402
from quant.model import build_quant_model  # noqa: E402

SEEDS = {
    0: "/root/autodl-tmp/experiments/packet/s4d_classification/20261029_035428",
    1: "/root/autodl-tmp/experiments/packet/s4d_classification/20261029_090046",
    2: "/root/autodl-tmp/experiments/packet/s4d_classification/20261029_093148",
}
VAR_BITS = {
    "A": "bits_a",
    "B": "bits_b",
    "C": "bits_c",
    "D": "bits_d",
    "state-x": "bits_state",
    "activation": "bits_act",
    "other-weights": "bits_other",
}
BIT_LEVELS = (8, 6, 4, 2)


def make_cfg(**overrides):
    base = dict(
        bits_a=16, bits_b=16, bits_c=16, bits_d=16,
        bits_state=16, bits_act=16, bits_other=16,
        symmetric=False, per_head=True, percentile=99.999,
        calibration="static", state_clip=50.0, grad_clip=1000.0,
        quantize_state=True, quantize_activations=True,
        quantize_weights=True, use_qgelu=False, param_mode="continuous",
    )
    base.update(overrides)
    return QuantConfig(**base)


def configs():
    out = [("baseline-INT16", "baseline", 16, make_cfg())]
    for var, field in VAR_BITS.items():
        for bits in BIT_LEVELS:
            out.append((f"{var}-INT{bits}", var, bits,
                        make_cfg(**{field: bits})))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/datasets/NetMamba")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--test-samples", type=int, default=512)
    ap.add_argument("--calib-samples", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--calib-seed", type=int, default=1)
    ap.add_argument("--only", default="",
                    help="只跑 config label 包含该子串的项（调试）")
    ap.add_argument("--out", default="/root/tq_probe/b8_ptq_seed_sweep.json")
    args = ap.parse_args()
    device = args.device
    torch.manual_seed(args.data_seed)
    torch.cuda.manual_seed_all(args.data_seed)

    cfgs = configs()
    result = {
        "protocol": {
            "dataset": "CICIoT2022 / packet",
            "seeds": list(SEEDS),
            "test_samples": args.test_samples,
            "calib_samples": args.calib_samples,
            "batch_size": args.batch_size,
            "data_seed": args.data_seed,
            "calib_seed": args.calib_seed,
            "per_head": True, "symmetric": False,
            "percentile": 99.999, "calibration": "static",
            "use_qgelu": False, "param_mode": "continuous",
            "state_clip": 50.0,
            "bit_levels": list(BIT_LEVELS),
            "baseline": "all groups INT16",
            "note": "每组只改变被测参数，其余参数组均为 INT16",
        },
        "rows": [],
    }
    for seed, exp in SEEDS.items():
        print(f"=== seed {seed}: {exp} ===", flush=True)
        train_cfg = load_experiment_config(exp)
        test_loader = make_loader(
            train_cfg, split="test", data_dir=args.data_dir,
            batch_size=args.batch_size, num_workers=0,
            max_samples=args.test_samples, seed=args.data_seed)
        calib_loader = make_loader(
            train_cfg, split="valid", data_dir=args.data_dir,
            batch_size=args.batch_size, num_workers=0,
            max_samples=args.calib_samples, seed=args.calib_seed)
        ckpt = torch.load(os.path.join(exp, "best.pth"), map_location="cpu")
        fp_state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        for label, var, bits, qcfg in cfgs:
            if args.only and args.only not in label:
                continue
            t0 = time.time()
            model = build_quant_model(fp_state, qcfg=qcfg, verbose=False).to(device)
            calibrate_model(model, calib_loader, device=device,
                            max_batches=max(1, math.ceil(
                                args.calib_samples / args.batch_size)),
                            verbose=False)
            stats = evaluate(model, test_loader, device=device,
                             measure_latency=False)
            row = {
                "seed": seed, "config": label, "variable": var,
                "bits": bits, "acc": round(float(stats["acc"]), 4),
                "n_samples": int(stats["n_samples"]),
                "elapsed_s": round(time.time() - t0, 2),
            }
            result["rows"].append(row)
            print(f"  {label:20s} acc={row['acc']:.4f} n={row['n_samples']} "
                  f"({row['elapsed_s']}s)", flush=True)
            del model
            torch.cuda.empty_cache()
        del test_loader, calib_loader, fp_state
        torch.cuda.empty_cache()

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
