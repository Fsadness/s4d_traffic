#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""fake-quant batch=1 fast early-exit 模型的转换 / 等价性 / 延迟 CLI。

用法：
    # QAT，无早退（no early exit）
    python scripts/quant/quant_fast_exit.py convert \
        --source <exp> --quant-ckpt <quant_best.pth> \
        --out exports/fast/quant_qat_pixel.pth --no-early-exit

    # QAT，带早退策略
    python scripts/quant/quant_fast_exit.py convert \
        --source <exp> --quant-ckpt <quant_best.pth> \
        --early-exit --policy-json exit_policy.json \
        --out exports/fast/quant_qat_pixel_e0.5.pth --verify

    # PTQ
    python scripts/quant/quant_fast_exit.py convert \
        --source <exp> --ptq-json <exp>/quant_gelu/ptq_uniform.json \
        --ptq-label uniform-A8 --data-dir <dataset_root> \
        --out exports/fast/quant_ptq_pixel_e0.5.pth --early-exit \
        --policy-family conf-static --policy-params '{"tau":0.999,"patience":2,"rho_min":0.2}'

    python scripts/quant/quant_fast_exit.py parity --fast fast.pth --random 8 --device cuda
    python scripts/quant/quant_fast_exit.py bench  --fast fast.pth --split valid --device cuda
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

from fast_exit.quant_bench import bench_quant_fast  # noqa: E402
from fast_exit.quant_convert import convert_quant_fast_model  # noqa: E402
from fast_exit.quant_parity import parity_random, parity_split  # noqa: E402


def cmd_convert(args):
    if args.early_exit and args.no_early_exit:
        raise SystemExit("--early-exit 与 --no-early-exit 只能二选一")
    if args.early_exit and not (args.policy_json or args.policy_family):
        raise SystemExit("--early-exit 需要 --policy-json 或 --policy-family")
    params = json.loads(args.policy_params or "{}")
    payload, out = convert_quant_fast_model(
        source=args.source,
        out_path=args.out,
        quant_ckpt=args.quant_ckpt,
        ptq_json=args.ptq_json,
        ptq_label=args.ptq_label,
        fp_ckpt=args.fp_ckpt,
        data_dir=args.data_dir,
        policy_json=args.policy_json,
        family=args.policy_family,
        params=params,
        no_early_exit=(args.no_early_exit or not args.early_exit),
        backend=args.backend,
        device=args.device,
        verify=args.verify,
        parity_samples=args.parity_samples,
    )
    info = {
        "out": out,
        "format": payload.get("format"),
        "backend": payload.get("backend"),
        "exit_policy": payload.get("exit_policy"),
        "config": payload.get("config"),
        "parity": payload.get("parity"),
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))
    if args.verify and payload.get("parity", {}).get("ok") is False:
        return 1
    return 0


def cmd_parity(args):
    if args.random:
        payload = torch.load(args.fast, map_location="cpu")
        res = parity_random(payload, samples=args.random,
                            device=args.device or "cpu", atol=args.atol)
    else:
        payload = torch.load(args.fast, map_location="cpu")
        res = parity_split(
            payload, args.fast, split=args.split, max_samples=args.max_samples,
            device=args.device or "cpu", data_dir=args.data_dir, atol=args.atol,
        )
    print(json.dumps({k: v for k, v in res.items() if k != "cases"},
                     indent=2, ensure_ascii=False))
    return 0 if res["ok"] else 1


def cmd_bench(args):
    res = bench_quant_fast(
        fast_path=args.fast, source=args.source, split=args.split,
        max_samples=args.max_samples, device=args.device,
        data_dir=args.data_dir, repeats=args.repeats, warmup=args.warmup,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="quant_fast_exit")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convert", help="quant checkpoint/PTQ -> fast .pth")
    c.add_argument("--source", required=True, help="实验目录（config.yaml/数据/policy 来源）")
    c.add_argument("--quant-ckpt", default=None, help="QAT 量化 checkpoint")
    c.add_argument("--ptq-json", default=None, help="PTQ 结果 JSON（--ptq-label）")
    c.add_argument("--ptq-label", default=None, help="PTQ JSON 中的 run label")
    c.add_argument("--fp-ckpt", default=None, help="PTQ 的 FP best.pth（默认 source/best.pth）")
    c.add_argument("--data-dir", default=None, help="数据集根目录（PTQ 校准用）")
    c.add_argument("--out", required=True)
    c.add_argument("--early-exit", action="store_true",
                   help="带早退策略（需 --policy-json 或 --policy-family）")
    c.add_argument("--no-early-exit", action="store_true",
                   help="固定 no early exit（等价于 policy=none）")
    c.add_argument("--policy-json", default=None,
                   help="exit_policy.json（与 FP/early_exit bundle 相同格式）")
    c.add_argument("--policy-family", default=None)
    c.add_argument("--policy-params", default=None, help="JSON 字符串")
    c.add_argument("--backend", choices=["auto", "pytorch", "cuda_graph"], default="auto")
    c.add_argument("--device", default="cpu")
    c.add_argument("--verify", action="store_true", help="转换前跑随机 parity")
    c.add_argument("--parity-samples", type=int, default=8)
    c.set_defaults(func=cmd_convert)

    q = sub.add_parser("parity", help="compare quant streaming vs fast model")
    q.add_argument("--fast", required=True)
    q.add_argument("--split", choices=["valid", "test"], default="valid")
    q.add_argument("--max-samples", type=int, default=16)
    q.add_argument("--random", type=int, default=0,
                   help="用 N 个随机样本代替数据 split")
    q.add_argument("--atol", type=float, default=2e-5)
    q.add_argument("--device", default="cpu")
    q.add_argument("--data-dir", default=None,
                   help="数据根目录（默认用实验 config 中的 data_dir）")
    q.set_defaults(func=cmd_parity)

    b = sub.add_parser("bench", help="latency: eager full / eager stream / fast (batch=1)")
    b.add_argument("--fast", required=True)
    b.add_argument("--source", default=None)
    b.add_argument("--split", choices=["valid", "test"], default="valid")
    b.add_argument("--max-samples", type=int, default=16)
    b.add_argument("--data-dir", default=None)
    b.add_argument("--device", default=None)
    b.add_argument("--repeats", type=int, default=10)
    b.add_argument("--warmup", type=int, default=3)
    b.set_defaults(func=cmd_bench)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
