#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Batch=1 fast early-exit 模型的转换 / 等价性 / 延迟 CLI。

用法：
    python scripts/fast_exit.py convert --source <exp_or_bundle> --out fast.pth
    python scripts/fast_exit.py parity  --source <source> --fast fast.pth --random 8
    python scripts/fast_exit.py bench   --source <source> --fast fast.pth
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fast_exit.bench import bench_fast  # noqa: E402
from fast_exit.convert import convert_fast_model  # noqa: E402
from fast_exit.parity import parity_random, parity_split  # noqa: E402


def cmd_convert(args):
    payload, out = convert_fast_model(
        source=args.source,
        out_path=args.out,
        policy_json=args.policy_json,
        backend=args.backend,
        device=args.device or "cpu",
        verify=args.verify,
        parity_samples=args.parity_samples,
    )
    info = {
        "out": out,
        "backend": payload.get("backend"),
        "family": payload.get("exit_policy", {}).get("family"),
        "params": payload.get("exit_policy", {}).get("params"),
        "config": payload.get("config"),
        "parity": payload.get("parity"),
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))
    if args.verify and payload.get("parity", {}).get("ok") is False:
        return 1
    return 0


def cmd_parity(args):
    if args.random:
        payload = __import__("torch").load(args.fast, map_location="cpu")
        res = parity_random(payload, samples=args.random, device=args.device or "cpu",
                            atol=args.atol)
    else:
        res = parity_split(args.source, args.fast, split=args.split,
                           max_samples=args.max_samples,
                           device=args.device or "cpu", atol=args.atol)
    print(json.dumps({k: v for k, v in res.items() if k != "cases"},
                     indent=2, ensure_ascii=False))
    return 0 if res["ok"] else 1


def cmd_bench(args):
    res = bench_fast(
        source=args.source, fast_path=args.fast, split=args.split,
        max_samples=args.max_samples, device=args.device,
        repeats=args.repeats, warmup=args.warmup,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="fast_exit")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convert", help="convert checkpoint/bundle to fast .pth")
    c.add_argument("--source", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--policy-json", default=None,
                   help="optional exit_policy.json override")
    c.add_argument("--backend", choices=["auto", "pytorch", "cuda_graph"], default="auto")
    c.add_argument("--device", default="cpu")
    c.add_argument("--verify", action="store_true", help="run random parity before saving")
    c.add_argument("--parity-samples", type=int, default=8)
    c.set_defaults(func=cmd_convert)

    q = sub.add_parser("parity", help="compare original vs fast model")
    q.add_argument("--source", required=True)
    q.add_argument("--fast", required=True)
    q.add_argument("--split", choices=["valid", "test"], default="valid")
    q.add_argument("--max-samples", type=int, default=16)
    q.add_argument("--random", type=int, default=0,
                   help="use N random samples instead of a dataset split")
    q.add_argument("--atol", type=float, default=2e-5)
    q.add_argument("--device", default="cpu")
    q.set_defaults(func=cmd_parity)

    b = sub.add_parser("bench", help="latency: conv vs eager vs fast (batch=1)")
    b.add_argument("--source", required=True)
    b.add_argument("--fast", required=True)
    b.add_argument("--split", choices=["valid", "test"], default="valid")
    b.add_argument("--max-samples", type=int, default=16)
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
