#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""quant_exit_eval.py —— 量化模型 + 提前退出的评估入口。

与 FP 模型的 `scripts/early_exit.py` / `early_exit/runtime.py` 对应：
加载一个量化 checkpoint（quant_best.pth），叠加 `policies/` 中的退出策略，
在给定 split 上评估：

    - exit_acc：按策略退出时的准确率
    - full_acc：同一权重量化模型的全长逐步递推准确率
    - avg/p50/p95 steps、work_pct、latency

用法：
    # 全长（none 策略，ragged 路径）
    python scripts/quant/quant_exit_eval.py \
        --ckpt-dir experiments/packet/s4d_classification/20261029_035428 \
        --quant-ckpt .../quant_qat_paper-w4a6/quant_best.pth \
        --policy none --split test --max-samples 256

    # 置信度早退（参数与 FP 侧 canonical 键一致）
    python scripts/quant/quant_exit_eval.py \
        --ckpt-dir <exp> --quant-ckpt <quant_best.pth> \
        --policy conf-static --policy-params '{"tau":0.99,"patience":2}' \
        --split valid --out quant_exit_valid.json
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from quant.data import load_experiment_config, make_loader  # noqa: E402
from quant.runtime import deterministic_quant_inference, load_quant_exit_model  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="量化模型 + 提前退出评估")
    parser.add_argument("--ckpt-dir", type=str, required=True,
                        help="训练实验目录（含 config.yaml，用于数据管线）")
    parser.add_argument("--quant-ckpt", type=str, required=True,
                        help="量化 checkpoint（quant_best.pth / quant_epochN.pth）")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="覆盖 config.yaml 里的 data_dir")
    parser.add_argument("--split", type=str, default="test",
                        choices=["train", "valid", "test"])
    parser.add_argument("--max-samples", type=int, default=0,
                        help="评估子集大小（0 表示全量）")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")

    parser.add_argument("--policy", type=str, default="none",
                        help="退出策略族：none/conf-static/margin-static/...")
    parser.add_argument("--policy-params", type=str, default="{}",
                        help="策略参数 JSON（canonical 键，见 early_exit/config.py）")
    parser.add_argument("--sync-every", type=int, default=8,
                        help="ragged batching 每 k 步同步一次（>1 摊薄同步开销）")
    parser.add_argument("--deterministic", action="store_true",
                        help="关闭 cudnn/matmul TF32，使 full 与 streaming 逐比特对齐"
                             "（复现既有默认 TF32 口径时不要加）")
    parser.add_argument("--trace-replay", action="store_true",
                        help="用 forward_prefix_logits + 离线策略回放（与修改前 "
                             "exit_v3/quant_exit_20261212 同口径）；默认走 streaming")
    parser.add_argument("--trace-fp32", action="store_true",
                        help="trace replay 时不做 fp16 轨迹舍入（默认与旧评估一致：fp16）")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default=None,
                        help="结果 JSON 路径（目录形式时写入 quant_exit_<split>.json）")
    return parser.parse_args()


def main():
    args = parse_args()
    device = args.device if (args.device == "cpu" or _cuda_ok()) else "cpu"

    cfg = load_experiment_config(args.ckpt_dir)
    loader = make_loader(
        cfg, split=args.split, data_dir=args.data_dir,
        batch_size=args.batch_size, num_workers=args.num_workers,
        max_samples=(args.max_samples or None), seed=args.seed,
    )

    params = json.loads(args.policy_params or "{}")
    model = load_quant_exit_model(
        args.quant_ckpt, family=args.policy, params=params, device=device,
    )
    model.meta["dataset"] = getattr(cfg, "dataset", None)
    model.meta["tokenizer"] = getattr(cfg, "tokenizer", None)

    print(f"==> dataset={cfg.dataset} tokenizer={getattr(cfg, 'tokenizer', None)} "
          f"split={args.split} n={len(loader.dataset)} policy={args.policy}")
    print(f"==> checkpoint: {args.quant_ckpt}")
    print(f"==> {model.describe()['policy']} | {model.describe()['quant_config'].get('tag', '')}")

    out_dir = None
    if args.out:
        out_dir = args.out if os.path.isdir(args.out) else None
        if out_dir is None:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with deterministic_quant_inference(args.deterministic):
        if args.trace_replay:
            payload = model.evaluate_trace(
                loader, split=args.split, out_dir=out_dir,
                fp16_trace=not args.trace_fp32,
            )
        else:
            payload = model.evaluate(loader, split=args.split,
                                     sync_every=args.sync_every, out_dir=out_dir)

    s = payload["streaming"]
    print("\n" + "=" * 96)
    print(f"mode={payload.get('mode', 'streaming')}")
    print(f"full_acc={s['full_acc']:.2f}%  exit_acc={s['exit_acc']:.2f}%  "
          f"delta={s['delta_acc']:+.2f}pp")
    print(f"steps: avg={s['avg_steps']:.1f} p50={s['p50_steps']:.1f} "
          f"p95={s['p95_steps']:.1f} p99={s['p99_steps']:.1f} / L={s['total_steps']}")
    print(f"work={s['work_pct']:.2f}%  early_exit_ratio={s['early_exit_ratio']:.2f}%  "
          f"latency={s['latency_ms_per_sample']:.3f} ms/sample")
    print("=" * 96)

    if args.out and out_dir is None:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"[Saved] {args.out}")
    return payload


def _cuda_ok():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    main()
