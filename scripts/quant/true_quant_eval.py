#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Phase A：fake-quant vs INT8 true-quant 的推理精度对照。

PTQ/QAT 仍用 fake quant 训练/校准；本脚本只在推理时把 SSM 递推核切到
整数参考实现（quant/true_quant.py），比较同一模型 full forward 的准确率。

覆盖：CICIoT2022 / CrossPlatform-Android × packet / compressed packet
      × {PTQ-INT8, PTQ-W4A6, QAT-W4A6}
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from fast_exit.quant_convert import build_quant_source_model  # noqa: E402
from quant.data import load_experiment_config, make_loader  # noqa: E402
from quant.fake_quant import QGELU  # noqa: E402
from quant.model import load_quant_checkpoint  # noqa: E402
from quant.true_quant import to_true_quant  # noqa: E402

PRESETS = [
    dict(key="cic_packet", dataset="CICIoT2022", structure="packet",
         exp="/root/autodl-tmp/experiments/packet/s4d_classification/20261029_035428"),
    dict(key="cic_compressed", dataset="CICIoT2022", structure="compressed",
         exp="/root/autodl-tmp/experiments/compressed_packet/s4d_classification/20261029_091817"),
    dict(key="and_packet", dataset="CrossPlatform-Android", structure="packet",
         exp="/root/autodl-tmp/experiments/android_packet/s4d_classification/20261029_054705"),
    dict(key="and_compressed", dataset="CrossPlatform-Android", structure="compressed",
         exp="/root/autodl-tmp/experiments/android_compressed_packet/s4d_classification/20261029_062507"),
]

VARIANTS = [
    dict(key="ptq_a8", kind="ptq", name="PTQ-INT8",
         json="quant_gelu/ptq_uniform.json", label="uniform-A8"),
    dict(key="ptq_w4a6", kind="ptq", name="PTQ-W4A6",
         json="quant_gelu/ptq_paper_w4a6.json", label="paper_w4a6"),
    dict(key="qat_w4a6", kind="qat", name="QAT-W4A6",
         ckpt="quant_qat_paper-w4a6/quant_best.pth"),
]


def build_fake_model(preset, variant, data_dir, device):
    if variant["kind"] == "qat":
        ckpt = os.path.join(preset["exp"], variant["ckpt"])
        model = load_quant_checkpoint(ckpt, map_location=device, streaming=False)
    else:
        model, _, _ = build_quant_source_model(
            preset["exp"],
            ptq_json=os.path.join(preset["exp"], variant["json"]),
            ptq_label=variant["label"],
            data_dir=data_dir,
            device=device,
        )
        model.streaming = False
    model.eval()
    model.set_quantization(True)
    model.set_observing(False)
    model.prepare_for_inference()
    return model


def set_activation(model, mode):
    if mode == "config":
        return
    for layer in model.backbone.s4_layers:
        layer.activation = nn.GELU() if mode == "gelu" else QGELU()


@torch.no_grad()
def evaluate(model, loader, device):
    preds, ys = [], []
    for inputs, targets in loader:
        logits = model(inputs.to(device, non_blocking=True))
        preds.append(logits.argmax(-1).cpu())
        ys.append(targets)
    preds = torch.cat(preds)
    ys = torch.cat(ys)
    acc = float(preds.eq(ys).float().mean() * 100)
    return acc, preds


def run_one(preset, variant, args, device):
    cfg = load_experiment_config(preset["exp"])
    loader = make_loader(
        cfg, split=args.split, data_dir=args.data_dir,
        batch_size=args.batch_size, num_workers=args.num_workers,
        max_samples=(args.max_samples or None), seed=0,
    )
    model = build_fake_model(preset, variant, args.data_dir, device)
    set_activation(model, args.activation)
    fake_acc, fake_pred = evaluate(model, loader, device)

    to_true_quant(model, fixed_point_bits=args.fixed_point_bits)
    true_acc, true_pred = evaluate(model, loader, device)
    agree = float(true_pred.eq(fake_pred).float().mean() * 100)

    return {
        "dataset": preset["dataset"],
        "structure": preset["structure"],
        "variant": variant["name"],
        "activation": args.activation,
        "split": args.split,
        "n": int(fake_pred.numel()),
        "fake_acc": round(fake_acc, 4),
        "true_acc": round(true_acc, 4),
        "delta_pp": round(true_acc - fake_acc, 4),
        "pred_agreement": round(agree, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/datasets/NetMamba")
    ap.add_argument("--split", choices=["valid", "test"], default="test")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--activation", choices=["config", "gelu", "qgelu"],
                    default="config",
                    help="config=沿用模型 quant_config；gelu/qgelu 强制切换激活")
    ap.add_argument("--fixed-point-bits", type=int, default=28,
                    help="true-quant requant 定点位宽（默认 28；Phase B kernel 用 19/20）")
    ap.add_argument("--datasets", default="",
                    help="逗号分隔的 preset key；空=全部（cic_packet,cic_compressed,and_packet,and_compressed）")
    ap.add_argument("--variants", default="",
                    help="逗号分隔的 variant key；空=全部（ptq_a8,ptq_w4a6,qat_w4a6）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = args.device

    want_ds = set(x for x in args.datasets.split(",") if x)
    want_v = set(x for x in args.variants.split(",") if x)
    presets = [p for p in PRESETS if not want_ds or p["key"] in want_ds]
    variants = [v for v in VARIANTS if not want_v or v["key"] in want_v]

    rows = []
    for preset in presets:
        for variant in variants:
            print(f"\n[{preset['key']} / {variant['name']} / act={args.activation}]",
                  flush=True)
            row = run_one(preset, variant, args, device)
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)
        print(f"[Saved] {args.out}")
    return rows


if __name__ == "__main__":
    main()
