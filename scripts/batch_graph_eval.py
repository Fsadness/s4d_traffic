#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Batch CUDA Graph（no early exit）FP / quant 实测 CLI。

对固定 (B, L) 的全序列前向做 CUDA Graph 捕获，对比 eager；
不涉及提前退出（policy=none / streaming=False）。

用法：
    python scripts/batch_graph_eval.py --source <exp> --kind fp_conv \
        --batch-sizes 1,8,32 --split valid --max-batches 4 --device cuda
    python scripts/batch_graph_eval.py --source <exp> --kind fp_recurrent ...
    python scripts/batch_graph_eval.py --source <exp> --kind qat \
        --quant-ckpt <quant_best.pth> ...
    python scripts/batch_graph_eval.py --source <exp> --kind ptq \
        --ptq-json <exp>/quant_gelu/ptq_paper_w4a6.json --ptq-label paper_w4a6 \
        --data-dir <dataset_root> ...
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

from datasets.specs import infer_d_input  # noqa: E402
from engine.checkpoint import load_fp_checkpoint  # noqa: E402
from fast_exit.batch_bench import bench_batch_graph  # noqa: E402
from models.networks.s4d_classification import Model  # noqa: E402
from quant.data import load_experiment_config, make_loader  # noqa: E402
from quant.model import load_quant_checkpoint  # noqa: E402
from quant.true_quant import to_true_quant  # noqa: E402


def _fp_state(path):
    ckpt = torch.load(path, map_location="cpu")
    return ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt


def build_fp(source, kernel_type, device):
    cfg = load_experiment_config(source)
    state = _fp_state(os.path.join(source, "best.pth"))
    model = Model(
        d_input=infer_d_input(cfg), d_output=int(state["decoder.weight"].shape[0]),
        d_model=cfg.d_model, n_layers=cfg.n_layers,
        dropout=getattr(cfg, "dropout", 0.0),
        prenorm=getattr(cfg, "prenorm", False),
        lr=getattr(cfg, "lr", 0.001),
        kernel_type=kernel_type, streaming=False, debug=False,
    )
    model, _ = load_fp_checkpoint(
        model, os.path.join(source, "best.pth"), device=device, strict=True
    )
    model.eval()
    model.prepare_for_inference()
    return model, cfg


def build_quant(args, device):
    if args.kind == "qat":
        if not args.quant_ckpt:
            raise SystemExit("--kind qat 需要 --quant-ckpt")
        model = load_quant_checkpoint(
            args.quant_ckpt, map_location=device, streaming=False
        )
    elif args.kind == "ptq":
        if not args.ptq_json:
            raise SystemExit("--kind ptq 需要 --ptq-json/--ptq-label/--data-dir")
        from fast_exit.quant_convert import build_quant_source_model
        model, _, _ = build_quant_source_model(
            args.source, ptq_json=args.ptq_json, ptq_label=args.ptq_label,
            fp_ckpt=args.fp_ckpt, data_dir=args.data_dir, device=device,
        )
        model.streaming = False          # 整段 forward，不做 early exit
    else:
        raise SystemExit(f"unknown kind {args.kind}")
    model.eval()
    model.set_quantization(True)
    model.set_observing(False)
    model.prepare_for_inference()
    return model, load_experiment_config(args.source)


def collect_batches(cfg, split, data_dir, batch_size, max_batches, device):
    loader = make_loader(
        cfg, split=split, data_dir=data_dir, batch_size=batch_size,
        num_workers=0, max_samples=batch_size * max_batches, seed=0,
    )
    batches = []
    for inputs, _ in loader:
        inputs = inputs.to(device)
        if inputs.size(0) == batch_size:
            batches.append(inputs)
        if len(batches) >= max_batches:
            break
    return batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="实验目录（config.yaml/best.pth）")
    ap.add_argument("--kind", required=True,
                    choices=["fp_conv", "fp_recurrent", "qat", "ptq"])
    ap.add_argument("--quant-ckpt", default=None)
    ap.add_argument("--ptq-json", default=None)
    ap.add_argument("--ptq-label", default=None)
    ap.add_argument("--fp-ckpt", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--split", choices=["valid", "test"], default="valid")
    ap.add_argument("--batch-sizes", default="1,8,32")
    ap.add_argument("--max-batches", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    ap.add_argument("--true-quant", action="store_true",
                    help="仅 quant kind：切换到 INT8 true-quant 推理（Phase A）")
    args = ap.parse_args()
    device = args.device

    if args.kind in ("fp_conv", "fp_recurrent"):
        kernel = "conv" if args.kind == "fp_conv" else "recurrent"
        model, cfg = build_fp(args.source, kernel, device)
    else:
        model, cfg = build_quant(args, device)
        if args.true_quant:
            to_true_quant(model)

    results = []
    for b in [int(v) for v in args.batch_sizes.split(",")]:
        batches = collect_batches(
            cfg, args.split, args.data_dir, b, args.max_batches, device
        )
        if not batches:
            print(f"[warn] no batches for B={b}")
            continue
        row = bench_batch_graph(
            model, batches, batch_size=b, repeats=args.repeats,
            warmup=args.warmup, device=device,
        )
        row.update({"kind": args.kind, "source": os.path.abspath(args.source),
                    "split": args.split})
        results.append(row)
        print(json.dumps(row, indent=2, ensure_ascii=False))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"[Saved] {args.out}")
    return results


if __name__ == "__main__":
    main()
