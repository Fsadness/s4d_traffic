#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""dump_exit_traces.py — 一次性导出逐样本、逐步的早退轨迹。

输出（每个 exp_dir × split）：
    <out-root>/<dataset>/<tokenizer>/seed<k>/<split>.npz
    <out-root>/<dataset>/<tokenizer>/seed<k>/<split>_meta.json

npz 字段（N = 样本数，L = 序列长度）：
    conf    (N, L) float16   每步 top-1 概率
    margin  (N, L) float16   每步 top1 - top2
    pred    (N, L) int16     每步预测类别
    correct (N, L) bool      每步预测是否正确
    y       (N,)   int16     标签
    bytes_per_step (L,) float32  每个 token 对应的原始字节数（预算分析用）

快速路径：`Model.forward_prefix_logits` 用一次 backbone 前向 + prefix mean 得到
每步 logits。对 recurrent 核与逐步 `forward_step` 数学等价（已由
`tests/test_exit_policy.py::test_prefix_logits_match_streaming` 验证）。

用法：
    python scripts/dump_exit_traces.py <exp_dir> --splits valid test \
        --out-root /root/autodl-tmp/exit_v3/traces --batch-size 128
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import yaml
from tqdm.auto import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from datasets.dataloader import build_loaders  # noqa: E402
from datasets.specs import infer_d_input, make_input_spec  # noqa: E402
from engine.checkpoint import load_fp_checkpoint  # noqa: E402
from models.networks.s4d_classification import Model  # noqa: E402


def token_bytes_per_step(cfg, seq_len, total_bytes):
    """每个 token 消费的原始字节数（与 _auto_stream_curve.py 口径一致）。"""
    name = getattr(cfg, "tokenizer", "pixel") or "pixel"
    if name in ("pixel",):
        return np.ones(seq_len, dtype=np.float32)
    if name in ("patch", "compressed_patch"):
        p = int(getattr(cfg, "patch_size", 4))
        return np.full(seq_len, float(p * p), dtype=np.float32)
    if name == "log_compressed_packet":
        seg = int(getattr(cfg, "log_compressed_segment", 64))
        total, per = 320, []
        nseg = int(np.ceil(total / seg))
        for i in range(nseg):
            s = i * seg
            e = min(s + seg, total)
            tgt = max(1, int(round((e - s) / (i + 1))))
            per.extend([float(e - s) / tgt] * tgt)
        if len(per) == seq_len:
            return np.asarray(per, dtype=np.float32)
        return np.full(seq_len, float(total_bytes) / seq_len, dtype=np.float32)
    # packet / 其他：字节均摊
    return np.full(seq_len, float(total_bytes) / seq_len, dtype=np.float32)


def build_model(cfg, d_input, n_classes, device):
    model = Model(
        d_input=d_input,
        d_output=n_classes,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
        prenorm=cfg.prenorm,
        lr=cfg.lr,
        kernel_type="recurrent",
        streaming=True,   # forward_step_logits 需要流式状态机
        early_stop_strategy=None,
        debug=False,
    )
    return model


def dump_split(model, loader, cfg, split, device, out_dir, max_samples=0,
               fast_prefix=False):
    os.makedirs(out_dir, exist_ok=True)
    conf_list, margin_list, pred_list, corr_list, y_list = [], [], [], [], []
    t0 = time.time()

    with torch.no_grad():
        for inputs, targets in tqdm(loader, desc=f"{split}"):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if fast_prefix:
                logits = model.forward_prefix_logits(inputs)      # 近似，快
            else:
                logits = model.forward_step_logits(inputs)        # 与部署逐步路径一致
            probs = torch.softmax(logits, dim=-1)
            conf, pred = probs.max(dim=-1)
            top2 = probs.topk(2, dim=-1).values
            margin = top2[..., 0] - top2[..., 1]
            correct = pred.eq(targets.unsqueeze(1))

            conf_list.append(conf.half().cpu().numpy())
            margin_list.append(margin.half().cpu().numpy())
            pred_list.append(pred.to(torch.int16).cpu().numpy())
            corr_list.append(correct.cpu().numpy())
            y_list.append(targets.to(torch.int16).cpu().numpy())

    if not conf_list:
        raise RuntimeError(f"empty split: {split}")

    conf = np.concatenate(conf_list, axis=0)
    margin = np.concatenate(margin_list, axis=0)
    pred = np.concatenate(pred_list, axis=0)
    correct = np.concatenate(corr_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    N, L = conf.shape
    if max_samples:
        N = min(N, int(max_samples))
        conf, margin, pred, correct, y = (
            conf[:N], margin[:N], pred[:N], correct[:N], y[:N]
        )

    total_bytes = int(cfg.img_size) * int(cfg.img_size)
    bytes_per_step = token_bytes_per_step(cfg, L, total_bytes)

    npz_path = os.path.join(out_dir, f"{split}.npz")
    np.savez_compressed(
        npz_path,
        conf=conf,
        margin=margin,
        pred=pred,
        correct=correct,
        y=y,
        bytes_per_step=bytes_per_step,
    )

    meta = {
        "exp_dir": os.path.abspath(getattr(cfg, "_exp_dir", "")),
        "dataset": cfg.dataset,
        "tokenizer": getattr(cfg, "tokenizer", "pixel"),
        "seed": int(getattr(cfg, "seed", 0) or 0),
        "split": split,
        "n_samples": int(N),
        "seq_len": int(L),
        "total_bytes": total_bytes,
        "full_acc": float(correct[:, -1].mean() * 100.0),
        "final_conf": float(conf[:, -1].astype(np.float32).mean()),
        "first_step_acc": float(correct[:, 0].mean() * 100.0),
        "seconds": round(time.time() - t0, 2),
        "device": str(device),
    }
    with open(os.path.join(out_dir, f"{split}_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[saved] {npz_path}  N={N} L={L} full_acc={meta['full_acc']:.2f}%  "
          f"{meta['seconds']:.1f}s")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir")
    ap.add_argument("--splits", nargs="+", default=["valid", "test"],
                    choices=["valid", "test", "train"])
    ap.add_argument("--out-root", default=os.environ.get(
        "EXIT_TRACE_ROOT", "/root/autodl-tmp/exit_v3/traces"))
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--max-samples", type=int, default=0,
                    help="每个 split 最多 N 个样本（0 = 全量；用于冒烟）")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default=None,
                    help="直接指定输出目录（覆盖 out-root 的自动分层）")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--fast-prefix", action="store_true",
                    help="用 prefix-mean 近似路径（快，但与逐步 logits 有 ~1e-3 数值差）")
    args = ap.parse_args()

    exp_dir = os.path.abspath(args.exp_dir)
    with open(os.path.join(exp_dir, "config.yaml"), "r", encoding="utf-8") as f:
        cfg = argparse.Namespace(**yaml.safe_load(f))
    cfg.mode = "finetune"
    cfg.batch_size = args.batch_size
    cfg.num_workers = args.num_workers
    cfg._exp_dir = exp_dir
    if not hasattr(cfg, "tokenizer"):
        cfg.tokenizer = "pixel"

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    bundle = build_loaders(cfg, splits=tuple(args.splits),
                           max_samples=(args.max_samples or None))
    d_input = infer_d_input(cfg)
    spec = make_input_spec(cfg)

    model = build_model(cfg, d_input, bundle[args.splits[0]].num_classes, device)
    model, _ = load_fp_checkpoint(model, os.path.join(exp_dir, "best.pth"),
                                  device=device, strict=True)
    model.eval()

    if args.out_dir:
        out_dir = args.out_dir
    else:
        seed = int(getattr(cfg, "seed", 0) or 0)
        out_dir = os.path.join(args.out_root, str(cfg.dataset),
                               str(getattr(cfg, "tokenizer", "pixel")), f"seed{seed}")
    print(f"[info] exp={exp_dir}")
    print(f"[info] dataset={cfg.dataset} tokenizer={spec.describe()} "
          f"L={spec.seq_len(cfg.img_size, cfg.img_size)} device={device}")
    print(f"[info] out={out_dir}")

    if not args.overwrite:
        existing = [s for s in args.splits
                    if os.path.isfile(os.path.join(out_dir, f"{s}.npz"))]
        if existing:
            print(f"[skip] already exists: {existing} (use --overwrite to redo)")
            return 0

    for split in args.splits:
        dump_split(model, bundle[split].loader, cfg, split, device, out_dir,
                   max_samples=args.max_samples, fast_prefix=args.fast_prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
