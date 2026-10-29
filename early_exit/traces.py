"""逐样本 early-exit 轨迹：抽取、缓存与加载。

轨迹字段与 `scripts/dump_exit_traces.py` 一致：
    conf (N,L), margin (N,L), pred (N,L), correct (N,L), y (N,), bytes_per_step (L,)

缓存键由 checkpoint/config 内容哈希决定，换权重会自动失效；同一权重重复标定
不会重复跑模型。
"""

import hashlib
import json
import os
from datetime import datetime

import numpy as np
import torch
import yaml

from datasets.dataloader import build_loaders
from datasets.specs import infer_d_input, make_input_spec
from engine.checkpoint import load_fp_checkpoint
from models.networks.s4d_classification import Model

TRACE_VERSION = "trace-v1"
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CACHE_DIR = os.path.join(_REPO_ROOT, ".cache", "exit_traces")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def load_config(exp_dir, batch_size=64, num_workers=0):
    config_path = os.path.join(exp_dir, "config.yaml")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"missing config.yaml: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        import argparse
        cfg = argparse.Namespace(**yaml.safe_load(f))
    cfg.mode = "finetune"
    cfg.batch_size = int(batch_size)
    cfg.num_workers = int(num_workers)
    cfg._exp_dir = os.path.abspath(exp_dir)
    if not hasattr(cfg, "tokenizer") or not cfg.tokenizer:
        cfg.tokenizer = "pixel"
    return cfg


def trace_fingerprint(exp_dir, split, max_samples=None, fast_prefix=False):
    best = os.path.join(exp_dir, "best.pth")
    cfg = os.path.join(exp_dir, "config.yaml")
    for p in (best, cfg):
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
    payload = "|".join([
        sha256_file(best),
        sha256_file(cfg),
        str(split),
        str(int(max_samples or 0)),
        "fast" if fast_prefix else "exact",
        TRACE_VERSION,
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def token_bytes_per_step(cfg, seq_len, total_bytes):
    """每个 token 消费的原始字节数（与现有 stream_curve 口径一致）。"""
    name = getattr(cfg, "tokenizer", "pixel") or "pixel"
    if name == "pixel":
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
    return np.full(seq_len, float(total_bytes) / seq_len, dtype=np.float32)


def _build_stream_model(cfg, d_input, n_classes, device):
    model = Model(
        d_input=d_input,
        d_output=n_classes,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
        prenorm=cfg.prenorm,
        lr=cfg.lr,
        kernel_type="recurrent",
        streaming=True,
        early_stop_strategy=None,
        debug=False,
    )
    return model


def extract_traces(exp_dir, split="valid", max_samples=None, device="cuda",
                   batch_size=64, num_workers=0, fast_prefix=False):
    """跑一遍模型，返回轨迹数组与 meta。"""
    exp_dir = os.path.abspath(exp_dir)
    cfg = load_config(exp_dir, batch_size=batch_size, num_workers=num_workers)
    bundle = build_loaders(cfg, splits=(split,),
                           max_samples=(int(max_samples) if max_samples else None))[split]
    loader = bundle.loader
    d_input = infer_d_input(cfg)
    spec = make_input_spec(cfg)

    model = _build_stream_model(cfg, d_input, bundle.num_classes, device)
    model, _ = load_fp_checkpoint(
        model, os.path.join(exp_dir, "best.pth"), device=device, strict=True
    )
    model.eval()

    confs, margins, preds, corrs, ys = [], [], [], [], []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = (model.forward_prefix_logits(inputs) if fast_prefix
                      else model.forward_step_logits(inputs))
            probs = torch.softmax(logits, dim=-1)
            conf, pred = probs.max(dim=-1)
            top2 = probs.topk(2, dim=-1).values
            margin = top2[..., 0] - top2[..., 1]
            correct = pred.eq(targets.unsqueeze(1))
            confs.append(conf.half().cpu().numpy())
            margins.append(margin.half().cpu().numpy())
            preds.append(pred.to(torch.int16).cpu().numpy())
            corrs.append(correct.cpu().numpy())
            ys.append(targets.to(torch.int16).cpu().numpy())

    if not confs:
        raise RuntimeError(f"empty split {split!r} for {exp_dir}")

    conf = np.concatenate(confs, axis=0)
    margin = np.concatenate(margins, axis=0)
    pred = np.concatenate(preds, axis=0)
    correct = np.concatenate(corrs, axis=0)
    y = np.concatenate(ys, axis=0)
    n, L = conf.shape
    total_bytes = int(cfg.img_size) * int(cfg.img_size)

    meta = {
        "trace_version": TRACE_VERSION,
        "exp_dir": exp_dir,
        "dataset": str(cfg.dataset),
        "tokenizer": spec.describe(),
        "seed": int(getattr(cfg, "seed", 0) or 0),
        "split": split,
        "n_samples": int(n),
        "seq_len": int(L),
        "total_bytes": total_bytes,
        "full_acc": float(correct[:, -1].mean() * 100.0),
        "final_conf": float(conf[:, -1].astype(np.float32).mean()),
        "fast_prefix": bool(fast_prefix),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "device": str(device),
        "config_sha256": sha256_file(os.path.join(exp_dir, "config.yaml")),
        "checkpoint_sha256": sha256_file(os.path.join(exp_dir, "best.pth")),
    }
    return dict(conf=conf, margin=margin, pred=pred, correct=correct, y=y,
                bytes_per_step=token_bytes_per_step(cfg, L, total_bytes)), meta


def _cache_paths(cache_dir, fingerprint):
    d = os.path.join(cache_dir, fingerprint)
    return d, os.path.join(d, "traces.npz"), os.path.join(d, "meta.json")


def get_traces(exp_dir, split="valid", max_samples=None, cache_dir=None,
               device="cuda", refresh=False, fast_prefix=False, batch_size=64):
    """带缓存的轨迹加载；返回 (dict of tensors on device, meta)。"""
    exp_dir = os.path.abspath(exp_dir)
    cache_dir = cache_dir or DEFAULT_CACHE_DIR
    fingerprint = trace_fingerprint(exp_dir, split, max_samples, fast_prefix=fast_prefix)
    cache_root, npz_path, meta_path = _cache_paths(cache_dir, fingerprint)

    if refresh or not (os.path.isfile(npz_path) and os.path.isfile(meta_path)):
        arrays, meta = extract_traces(
            exp_dir, split=split, max_samples=max_samples, device=device,
            batch_size=batch_size, fast_prefix=fast_prefix,
        )
        os.makedirs(cache_root, exist_ok=True)
        np.savez_compressed(npz_path, **arrays)
        meta["fingerprint"] = fingerprint
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
    else:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

    data = np.load(npz_path)
    out = dict(
        conf=torch.from_numpy(data["conf"]).float().to(device),
        margin=torch.from_numpy(data["margin"]).float().to(device),
        pred=torch.from_numpy(data["pred"]).long().to(device),
        correct=torch.from_numpy(data["correct"]).bool().to(device),
        y=torch.from_numpy(data["y"]).long().to(device),
        bytes_per_step=torch.from_numpy(data["bytes_per_step"]).float().to(device),
    )
    meta["cache_dir"] = cache_dir
    meta["cache_path"] = npz_path
    return out, meta
