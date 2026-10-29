"""加载 bundle，并提供推理/评估接口。

`load_exit_model()` 是部署侧唯一入口：
- bundle 目录：读取 manifest、校验哈希、加载 best.pth/config/exit_policy；
- 单文件 `.pth`：读取 state_dict + embedded exit_policy + config。
"""

import argparse
import json
import os
import time

import torch

from datasets.specs import infer_d_input
from early_exit.bundle import BundleError, read_policy_doc
from early_exit.config import policy_from_params
from engine.checkpoint import load_fp_checkpoint
from engine.metrics import compute_metrics, write_classification_report
from models.networks.s4d_classification import Model


class ExitModel:
    """一个已加载的 early-exit 模型（权重 + 策略）。"""

    def __init__(self, model, policy, config, meta, device):
        self.model = model
        self.policy = policy
        self.config = config
        self.meta = meta
        self.device = device

    def _as_input(self, x):
        if not torch.is_tensor(x):
            x = torch.as_tensor(x)
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if x.dim() != 3:
            raise ValueError(f"expected (B,L,d_input) or (L,d_input), got {tuple(x.shape)}")
        return x.to(self.device, dtype=torch.float32)

    @torch.no_grad()
    def predict(self, x, mode="ragged", sync_every=8):
        """返回 (logits, info)；logits 是退出时刻的 logits。"""
        x = self._as_input(x)
        if mode == "ragged":
            logits, info = self.model.forward_stream_ragged(x, sync_every=sync_every)
        elif mode == "dense":
            logits, info = self.model(x)
        else:
            raise ValueError("mode must be 'ragged' or 'dense'")
        return logits, info

    def predict_dense(self, x):
        return self.predict(x, mode="dense")

    def describe(self):
        return {
            "policy": self.policy.describe(),
            "source": self.meta.get("source"),
            "feasible": self.meta.get("policy", {}).get("feasible"),
            "epsilon": self.meta.get("policy", {}).get("epsilon"),
            "dataset": getattr(self.config, "dataset", None),
            "tokenizer": getattr(self.config, "tokenizer", None),
        }

    @torch.no_grad()
    def evaluate(self, split_data, split="test", sync_every=8, out_dir=None,
                 batch_size=None):
        """在 `datasets.dataloader.SplitData` 上评估 early-exit 与 full 基线。"""
        loader = split_data.loader
        class_names = split_data.class_names
        all_targets, all_preds, all_probs, all_losses, all_margins = [], [], [], [], []
        full_preds = []
        steps_all = []
        latencies = []
        use_cuda = self.device == "cuda" or str(self.device).startswith("cuda")

        for inputs, targets in loader:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            logits, info = self.model.forward_stream_ragged(inputs, sync_every=sync_every)
            steps = info["stop_step"] + 1

            if use_cuda:
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            bs = int(inputs.size(0))
            latencies.extend([dt / max(bs, 1)] * bs)

            probs = torch.softmax(logits, dim=-1)
            max_probs, preds = probs.max(dim=-1)
            sorted_probs, _ = probs.sort(dim=-1, descending=True)
            margins = sorted_probs[:, 0] - sorted_probs[:, 1]
            losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")

            # full recurrent baseline（同一权重的完整递推）
            full_logits = self.model.forward_step_logits(inputs)[:, -1]
            full_preds.extend(full_logits.argmax(dim=-1).cpu().tolist())

            all_targets.extend(targets.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(max_probs.cpu().tolist())
            all_losses.extend(losses.cpu().tolist())
            all_margins.extend(margins.cpu().tolist())
            steps_all.extend(steps.cpu().tolist())

        import numpy as np
        targets_np = np.asarray(all_targets)
        preds_np = np.asarray(all_preds)
        probs_np = np.asarray(all_probs)
        losses_np = np.asarray(all_losses)
        lat_np = np.asarray(latencies)
        full_np = np.asarray(full_preds)
        result = compute_metrics(targets_np, preds_np, probs_np, losses_np, lat_np,
                                 class_names, float(np.mean(all_margins)))
        full_acc = float((full_np == targets_np).mean() * 100.0)
        exit_acc = float(result["overall"]["accuracy"])
        steps = np.asarray(steps_all, dtype=np.int64)
        L = int(getattr(self.model, "_total_steps", 0) or steps.max())
        streaming = {
            "split": split,
            "policy": self.policy.describe(),
            "total_steps": L,
            "avg_steps": round(float(steps.mean()), 3),
            "p50_steps": round(float(np.percentile(steps, 50)), 3),
            "p90_steps": round(float(np.percentile(steps, 90)), 3),
            "p95_steps": round(float(np.percentile(steps, 95)), 3),
            "p99_steps": round(float(np.percentile(steps, 99)), 3),
            "work_pct": round(100.0 * float(steps.mean()) / max(L, 1), 3),
            "early_exit_ratio": round(float((steps < L).mean()) * 100.0, 3),
            "full_acc": round(full_acc, 4),
            "exit_acc": round(exit_acc, 4),
            "delta_acc": round(full_acc - exit_acc, 4),
            "latency_ms_per_sample": round(float(np.mean(lat_np)) * 1000.0, 4),
        }
        payload = dict(overall=result["overall"], per_class=result["per_class"],
                       streaming=streaming)

        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, f"eval_{split}.json"), "w",
                      encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            try:
                write_classification_report(
                    os.path.join(out_dir, f"classification_report_{split}.csv"),
                    targets_np, preds_np, class_names,
                )
            except Exception:
                pass
        return payload


def _state_dict_from_checkpoint(ckpt):
    return ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt


def load_exit_model(path, device=None, verify=True):
    """加载 bundle 目录或单文件 `.pth`，返回 `ExitModel`。"""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    info = read_policy_doc(path, verify=verify)
    policy_doc = info["policy_doc"]
    cfg_dict = info["config"]
    cfg = argparse.Namespace(**cfg_dict)
    if not hasattr(cfg, "tokenizer") or not cfg.tokenizer:
        cfg.tokenizer = "pixel"

    family = policy_doc["family"]
    policy = policy_from_params(family, policy_doc.get("params", {}))

    if "checkpoint" in info:
        ckpt = info["checkpoint"]
        state = _state_dict_from_checkpoint(ckpt)
        checkpoint_path = None
    else:
        state = None
        checkpoint_path = info["checkpoint_path"]

    if state is None:
        state = _state_dict_from_checkpoint(torch.load(checkpoint_path, map_location="cpu"))
    if "decoder.weight" not in state:
        raise BundleError("checkpoint has no decoder.weight; not a classification model")
    d_output = int(state["decoder.weight"].shape[0])
    d_input = infer_d_input(cfg)

    model = Model(
        d_input=d_input,
        d_output=d_output,
        d_model=int(cfg.d_model),
        n_layers=int(cfg.n_layers),
        dropout=float(getattr(cfg, "dropout", 0.0)),
        prenorm=bool(getattr(cfg, "prenorm", False)),
        lr=float(getattr(cfg, "lr", 0.001)),
        kernel_type="recurrent",
        streaming=True,
        early_stop_strategy=policy,
        debug=True,
    )
    if checkpoint_path is not None:
        model, _ = load_fp_checkpoint(model, checkpoint_path, device=device, strict=True)
    else:
        model.load_state_dict(state, strict=True)
        model = model.to(device)
        model.eval()
        model.prepare_for_inference()

    meta = {
        "source": info["source"],
        "manifest": info["manifest"],
        "policy": policy_doc,
        "config": cfg_dict,
    }
    return ExitModel(model, policy, cfg, meta, device)
