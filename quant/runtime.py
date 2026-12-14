"""runtime.py —— 量化模型的流式推理 / 提前退出运行时。

与 FP 模型对应物 `early_exit/runtime.py` 的 `ExitModel` 完全同构：

    QuantExitModel(model, policy, meta, device)
        .predict(x, mode="ragged"|"dense")
        .predict_dense(x)
        .evaluate(loader, split=...)        # 部署口径：逐步 streaming
        .evaluate_trace(loader, split=...)  # 旧口径：prefix-logit 离线回放

区别只在模型是量化模型（fake-quant 权重/状态/激活 + 静态校准），而策略对象
直接复用 `policies/`（策略只依赖 logits，与量化无关）。

典型用法：

    from quant.runtime import load_quant_exit_model
    m = load_quant_exit_model("quant_best.pth", family="conf-static",
                              params={"tau": 0.99, "patience": 2})
    logits, info = m.predict(x)          # ragged batching，真实减少计算
    payload = m.evaluate(loader, split="test")

注意：
- 加载后调用 `model.set_quantization(True)` / `prepare_for_inference()`，与 PTQ/QAT
  评估口径一致（静态校准、量化开启、不再 observe）；
- `segment_bits`（按 token 位置分段位宽）不支持逐步流式推理，加载时请使用无分段
  的量化 checkpoint（`forward_step` 会抛 RuntimeError）。
"""

import json
import os
import time
from contextlib import contextmanager

import numpy as np
import torch

from .repo import ensure_repo_path

ensure_repo_path()

from engine.metrics import compute_metrics  # noqa: E402
from early_exit.config import policy_from_params  # noqa: E402
from policies import build_exit_policy  # noqa: E402
from policies.conf_step_exit import simulate_exit_fast  # noqa: E402

from .calibrate import calibrate_model  # noqa: E402
from .config import QuantConfig  # noqa: E402
from .model import build_quant_model, load_quant_checkpoint  # noqa: E402


@contextmanager
def deterministic_quant_inference(enabled: bool = True):
    """临时关闭 TF32（cudnn matmul），用于 full 与 streaming 的逐比特对齐。

    原因：整段 forward 的 Conv1d(1x1) 是 (B,H,L) 形状的 GEMM，而逐步 forward 是
    (B,H,1)——在 `torch.backends.cudnn.allow_tf32=True`（本仓库环境默认）下两者
    的 TF32 舍入路径不同，差异约 1e-3；量化模型在 6-bit 激活量化处会把边界元素
    放大成整步误差，导致 full/streaming 的 logits 出现可见差异（实测最大 3.58）。

    关闭 cudnn TF32 后，两条路径的 conv 结果逐比特一致（实测 max|d|=0），因此：
    - 做“full vs streaming”一致性验证、或要复现同一条轨迹时，用本 context；
    - 若要复现既有 PTQ/QAT 全量评估口径（默认 TF32 on），则不要改全局开关。
    """
    old_cudnn = torch.backends.cudnn.allow_tf32
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    if enabled:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = old_cudnn
        torch.backends.cuda.matmul.allow_tf32 = old_matmul


class QuantExitModel:
    """一个已加载的量化早退模型（权重 + 量化配置 + 策略）。"""

    def __init__(self, model, policy, meta, device="cpu"):
        self.model = model
        self.policy = policy
        self.meta = meta
        self.device = device

    def _as_input(self, x):
        if not torch.is_tensor(x):
            x = torch.as_tensor(x)
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if x.dim() != 3:
            raise ValueError(
                f"expected (B,L,d_input) or (L,d_input), got {tuple(x.shape)}"
            )
        return x.to(self.device, dtype=torch.float32)

    @torch.no_grad()
    def predict(self, x, mode="ragged", sync_every=8):
        """返回 (logits, info)；logits 是退出时刻的 logits（与 FP-native 一致）。"""
        x = self._as_input(x)
        if mode == "ragged":
            return self.model.forward_stream_ragged(x, sync_every=sync_every)
        if mode == "dense":
            return self.model(x)
        raise ValueError("mode must be 'ragged' or 'dense'")

    @torch.no_grad()
    def predict_dense(self, x):
        return self.predict(x, mode="dense")

    def describe(self):
        return {
            "policy": self.policy.describe() if self.policy is not None else "none",
            "checkpoint": self.meta.get("checkpoint"),
            "quant_config": self.meta.get("quant_config"),
            "segment_bits": (self.meta.get("quant_config") or {}).get("segment_bits"),
            "dataset": self.meta.get("dataset"),
            "tokenizer": self.meta.get("tokenizer"),
        }

    @torch.no_grad()
    def evaluate(self, loader, split="test", sync_every=8, out_dir=None):
        """在 DataLoader 上评估早退与全长基线（量化模型）。

        与 `early_exit/runtime.py::ExitModel.evaluate` 同口径：
        - `exit_acc`：按策略退出时的准确率；
        - `full_acc`：同一权重的逐步全长 logits（`forward_step_logits[:, -1]`）；
        - `steps`：退出步数（1-based），`work_pct = mean(steps)/L`。

        如需与“整段 forward”逐比特对齐（cudnn TF32 差异），请把本调用包在
        `deterministic_quant_inference()` 内。
        """
        use_cuda = str(self.device).startswith("cuda")
        d_output = int(getattr(self.model, "d_output", 0) or 0)
        class_names = [str(i) for i in range(max(d_output, 1))]

        all_targets, all_preds, all_probs, all_losses, all_margins = [], [], [], [], []
        full_preds, steps_all, latencies = [], [], []

        for inputs, targets in loader:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            logits, info = self.model.forward_stream_ragged(
                inputs, sync_every=sync_every
            )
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
            losses = torch.nn.functional.cross_entropy(
                logits, targets, reduction="none"
            )

            # 全长基线：同一权重的逐步递推（不走策略）
            full_logits = self.model.forward_step_logits(inputs)[:, -1]
            full_preds.extend(full_logits.argmax(dim=-1).cpu().tolist())

            all_targets.extend(targets.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(max_probs.cpu().tolist())
            all_losses.extend(losses.cpu().tolist())
            all_margins.extend(margins.cpu().tolist())
            steps_all.extend(steps.cpu().tolist())

        targets_np = np.asarray(all_targets)
        preds_np = np.asarray(all_preds)
        probs_np = np.asarray(all_probs)
        losses_np = np.asarray(all_losses)
        lat_np = np.asarray(latencies)
        full_np = np.asarray(full_preds)
        steps_np = np.asarray(steps_all, dtype=np.int64)

        result = compute_metrics(
            targets_np, preds_np, probs_np, losses_np, lat_np,
            class_names, float(np.mean(all_margins)),
        )
        full_acc = float((full_np == targets_np).mean() * 100.0)
        exit_acc = float(result["overall"]["accuracy"])
        L = int(getattr(self.model, "_total_steps", 0) or steps_np.max())

        streaming = {
            "split": split,
            "policy": self.policy.describe() if self.policy is not None else "none",
            "total_steps": L,
            "avg_steps": round(float(steps_np.mean()), 3),
            "p50_steps": round(float(np.percentile(steps_np, 50)), 3),
            "p90_steps": round(float(np.percentile(steps_np, 90)), 3),
            "p95_steps": round(float(np.percentile(steps_np, 95)), 3),
            "p99_steps": round(float(np.percentile(steps_np, 99)), 3),
            "work_pct": round(100.0 * float(steps_np.mean()) / max(L, 1), 3),
            "early_exit_ratio": round(float((steps_np < L).mean()) * 100.0, 3),
            "full_acc": round(full_acc, 4),
            "exit_acc": round(exit_acc, 4),
            "delta_acc": round(full_acc - exit_acc, 4),
            "latency_ms_per_sample": round(float(np.mean(lat_np)) * 1000.0, 4),
        }
        payload = {
            "overall": result["overall"],
            "per_class": result["per_class"],
            "streaming": streaming,
            "quant_config": self.meta.get("quant_config"),
            "mode": "streaming",
        }

        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, f"quant_exit_{split}.json"), "w",
                      encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
        return payload

    @torch.no_grad()
    def evaluate_trace(self, loader, split="test", out_dir=None,
                       fp16_trace: bool = True):
        """离线 trace replay 口径：与修改前的 `exit_v3/quant_exit_20261212` 一致。

        流程：`forward_prefix_logits` 生成 (B,L,d_output) 轨迹 → 逐位置
        conf/margin/pred → `simulate_exit_fast` 回放策略。它与默认 streaming
        `evaluate` 的区别是：
        - 轨迹来自整段 forward 的 prefix mean（cumsum），不是逐步累积；
        - 因此能在新代码里**精确复现旧评估**（同 TF32 设置下逐行一致），
          而 streaming 是部署路径，存在 ~1e-6 的累积顺序差异 + 量化边界放大。

        适合：复现论文/旧报告表格、对比“离线轨迹 vs 在线推递”的差距。

        `fp16_trace=True`（默认）会像旧 `dump_split` 一样把 conf/margin 存成
        fp16 再回放——旧 `exit_v3/quant_exit_20261212` 的结果正是基于 fp16 轨迹；
        设为 False 可评估“全精度轨迹回放”的效果。
        """
        use_cuda = str(self.device).startswith("cuda")
        conf_l, margin_l, pred_l, corr_l = [], [], [], []
        n_samples = 0
        t0 = time.perf_counter()
        for inputs, targets in loader:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            logits = self.model.forward_prefix_logits(inputs)
            probs = torch.softmax(logits, dim=-1)
            conf, pred = probs.max(dim=-1)
            top2 = probs.topk(2, dim=-1).values
            margin = top2[..., 0] - top2[..., 1]
            correct = pred.eq(targets.unsqueeze(1))
            conf_l.append(conf.cpu())
            margin_l.append(margin.cpu())
            pred_l.append(pred.cpu())
            corr_l.append(correct.cpu())
            n_samples += int(inputs.size(0))
        if use_cuda:
            torch.cuda.synchronize()
        prefix_dt = time.perf_counter() - t0

        conf = torch.cat(conf_l).to(self.device)
        margin = torch.cat(margin_l).to(self.device)
        if fp16_trace:
            # 与旧 dump_split 对齐：轨迹落盘为 fp16
            conf = conf.half().float()
            margin = margin.half().float()
        pred = torch.cat(pred_l).to(self.device)
        correct = torch.cat(corr_l).to(self.device)
        L = int(conf.size(1))

        if hasattr(self.policy, "step"):
            exits, _ = simulate_exit_fast(self.policy, conf, margin, pred, L)
        else:
            exits = torch.full((conf.size(0),), L, dtype=torch.long,
                               device=self.device)
        idx = (exits - 1).clamp(0, L - 1)
        ar = torch.arange(exits.numel(), device=self.device)
        ok = correct[ar, idx]
        full_acc = float(correct[:, -1].float().mean() * 100.0)
        exit_acc = float(ok.float().mean() * 100.0)
        steps = exits.float().cpu().numpy()

        streaming = {
            "split": split,
            "policy": self.policy.describe() if self.policy is not None else "none",
            "total_steps": L,
            "avg_steps": round(float(np.mean(steps)), 3),
            "p50_steps": round(float(np.percentile(steps, 50)), 3),
            "p90_steps": round(float(np.percentile(steps, 90)), 3),
            "p95_steps": round(float(np.percentile(steps, 95)), 3),
            "p99_steps": round(float(np.percentile(steps, 99)), 3),
            "work_pct": round(100.0 * float(np.mean(steps)) / max(L, 1), 3),
            "early_exit_ratio": round(float((steps < L).mean()) * 100.0, 3),
            "full_acc": round(full_acc, 4),
            "exit_acc": round(exit_acc, 4),
            "delta_acc": round(full_acc - exit_acc, 4),
            # trace replay 的“延迟”只是轨迹生成耗时，不与 streaming 延迟混用
            "latency_ms_per_sample": round(prefix_dt / max(n_samples, 1) * 1000.0, 4),
        }
        payload = {
            "overall": {"accuracy": exit_acc},
            "streaming": streaming,
            "quant_config": self.meta.get("quant_config"),
            "mode": "trace_replay",
        }
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, f"quant_exit_trace_{split}.json"), "w",
                      encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
        return payload

    # ------------------------------------------------------------------
    # 固定截断（Pixel 特例）：先在 valid 上找峰值步 T*，再在 test 上只评一次
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _step_curves(self, loader, mode="trace"):
        """返回 (每步 accuracy 数组, n)；mode='trace' 用 prefix logits，'streaming' 用逐步。"""
        correct = None
        n = 0
        for inputs, targets in loader:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            if mode == "trace":
                logits = self.model.forward_prefix_logits(inputs)
            elif mode == "streaming":
                logits = self.model.forward_step_logits(inputs)
            else:
                raise ValueError("mode must be 'trace' or 'streaming'")
            pred = logits.argmax(dim=-1)
            corr = pred.eq(targets.unsqueeze(1))
            if correct is None:
                correct = torch.zeros(corr.size(1), dtype=torch.float64)
            correct += corr.float().sum(dim=0).double().cpu()
            n += int(inputs.size(0))
        return (correct / max(n, 1)).numpy(), n

    @staticmethod
    def _trunc_grid(L: int, grid: str = "all"):
        if grid == "all":
            return list(range(1, L + 1))
        if grid == "frac1pct":
            # 旧 quant_exit_eval.py 的固定截断扫描网格：0.10..0.99 步长 0.01
            import math
            fracs = [round(0.10 + 0.01 * i, 2) for i in range(90)]
            return sorted({max(1, min(L, int(math.ceil(f * L)))) for f in fracs})
        raise ValueError("grid must be 'all' or 'frac1pct'")

    @torch.no_grad()
    def evaluate_trunc(self, loader, steps: int, mode="trace", split="test",
                       out_dir=None):
        """固定截断：所有样本都在第 `steps` 步取 logits（不做自适应决策）。"""
        curve, n = self._step_curves(loader, mode=mode)
        L = int(len(curve))
        T = int(min(max(int(steps), 1), L))
        full_acc = float(curve[-1] * 100.0)
        trunc_acc = float(curve[T - 1] * 100.0)
        payload = {
            "mode": "trunc",
            "trunc": {
                "split": split,
                "total_steps": L,
                "steps": T,
                "frac": round(T / max(L, 1), 4),
                "work_pct": round(100.0 * T / max(L, 1), 3),
                "full_acc": round(full_acc, 4),
                "trunc_acc": round(trunc_acc, 4),
                "delta_acc": round(full_acc - trunc_acc, 4),
                "n_samples": n,
            },
            "evidence": mode,
            "quant_config": self.meta.get("quant_config"),
        }
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, f"quant_trunc_{split}.json"), "w",
                      encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
        return payload

    @torch.no_grad()
    def evaluate_trunc_peak(self, valid_loader, test_loader, mode="trace",
                            grid="all", out_dir=None):
        """Pixel 特例：T* = argmax valid 每步准确率（首次最大），test 只评一次。

        与修改前 `exit_v3/audit_20261212/qat_pixel_special.py`、
        `quant_exit_eval.py` 的固定截断口径一致：
        - 每步accuracy = prefix-mean logits 的 argmax 正确率；
        - `grid='all'`：逐 step 扫描（QAT pixel 脚本的做法）；
        - `grid='frac1pct'`：旧 quant_exit_eval 的 0.10..0.99 网格（PTQ pixel 表 6-6 口径）。
        """
        valid_curve, n_valid = self._step_curves(valid_loader, mode=mode)
        test_curve, n_test = self._step_curves(test_loader, mode=mode)
        L = int(len(valid_curve))
        candidates = [t for t in self._trunc_grid(L, grid=grid) if t <= L]
        va = valid_curve[np.asarray(candidates) - 1]
        T = int(candidates[int(np.argmax(va))])       # 首次最大（最小 T）
        frac = T / max(L, 1)
        valid_acc = float(valid_curve[T - 1] * 100.0)
        test_acc = float(test_curve[T - 1] * 100.0)
        full_valid = float(valid_curve[-1] * 100.0)
        full_test = float(test_curve[-1] * 100.0)
        test_peak = int(np.argmax(test_curve)) + 1
        row = {
            "total_steps": L,
            "T_star": T,
            "frac": round(frac, 4),
            "work_pct": round(100.0 * frac, 3),
            "full_valid": round(full_valid, 4),
            "full_test": round(full_test, 4),
            "valid_acc_at_Tstar": round(valid_acc, 4),
            "test_acc_at_Tstar": round(test_acc, 4),
            "delta_acc": round(full_test - test_acc, 4),
            "test_peak_step": test_peak,
            "test_peak_acc": round(float(test_curve[test_peak - 1] * 100.0), 4),
            "grid": grid,
            "evidence": mode,
            "n_valid": n_valid,
            "n_test": n_test,
        }
        payload = {
            "mode": "trunc_peak",
            "trunc_peak": row,
            "quant_config": self.meta.get("quant_config"),
        }
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "quant_trunc_peak.json"), "w",
                      encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
        return payload


def load_quant_exit_model(
    path,
    family="none",
    params=None,
    device=None,
    debug=True,
    record_history=False,
):
    """加载量化 checkpoint + 早退策略，返回 `QuantExitModel`。

    Args:
        path: `quant_best.pth` / `quant_epochN.pth`（含 quant_config 与量化 buffer）
        family: `policies` 里的策略族名（"none"/"conf-static"/...）
        params: 策略参数字典（canonical 键，见 `early_exit.config`）
        device: "cuda"/"cpu"，默认自动
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    params = dict(params or {})
    if family in (None, "none"):
        family = "none"
        policy = build_exit_policy("none")
    else:
        policy = policy_from_params(family, params)

    model = load_quant_checkpoint(
        path,
        map_location=device,
        streaming=True,
        early_stop_strategy=policy,
        debug=debug,
        record_history=record_history,
    )
    model.eval()
    model.set_quantization(True)
    model.set_observing(False)
    model.prepare_for_inference()

    meta = {
        "checkpoint": os.path.abspath(path),
        "policy_family": family,
        "policy_params": params,
        "policy": policy.describe() if hasattr(policy, "describe") else family,
        "quant_config": model.cfg.to_dict(),
    }
    return QuantExitModel(model, policy, meta, device)


def load_ptq_exit_model(
    fp_ckpt,
    ptq_json,
    label=None,
    calib_loader=None,
    device=None,
    debug=True,
    record_history=False,
):
    """从 FP checkpoint + PTQ 结果 JSON 构建量化模型（用于复现 PTQ pixel 截断表）。

    `ptq_json` 是 `ptq_eval.py` 的输出（如 `quant_gelu/ptq_uniform.json`），
    `label` 对应其中的 run（如 `uniform-A8` / `paper_w4a6`）。
    与旧 `quant_exit_eval.py` 的 PTQ 构建口径一致：FP 权重 + 该 run 的
    `quant_config` + valid 上 4×32 样本静态校准。
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if calib_loader is None:
        raise ValueError("load_ptq_exit_model 需要 calib_loader（静态校准数据）")
    ckpt = torch.load(fp_ckpt, map_location="cpu")
    fp_state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    doc = json.load(open(ptq_json, encoding="utf-8"))
    runs = doc.get("runs") or []
    if not runs:
        raise ValueError(f"{ptq_json} 中没有 runs")
    if label is None:
        run = runs[0]
    else:
        matches = [r for r in runs if r.get("label") == label]
        if not matches:
            raise KeyError(f"label={label!r} 不在 {ptq_json}；可选 "
                           f"{[r.get('label') for r in runs]}")
        run = matches[0]
    qcfg = QuantConfig.from_dict(run["quant_config"])

    model = build_quant_model(fp_state, qcfg=qcfg, verbose=False).to(device)
    calibrate_model(model, calib_loader, device=device, max_batches=4, verbose=False)
    policy = build_exit_policy("none")
    model.enable_streaming(early_stop_strategy=policy, debug=debug,
                           record_history=record_history)
    model.eval()
    model.set_quantization(True)
    model.set_observing(False)
    model.prepare_for_inference()

    meta = {
        "checkpoint": os.path.abspath(fp_ckpt),
        "ptq_json": os.path.abspath(ptq_json),
        "ptq_label": run.get("label"),
        "quant_config": qcfg.to_dict(),
    }
    return QuantExitModel(model, policy, meta, device)
