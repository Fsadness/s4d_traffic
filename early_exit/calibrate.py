"""高层标定入口：轨迹 -> 搜索 -> bundle。"""

import os
from dataclasses import dataclass
from typing import Optional

import torch

from early_exit.bundle import export_single_file, save_bundle
from early_exit.config import ExitSpec
from early_exit.search import SearchResult, TraceSet, search_best
from early_exit.traces import get_traces


@dataclass
class CalibrationResult:
    bundle_path: str
    policy: object
    spec: ExitSpec
    metrics: dict
    feasible: bool
    candidates: list
    trace_meta: dict
    search_result: SearchResult
    single_file_path: Optional[str] = None

    def to_dict(self):
        return {
            "bundle_path": self.bundle_path,
            "single_file_path": self.single_file_path,
            "policy": self.policy.describe(),
            "spec": self.spec.to_dict(),
            "metrics": self.metrics,
            "feasible": self.feasible,
            "n_candidates": len(self.candidates),
            "trace": self.trace_meta,
        }


def calibrate(exp_dir, spec: ExitSpec, out_dir, device=None, cache_dir=None,
              refresh_cache=False, fast_prefix=False, batch_size=64,
              overwrite=False, single_file=False):
    """对单个 checkpoint 做自动标定并写出 bundle。

    Args:
        exp_dir: 训练产物目录（含 best.pth / config.yaml）。
        spec: ExitSpec。
        out_dir: bundle 输出目录。
        device: cuda/cpu，默认自动。
        cache_dir: 轨迹缓存目录，默认 `.cache/exit_traces`。
        refresh_cache: 强制重算轨迹。
        fast_prefix: 使用 prefix-mean 近似轨迹（快，但与逐步有 ~1e-3 差异）。
        batch_size: 轨迹抽取 batch size。
        overwrite: 允许覆盖非空 out_dir。
        single_file: 额外导出 `<out_dir>.pth`。
    """
    exp_dir = os.path.abspath(exp_dir)
    if not os.path.isdir(exp_dir):
        raise FileNotFoundError(f"exp_dir not found: {exp_dir}")
    for fn in ("best.pth", "config.yaml"):
        if not os.path.isfile(os.path.join(exp_dir, fn)):
            raise FileNotFoundError(os.path.join(exp_dir, fn))

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    traces_dict, trace_meta = get_traces(
        exp_dir, split=spec.calibration_split, max_samples=spec.max_samples,
        cache_dir=cache_dir, device=device, refresh=refresh_cache,
        fast_prefix=fast_prefix, batch_size=batch_size,
    )
    ts = TraceSet.from_dict(traces_dict, trace_meta)
    result = search_best(ts, spec)
    bundle_path = save_bundle(
        exp_dir, out_dir, result, trace_meta, spec, overwrite=overwrite
    )
    single_path = export_single_file(bundle_path) if single_file else None
    return CalibrationResult(
        bundle_path=bundle_path,
        policy=result.policy,
        spec=spec,
        metrics=result.metrics,
        feasible=result.feasible,
        candidates=result.candidates,
        trace_meta=trace_meta,
        search_result=result,
        single_file_path=single_path,
    )
