"""Quant batch=1 延迟：eager 全段 / eager streaming / fast（CUDA Graph）。"""

import os

import torch

from fast_exit.bench import _time_cpu, _time_cuda
from fast_exit.quant_convert import build_original_from_payload, load_quant_fast_model
from quant.data import load_experiment_config, make_loader


def bench_quant_fast(fast_path, source=None, split="valid", max_samples=16,
                     device=None, data_dir=None, repeats=10, warmup=3):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(fast_path, map_location="cpu")
    fast = load_quant_fast_model(fast_path, device=device)
    original = build_original_from_payload(payload, device=device)

    source = source or payload.get("source")
    xs = []
    if source and os.path.isdir(source):
        cfg = load_experiment_config(source)
        loader = make_loader(
            cfg, split=split, data_dir=data_dir, batch_size=1,
            num_workers=0,
            max_samples=(int(max_samples) if max_samples else None), seed=0,
        )
        for inputs, _ in loader:
            xs.append(inputs.to(device))
    else:
        L = int(payload["config"].get("seq_len") or 16)
        d_input = int(payload["config"]["d_input"])
        torch.manual_seed(0)
        xs = [torch.randn(1, L, d_input, device=device) * 0.5
              for _ in range(int(max_samples or 1))]

    timer = _time_cuda if device == "cuda" and torch.cuda.is_available() else _time_cpu
    t_full = timer(lambda x: original.forward_step_logits(x), xs, warmup, repeats)
    t_stream = timer(lambda x: original(x), xs, warmup, repeats)
    t_fast = timer(lambda x: fast.predict(x), xs, warmup, repeats)

    L = int(payload["config"].get("seq_len") or 0)
    steps = []
    with torch.no_grad():
        for x in xs:
            _, info = fast.predict(x)
            steps.append(info["steps"])
    mean_steps = sum(steps) / max(len(steps), 1)
    c_step = t_full / max(L, 1)
    return {
        "fast": os.path.abspath(fast_path),
        "source": source,
        "backend": fast.backend,
        "graph_error": fast._graph_error,
        "policy": fast.policy.describe(),
        "n": len(xs),
        "L": L,
        "mean_steps": mean_steps,
        "work_pct": 100.0 * mean_steps / max(L, 1),
        "eager_full_ms_per_sample": t_full,
        "eager_exit_ms_per_sample": t_stream,
        "fast_ms_per_sample": t_fast,
        "fast_ms_per_step": t_fast / max(mean_steps, 1e-9),
        "c_step_us": c_step * 1000.0,
        "speedup_vs_eager_full": t_full / max(t_fast, 1e-12),
        "speedup_vs_eager_exit": t_stream / max(t_fast, 1e-12),
        "delta_ms_vs_eager_exit": t_fast - t_stream,
    }
