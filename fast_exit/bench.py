"""batch=1 延迟对比：conv 全段 / eager recurrent / fast 模型。"""

import os
import statistics
import time

import torch

from datasets.dataloader import build_loaders
from fast_exit.convert import build_source_model
from fast_exit.model import load_fast_exit_model
from fast_exit.policy import build_host_policy
from engine.checkpoint import load_fp_checkpoint
from models.networks.s4d_classification import Model


def _time_cuda(fn, xs, warmup=3, repeats=10):
    for x in xs[:warmup]:
        fn(x)
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for x in xs:
            fn(x)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / max(len(xs), 1))
    return statistics.median(times)


def _time_cpu(fn, xs, warmup=1, repeats=5):
    for x in xs[:warmup]:
        fn(x)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for x in xs:
            fn(x)
        times.append((time.perf_counter() - t0) * 1000.0 / max(len(xs), 1))
    return statistics.median(times)


def bench_fast(source, fast_path, split="valid", max_samples=16, device=None,
               repeats=10, warmup=3):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    fast = load_fast_exit_model(fast_path, device=device)
    payload = fast.payload
    policy_doc = payload.get("exit_policy") or {"family": "none", "params": {}}
    family = policy_doc.get("family", "none")
    params = policy_doc.get("params", {})
    policy = build_host_policy(family, params)

    rec, cfg, _ = build_source_model(source, device=device)
    rec.early_stop_strategy = policy
    rec.debug = True

    conv = Model(
        d_input=cfg_d_input(cfg), d_output=rec.d_output, d_model=cfg.d_model,
        n_layers=cfg.n_layers, dropout=getattr(cfg, "dropout", 0.0),
        prenorm=getattr(cfg, "prenorm", False), lr=getattr(cfg, "lr", 0.001),
        kernel_type="conv", streaming=False, debug=False,
    )
    conv, _ = load_fp_checkpoint(
        conv, os.path.join(source, "best.pth"), device=device, strict=True
    )
    conv.eval()

    cfg.mode = "finetune"
    cfg.batch_size = 1
    cfg.num_workers = 0
    bundle = build_loaders(cfg, splits=(split,),
                           max_samples=(int(max_samples) if max_samples else None))[split]
    xs = []
    for inputs, _ in bundle.loader:
        for i in range(inputs.size(0)):
            xs.append(inputs[i:i + 1].to(device))
    if not xs:
        raise RuntimeError("no samples")

    timer = _time_cuda if device == "cuda" else _time_cpu
    t_conv = timer(lambda x: conv(x), xs, warmup, repeats)
    t_rec_exit = timer(lambda x: rec.forward_stream_ragged(x), xs, warmup, repeats)
    t_fast = timer(lambda x: fast.predict(x), xs, warmup, repeats)

    # full recurrent 的 per-step 成本（不用早退，用于 break-even）
    t_rec_full = timer(lambda x: rec.forward_step_logits(x), xs, warmup, repeats)
    L = int(payload["config"]["seq_len"])
    steps = []
    with torch.no_grad():
        for x in xs:
            _, info = fast.predict(x)
            steps.append(info["steps"])
    mean_steps = sum(steps) / len(steps)
    c_step = t_rec_full / max(L, 1)
    return {
        "source": source,
        "fast": fast_path,
        "backend": fast.backend,
        "policy": fast.policy.describe(),
        "n": len(xs),
        "L": L,
        "mean_steps": mean_steps,
        "work_pct": 100.0 * mean_steps / max(L, 1),
        "conv_ms_per_sample": t_conv,
        "eager_exit_ms_per_sample": t_rec_exit,
        "fast_ms_per_sample": t_fast,
        "recurrent_full_ms_per_sample": t_rec_full,
        "c_step_us": c_step * 1000.0,
        "speedup_vs_conv": t_conv / max(t_fast, 1e-12),
        "speedup_vs_eager_exit": t_rec_exit / max(t_fast, 1e-12),
        "delta_ms_vs_conv": t_fast - t_conv,
        "break_even_steps": t_conv / max(c_step, 1e-12),
    }


def cfg_d_input(cfg):
    from datasets.specs import infer_d_input
    return infer_d_input(cfg)
