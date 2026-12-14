"""Batch CUDA Graph（no early exit）延迟/吞吐/数值对照。"""

import statistics

import torch

from fast_exit.batch_graph import BatchGraphModel


def _time_batches(fn, batches, repeats=5, warmup=2):
    with torch.no_grad():
        for x in batches[:warmup]:
            fn(x)
        torch.cuda.synchronize()
        times = []
        for _ in range(int(repeats)):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for x in batches:
                fn(x)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end) / max(len(batches), 1))
    return statistics.median(times)


def bench_batch_graph(model, batches, batch_size, backend="auto", repeats=5,
                      warmup=2, device=None):
    if not batches:
        raise ValueError("no batches")
    B, L, d_input = batches[0].shape
    if int(B) != int(batch_size):
        raise ValueError(f"batch bucket mismatch: data B={B}, requested {batch_size}")
    graph_model = BatchGraphModel(
        model, batch_size=B, seq_len=L, d_input=d_input,
        device=device, backend=backend,
    )
    t_eager = _time_batches(lambda x: model(x), batches, repeats, warmup)
    t_graph = _time_batches(lambda x: graph_model.predict(x), batches, repeats, warmup)

    with torch.no_grad():
        ref = model(batches[0])
        got = graph_model.predict(batches[0])
    diff = float((ref - got).abs().max().item())
    pred_match = bool((ref.argmax(-1) == got.argmax(-1)).all().item())

    return {
        "backend": graph_model.backend,
        "graph_error": graph_model.graph_error,
        "batch_size": int(B),
        "seq_len": int(L),
        "d_input": int(d_input),
        "eager_ms_per_batch": t_eager,
        "graph_ms_per_batch": t_graph,
        "eager_ms_per_sample": t_eager / B,
        "graph_ms_per_sample": t_graph / B,
        "graph_speedup": t_eager / max(t_graph, 1e-12),
        "eager_samples_per_sec": 1000.0 * B / max(t_eager, 1e-12),
        "graph_samples_per_sec": 1000.0 * B / max(t_graph, 1e-12),
        "max_abs_diff": diff,
        "pred_match": pred_match,
    }
