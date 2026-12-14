"""Batch>1 的 CUDA Graph（no early exit）通用包装。

适用：不需要提前退出的全序列前向（FP conv / FP recurrent / fake-quant 整段）。
固定 (B, L) 形状下把一次 `model(x)` 捕获成 CUDA Graph，之后 replay；
不改变数值、不涉及策略/state。
"""

import torch


class BatchGraphModel:
    def __init__(self, model, batch_size, seq_len, d_input, device=None,
                 backend="auto", dtype=torch.float32):
        self.model = model.eval()
        self.device = torch.device(device or next(model.parameters()).device)
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.d_input = int(d_input)
        self.dtype = dtype
        requested = backend or "auto"
        if requested == "auto":
            requested = "cuda_graph" if self.device.type == "cuda" else "pytorch"
        if requested == "cuda_graph" and self.device.type != "cuda":
            requested = "pytorch"
        self.backend = requested if requested in ("pytorch", "cuda_graph") else "pytorch"
        self.graph_error = None
        self._graph = None
        self._out = None
        self._x_buf = torch.zeros(self.batch_size, self.seq_len, self.d_input,
                                  dtype=dtype, device=self.device)
        if self.backend == "cuda_graph":
            self._capture()

    def _capture(self):
        try:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.no_grad(), torch.cuda.stream(side):
                for _ in range(3):
                    self.model(self._x_buf)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(g):
                out = self.model(self._x_buf)
            self._graph = g
            self._out = out
            self._graph.replay()
            torch.cuda.synchronize()
            self._x_buf.zero_()
        except Exception as exc:  # pragma: no cover - CUDA 环境相关
            self.graph_error = repr(exc)
            self._graph = None
            self._out = None
            self.backend = "pytorch"

    @torch.no_grad()
    def predict(self, x):
        x = torch.as_tensor(x)
        if x.dim() != 3:
            raise ValueError(f"expected (B,L,d_input), got {tuple(x.shape)}")
        if x.size(0) != self.batch_size or x.size(1) != self.seq_len:
            raise ValueError(
                f"graph bucket is B={self.batch_size}, L={self.seq_len}, "
                f"got {tuple(x.shape)}"
            )
        x = x.to(device=self.device, dtype=self.dtype)
        if self._graph is not None:
            self._x_buf.copy_(x)
            self._graph.replay()
            return self._out.clone()
        return self.model(x).clone()

    def describe(self):
        return {
            "backend": self.backend,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "d_input": self.d_input,
            "graph_error": self.graph_error,
        }
