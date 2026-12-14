"""batch=1 CUDA Graph 公共运行时（FP fast 与 fake-quant fast 共用）。

从 `fast_exit/model.py` 抽出，保证两种模型走同一套：
- fixed buffer 的 graph 捕获/回放；
- `sync_every` 步一次 host 同步；
- capture 失败自动 fallback 到 pytorch 并记录 `graph_error`。

子类需要提供：
- `self.policy`：`FastExitPolicy`；
- `self.device` / `self._input_dtype`；
- `_reset_state()`：把状态/池化/final/step_t/policy 清零；
- `_step_core(apply_policy=True)`：一步前向 + 策略。
"""

import torch


class GraphStepper:
    """单步 CUDA Graph 的捕获与回放（batch=1）。"""

    def _init_graph_backend(self, requested, device):
        requested = requested or "auto"
        if requested == "auto":
            requested = "cuda_graph" if device.type == "cuda" else "pytorch"
        if requested == "cuda_graph" and device.type != "cuda":
            requested = "pytorch"
        self.backend = requested if requested in ("pytorch", "cuda_graph") else "pytorch"
        self._graph = None
        self._graph_L = None
        self._graph_ready = False
        self._graph_error = None
        self._L = 0

    def _set_length(self, L):
        L = int(L)
        if self._L != L:
            self._L = L
            if self.policy is not None:
                self.policy.set_length(L)
            self._graph = None
            self._graph_L = None
            self._graph_ready = False
        elif self.policy is not None and getattr(self.policy, "_L", None) != L:
            self.policy.set_length(L)

    def _ensure_graph(self, L):
        if self.backend != "cuda_graph" or self.device.type != "cuda":
            return
        if self._graph_ready and self._graph_L == L:
            return
        try:
            self._set_length(L)
            self._reset_state()
            self._step_t.fill_(1.0)
            self._x_buf.zero_()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self._step_core()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            self._reset_state()
            self._step_t.fill_(1.0)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._step_core()
            self._graph = g
            self._graph_L = L
            self._graph_ready = True
            self._reset_state()
            self._step_t.fill_(1.0)
        except Exception as exc:  # pragma: no cover - CUDA 环境相关
            self._graph_error = repr(exc)
            self._graph = None
            self._graph_ready = False
            self.backend = "pytorch"
            self._reset_state()

    def _as_input(self, x):
        x = torch.as_tensor(x)
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if x.dim() != 3 or x.size(0) != 1:
            raise ValueError(f"fast model only supports batch=1, got {tuple(x.shape)}")
        return x.to(device=self.device, dtype=self._input_dtype)

    @torch.no_grad()
    def predict(self, x, sync_every=8):
        """返回 (final_logits, info)；info 含 stop_step / steps / backend。"""
        x = self._as_input(x)
        L = int(x.size(1))
        self._set_length(L)
        if self.backend == "cuda_graph":
            self._ensure_graph(L)

        self._reset_state()
        if self.backend == "cuda_graph" and self._graph_ready:
            for t in range(1, L + 1):
                self._step_t.fill_(float(t))
                self._x_buf.copy_(x[0, t - 1].unsqueeze(0))
                self._graph.replay()
                if t % sync_every == 0 or t == L:
                    if bool(self.policy.stopped.item()):
                        break
        else:
            for t in range(1, L + 1):
                self._step_t.fill_(float(t))
                self._x_buf.copy_(x[0, t - 1].unsqueeze(0))
                self._step_core()
                if t % sync_every == 0 or t == L:
                    if bool(self.policy.stopped.item()):
                        break

        stop = int(self.policy.stop_step.item())
        if stop < 0:
            stop = L - 1
        return self._final.clone(), {
            "stop_step": stop,
            "steps": stop + 1,
            "backend": self.backend,
            "graph_error": self._graph_error,
            "policy": self.policy.describe(),
        }

    @torch.no_grad()
    def step_logits(self, x):
        """逐 step logits（不早退），用于 parity 检查。"""
        x = self._as_input(x)
        L = int(x.size(1))
        self._set_length(L)
        self._reset_state()
        outs = []
        for t in range(1, L + 1):
            self._step_t.fill_(float(t))
            self._x_buf.copy_(x[0, t - 1].unsqueeze(0))
            logits = self._step_core(apply_policy=False)
            outs.append(logits.clone())
        return torch.cat(outs, dim=0)  # (L, d_output)
