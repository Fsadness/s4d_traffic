"""FP fast 的 batch / bucket CUDA Graph 运行时。

复用 `FastS4DExitModel`（折叠权重 + 单步逻辑）与 `FastExitPolicy`：
- 每个 batch bucket 是一个 `FastS4DExitModel(batch_size=B)`；
- 每个 bucket 用 `GraphStepper._ensure_graph(L)` 捕获**单步** CUDA Graph；
- active batch 在同步点压缩，并按最小可用 bucket 切换图。

`buckets=(B,)` 即固定 batch（不做桶切换）；`buckets=(1,2,4,8,16,32)` 为
active-batch 桶图；`sync_every` 控制逐 step `.any()`/压缩的频率。
"""

import torch

from fast_exit.model import FastS4DExitModel


class FastBucketExitModel:
    def __init__(self, payload, device=None, buckets=(1, 2, 4, 8, 16, 32),
                 sync_every=8, backend="cuda_graph"):
        self.payload = payload
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.buckets = sorted(int(b) for b in buckets)
        if not self.buckets:
            raise ValueError("buckets must not be empty")
        self.sync_every = int(sync_every)
        self.models = {
            B: FastS4DExitModel(payload, device=self.device, backend=backend,
                                batch_size=B)
            for B in self.buckets
        }
        self.graph_errors = {}
        self._captured_L = None
        self.d_output = self.models[self.buckets[0]].d_output

    def _next_bucket(self, n):
        for b in self.buckets:
            if b >= n:
                return b
        raise ValueError(f"active batch {n} exceeds max bucket {self.buckets[-1]}")

    def _capture_graphs(self, L):
        if self._captured_L == L:
            return
        for B in self.buckets:
            m = self.models[B]
            if m.backend == "cuda_graph":
                if not (m._graph_ready and m._graph_L == L):
                    m._ensure_graph(L)
                if m._graph_error:
                    self.graph_errors[B] = m._graph_error
            else:
                if m.policy._L != L:
                    m.policy.set_length(L)
        self._captured_L = L

    @torch.no_grad()
    def predict(self, x, sync_every=None):
        """x: (B,L,d_input)；返回 (final_logits [B,d_out], info)。"""
        x = torch.as_tensor(x, device=self.device,
                            dtype=self.models[self.buckets[0]]._input_dtype)
        if x.dim() != 3:
            raise ValueError(f"expected (B,L,d_input), got {tuple(x.shape)}")
        B, L, _ = x.shape
        if B == 0:
            raise ValueError("empty batch")
        if B > self.buckets[-1]:
            raise ValueError(
                f"batch {B} exceeds max bucket {self.buckets[-1]}")
        sync = int(sync_every or self.sync_every)
        self._capture_graphs(L)

        bucket = self._next_bucket(B)
        m = self.models[bucket]
        m._reset_state()
        active = torch.arange(B, device=self.device)
        final = torch.zeros(B, self.d_output, device=self.device)
        stop = torch.full((B,), -1, dtype=torch.long, device=self.device)

        for t in range(1, L + 1):
            Ba = int(active.numel())
            if Ba == 0:
                break
            m._x_buf.zero_()
            m._x_buf[:Ba].copy_(x[active, t - 1])
            m._step_t.fill_(float(t))
            if m.backend == "cuda_graph" and m._graph is not None:
                m._graph.replay()
            else:
                m._step_core()

            if t % sync != 0 and t != L:
                continue

            stopped = m.policy.stopped[:Ba]
            if bool(stopped.any()):
                gidx = active[stopped]
                final[gidx] = m._final[:Ba][stopped]
                stop[gidx] = m.policy.stop_step[:Ba][stopped]
                keep = ~stopped
                if not bool(keep.any()):
                    active = active[:0]
                    break
                new_active = active[keep]
                newBa = int(new_active.numel())
                keep_full = torch.zeros(bucket, dtype=torch.bool,
                                        device=self.device)
                keep_full[:Ba] = keep
                m.compact_(keep_full, newBa)
                active = new_active
                nb = self._next_bucket(newBa)
                if nb != bucket:
                    tgt = self.models[nb]
                    tgt.copy_state_from_(m, newBa)
                    m = tgt
                    bucket = nb

            if t == L:
                rem = active
                if rem.numel() > 0:
                    remBa = int(rem.numel())
                    final[rem] = m._final[:remBa]
                    stop[rem] = L - 1
                    active = active[:0]
                break

        stop = torch.where(stop < 0,
                           torch.full_like(stop, L - 1), stop)
        steps = stop + 1
        return final, {
            "stop_step": stop,
            "steps": steps,
            "backend": ("cuda_graph" if self.models[bucket].backend == "cuda_graph"
                        else "pytorch"),
            "graph_errors": dict(self.graph_errors),
            "buckets": list(self.buckets),
            "sync_every": sync,
            "policy": self.models[bucket].policy.describe(),
        }

    def describe(self):
        return {
            "buckets": list(self.buckets),
            "sync_every": self.sync_every,
            "backend": self.models[self.buckets[0]].backend,
            "graph_errors": dict(self.graph_errors),
            "policy": self.models[self.buckets[0]].policy.describe(),
        }
