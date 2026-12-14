"""FP fast 的 batch / bucket CUDA Graph 运行时。

复用 `FastS4DExitModel`（折叠权重 + `_step_core`）与 `FastExitPolicy`：
- 每个 batch bucket 是一个 `FastS4DExitModel(batch_size=B)`；
- 每个 bucket 捕获一个 **chunk graph**（chunk_size 步，策略状态在 graph 内）；
- chunk 边界做 active batch 压缩，并按最小可用 bucket 切换图。

`buckets=(B,)` 即固定 batch（不做桶切换）；`buckets=(1,2,4,8,16,32)` 为
active-batch 桶图。该实现与 quant B4 的 bucket graph 思路一致，只是把
`_step_core` 换成 FP fast 的折叠递推。
"""

import torch

from fast_exit.model import FastS4DExitModel


class FastBucketExitModel:
    def __init__(self, payload, device=None, buckets=(1, 2, 4, 8, 16, 32),
                 chunk_size=32, backend="cuda_graph"):
        self.payload = payload
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.buckets = sorted(int(b) for b in buckets)
        if not self.buckets:
            raise ValueError("buckets must not be empty")
        self.chunk_size = int(chunk_size)
        self.requested_backend = backend or "cuda_graph"
        self.backend = ("cuda_graph"
                        if self.requested_backend == "cuda_graph"
                        and self.device.type == "cuda" else "pytorch")
        self.models = {
            B: FastS4DExitModel(payload, device=self.device,
                                backend="pytorch", batch_size=B)
            for B in self.buckets
        }
        self.graph_errors = {}
        self._recs = {}
        self._captured_L = None
        self.d_output = self.models[self.buckets[0]].d_output
        self.d_input = self.models[self.buckets[0]].d_input

    def _next_bucket(self, n):
        for b in self.buckets:
            if b >= n:
                return b
        raise ValueError(f"active batch {n} exceeds max bucket {self.buckets[-1]}")

    def _capture(self, B, L):
        m = self.models[B]
        m.policy.set_length(L)
        T = self.chunk_size
        x_chunk = torch.zeros(B, T, self.d_input, device=self.device)
        rec = {"graph": None, "x_chunk": x_chunk, "error": None, "T": T}
        if self.backend == "cuda_graph":
            try:
                m._reset_state()
                m._step_t.fill_(0.0)
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.no_grad(), torch.cuda.stream(side):
                    for _ in range(2):
                        m._reset_state()
                        m._step_t.fill_(0.0)
                        for j in range(T):
                            m._step_t.add_(1.0)
                            m._step_core(x=x_chunk[:, j])
                torch.cuda.current_stream().wait_stream(side)
                torch.cuda.synchronize()
                m._reset_state()
                m._step_t.fill_(0.0)
                g = torch.cuda.CUDAGraph()
                with torch.no_grad(), torch.cuda.graph(g):
                    for j in range(T):
                        m._step_t.add_(1.0)
                        m._step_core(x=x_chunk[:, j])
                rec["graph"] = g
                g.replay()
                torch.cuda.synchronize()
                m._reset_state()
                m._step_t.fill_(0.0)
            except Exception as exc:  # pragma: no cover
                rec["error"] = repr(exc)
                self.graph_errors[B] = rec["error"]
                m._reset_state()
                m._step_t.fill_(0.0)
        self._recs[(B, L)] = rec

    def _ensure_graphs(self, L):
        if self._captured_L == L:
            return
        for B in self.buckets:
            if (B, L) not in self._recs:
                self._capture(B, L)
        self._captured_L = L

    @torch.no_grad()
    def predict(self, x):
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
        self._ensure_graphs(L)

        bucket = self._next_bucket(B)
        m = self.models[bucket]
        m._reset_state()
        m._step_t.fill_(0.0)
        active = torch.arange(B, device=self.device)
        final = torch.zeros(B, self.d_output, device=self.device)
        stop = torch.full((B,), -1, dtype=torch.long, device=self.device)
        T = self.chunk_size

        for t0 in range(0, L, T):
            Ba = int(active.numel())
            if Ba == 0:
                break
            rec = self._recs[(bucket, L)]
            x_chunk = rec["x_chunk"]
            x_chunk.zero_()
            T_real = min(T, L - t0)
            x_chunk[:Ba, :T_real].copy_(x[active, t0:t0 + T_real])
            m._step_t.fill_(float(t0))
            if rec["graph"] is not None:
                rec["graph"].replay()
            else:
                for j in range(T):
                    m._step_t.add_(1.0)
                    m._step_core(x=x_chunk[:, j])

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

            if t0 + T_real >= L:
                rem = active
                if rem.numel() > 0:
                    remBa = int(rem.numel())
                    final[rem] = m._final[:remBa]
                    stop[rem] = L - 1
                    active = active[:0]
                break

        stop = torch.where(stop < 0, torch.full_like(stop, L - 1), stop)
        steps = stop + 1
        rec = self._recs[(bucket, L)]
        return final, {
            "stop_step": stop,
            "steps": steps,
            "backend": ("cuda_graph" if rec["graph"] is not None else "pytorch"),
            "graph_errors": dict(self.graph_errors),
            "buckets": list(self.buckets),
            "chunk_size": self.chunk_size,
            "policy": self.models[bucket].policy.describe(),
        }

    def describe(self):
        return {
            "buckets": list(self.buckets),
            "chunk_size": self.chunk_size,
            "backend": self.backend,
            "graph_errors": dict(self.graph_errors),
            "policy": self.models[self.buckets[0]].policy.describe(),
        }
