"""FP fast 的 batch / bucket CUDA Graph 运行时。

复用 `FastS4DExitModel`（折叠权重 + `_step_core`）：
- 每个 batch bucket 是一个 `FastS4DExitModel(batch_size=B)`；
- chunk graph 捕获 `chunk_size` 步的 **无 mask / 无策略** 前向（`mask=False`），
  同时把每步 logits 写入 `logits_buf`；
- chunk 末在 GPU 上按 `conf-static` 向量化判退（与 quant B4 相同语义），
  再对 active batch 压缩，并按最小可用 bucket 切换图。

`buckets=(B,)` 即固定 batch；`buckets=(1,2,4,8,16,32)` 为 active-batch 桶图。
chunk 路径支持 `conf-static`（非 stable）与 `none`；其他策略请使用
`FastS4DExitModel` 的逐 step 路径。
"""

import math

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
        fam = self.models[self.buckets[0]].policy.family
        stable = getattr(self.models[self.buckets[0]].policy, "stable", False)
        if fam not in ("none", "conf-static") or (fam == "conf-static" and stable):
            raise NotImplementedError(
                "FastBucketExitModel 的 chunk graph 目前支持 conf-static(非 stable) "
                f"与 none；收到 family={fam!r}, stable={stable}")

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
        logits_buf = torch.zeros(B, T, self.d_output, device=self.device)
        rec = {"graph": None, "x_chunk": x_chunk, "logits": logits_buf,
               "error": None, "T": T}

        def _chunk_forward():
            for j in range(T):
                m._step_t.add_(1.0)
                m._step_core(apply_policy=False, x=x_chunk[:, j], mask=False,
                             logits_out=logits_buf, step_index=j)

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
                        _chunk_forward()
                torch.cuda.current_stream().wait_stream(side)
                torch.cuda.synchronize()
                m._reset_state()
                m._step_t.fill_(0.0)
                g = torch.cuda.CUDAGraph()
                with torch.no_grad(), torch.cuda.graph(g):
                    _chunk_forward()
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
        pol = m.policy
        vec_conf = pol.family == "conf-static"
        tau = float(getattr(pol, "tau", 0.0))
        patience = int(getattr(pol, "patience", 1))
        t_min = max(1, int(math.ceil(float(pol.rho_min) * L)))
        t_max = max(t_min, int(math.ceil(float(pol.rho_max) * L)))
        m._reset_state()
        m._step_t.fill_(0.0)

        active = torch.arange(B, device=self.device)
        final = torch.zeros(B, self.d_output, device=self.device)
        stop = torch.full((B,), -1, dtype=torch.long, device=self.device)
        count_vec = torch.zeros(B, dtype=torch.long, device=self.device)
        T = self.chunk_size

        for t0 in range(0, L, T):
            Ba = int(active.numel())
            if Ba == 0:
                break
            rec = self._recs[(bucket, L)]
            x_chunk, logits_buf = rec["x_chunk"], rec["logits"]
            x_chunk.zero_()
            T_real = min(T, L - t0)
            x_chunk[:Ba, :T_real].copy_(x[active, t0:t0 + T_real])
            m._step_t.fill_(float(t0))
            if rec["graph"] is not None:
                rec["graph"].replay()
            else:
                for j in range(T):
                    m._step_t.add_(1.0)
                    m._step_core(apply_policy=False, x=x_chunk[:, j],
                                 mask=False, logits_out=logits_buf,
                                 step_index=j)

            if vec_conf:
                logits_t = logits_buf[:Ba, :T_real]
                steps_t = torch.arange(t0 + 1, t0 + T_real + 1,
                                       device=self.device)
                probs = torch.softmax(logits_t.float(), dim=-1)
                conf = probs.max(dim=-1).values
                mature = (steps_t >= t_min).view(1, T_real)
                hit = (conf >= tau) & mature
                fail = (~hit).to(torch.int32)
                idxs = torch.arange(1, T_real + 1,
                                    device=self.device).view(1, T_real)
                last_fail = torch.cummax(fail * idxs, dim=1).values
                run = idxs - last_fail + torch.where(
                    last_fail == 0, count_vec.view(-1, 1), 0)
                soft = mature & (run >= patience)
                hard = (steps_t >= t_max).view(1, T_real)
                stop_c = soft | hard
                any_stop = stop_c.any(dim=1)
                j_stop = stop_c.to(torch.int64).argmax(dim=1)
                rows = torch.arange(Ba, device=self.device)[any_stop]
                if rows.numel() > 0:
                    final[active[rows]] = logits_t[rows, j_stop[rows]]
                    stop[active[rows]] = t0 + j_stop[rows]
                if t0 + T_real >= L:
                    rowsu = torch.arange(Ba, device=self.device)[~any_stop]
                    if rowsu.numel() > 0:
                        final[active[rowsu]] = logits_t[rowsu, T_real - 1]
                        stop[active[rowsu]] = L - 1
                count_vec = run[:, -1]
                keep = ~any_stop
                if not bool(keep.all()):
                    new_active = active[keep]
                    newBa = int(new_active.numel())
                    if newBa == 0:
                        active = active[:0]
                        break
                    keep_full = torch.zeros(bucket, dtype=torch.bool,
                                            device=self.device)
                    keep_full[:Ba] = keep
                    m.compact_(keep_full, newBa)
                    active = new_active
                    count_vec = count_vec[keep]
                    nb = self._next_bucket(newBa)
                    if nb != bucket:
                        tgt = self.models[nb]
                        tgt.copy_state_from_(m, newBa)
                        m = tgt
                        bucket = nb
                if t0 + T_real >= L:
                    break
            else:
                # policy = none：只在最后一个 chunk 写 final
                if t0 + T_real >= L:
                    final[active] = logits_buf[:Ba, T_real - 1]
                    stop[active] = L - 1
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
