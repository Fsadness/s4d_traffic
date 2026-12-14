"""FP-fast 的 batch / bucket CUDA Graph 运行时（5 类自适应 + 固定截断兼容）。

复用 `FastS4DExitModel`（折叠权重 + `_step_core`）与 `policies.chunk_exit`
（5 类自适应策略的 chunk 级判定）：
- 每个 batch bucket 是一个 `FastS4DExitModel(batch_size=B)`；
- chunk graph 捕获 `chunk_size` 步的**无 mask / 无策略**前向，并写出每步 logits；
- 对于自适应策略，预热门控前缀（`t < t_min`）整段一张 prefix graph，之后才按
  chunk 分段；
- 固定截断/no-early 走 `family="none"`：把输入截到 T 后直接用同一套 bucket
  chunk 图跑满 T 步（无需策略）。
"""

import torch

from fast_exit.model import FastS4DExitModel
from policies.chunk_exit import (
    FAMILIES, gate_len_for, init_state, is_adaptive, plan_chunk,
)

DEFAULT_CHUNK = 32


class FastBucketExitModel:
    def __init__(self, payload, device=None, buckets=(1, 2, 4, 8, 16, 32),
                 chunk_size=DEFAULT_CHUNK, backend="cuda_graph"):
        self.payload = payload
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.buckets = sorted(int(b) for b in buckets)
        if not self.buckets:
            raise ValueError("buckets must not be empty")
        self.chunk_size = int(chunk_size)
        policy_doc = payload.get("exit_policy") or {"family": "none", "params": {}}
        self.family = policy_doc.get("family", "none") or "none"
        self.policy_params = dict(policy_doc.get("params", {}) or {})
        if self.family not in (None, "none") and self.family not in FAMILIES:
            raise NotImplementedError(
                f"FastBucketExitModel 不支持策略族 {self.family!r}")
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
        self._captured_key = None
        self.d_output = self.models[self.buckets[0]].d_output
        self.d_input = self.models[self.buckets[0]].d_input

    def _next_bucket(self, n):
        for b in self.buckets:
            if b >= n:
                return b
        raise ValueError(f"active batch {n} exceeds max bucket {self.buckets[-1]}")

    def _capture(self, B, T):
        m = self.models[B]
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
                self.graph_errors[f"{B}@{T}"] = rec["error"]
                m._reset_state()
                m._step_t.fill_(0.0)
        self._recs[(B, T)] = rec

    def _ensure(self, gate):
        key = (self.chunk_size, gate)
        if self._captured_key == key:
            return
        for B in self.buckets:
            if (B, self.chunk_size) not in self._recs:
                self._capture(B, self.chunk_size)
            if gate > 0 and (B, gate) not in self._recs:
                self._capture(B, gate)
        self._captured_key = key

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

        gate = 0
        if self.family != "none":
            gate = gate_len_for(self.family, self.policy_params, L)
            gate = min(gate, L - 1)
        self._ensure(gate)
        T = self.chunk_size

        bucket = self._next_bucket(B)
        m = self.models[bucket]
        m._reset_state()
        m._step_t.fill_(0.0)
        active = torch.arange(B, device=self.device)
        final = torch.zeros(B, self.d_output, device=self.device)
        stop = torch.full((B,), -1, dtype=torch.long, device=self.device)
        state = init_state(B, self.device)
        t_start = 0

        # 预热门控前缀：整段一张图，不判退
        if gate > 0:
            rec = self._recs[(bucket, gate)]
            x_chunk, logits_buf = rec["x_chunk"], rec["logits"]
            x_chunk.zero_()
            x_chunk[:B, :gate].copy_(x[:, :gate])
            m._step_t.fill_(0.0)
            if rec["graph"] is not None:
                rec["graph"].replay()
            else:
                for j in range(gate):
                    m._step_t.add_(1.0)
                    m._step_core(apply_policy=False, x=x_chunk[:, j], mask=False,
                                 logits_out=logits_buf, step_index=j)
            if self.family != "none":
                # 前缀 t < t_min：count 必为 0；stable 策略只需上一步 pred。
                stable = bool(self.policy_params.get(
                    "require_stable_pred",
                    self.policy_params.get("stable", False)))
                if stable:
                    probs = torch.softmax(logits_buf[:B, gate - 1].float(),
                                          dim=-1)
                    prev_pred = probs.argmax(dim=-1).long()
                else:
                    prev_pred = torch.full((B,), -1, dtype=torch.long,
                                           device=self.device)
                state = {"count": torch.zeros(B, dtype=torch.long,
                                              device=self.device),
                         "prev_pred": prev_pred}
            t_start = gate

        for t0 in range(t_start, L, T):
            Ba = int(active.numel())
            if Ba == 0:
                break
            T_real = min(T, L - t0)
            rec = self._recs[(bucket, T)]
            x_chunk, logits_buf = rec["x_chunk"], rec["logits"]
            x_chunk.zero_()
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
            logits_t = logits_buf[:Ba, :T_real]

            if self.family == "none":
                if t0 + T_real >= L:
                    final[active] = logits_t[:, -1]
                    stop[active] = L - 1
                    active = active[:0]
                    break
                continue

            out = plan_chunk(logits_t, t0, L, self.family,
                             self.policy_params, state)
            any_stop = out["any_stop"]
            j_stop = out["j_stop"]
            rows = torch.arange(Ba, device=self.device)[any_stop]
            if rows.numel() > 0:
                final[active[rows]] = logits_t[rows, j_stop[rows]]
                stop[active[rows]] = t0 + j_stop[rows]
            if t0 + T_real >= L:
                rowsu = torch.arange(Ba, device=self.device)[~any_stop]
                if rowsu.numel() > 0:
                    final[active[rowsu]] = logits_t[rowsu, T_real - 1]
                    stop[active[rowsu]] = L - 1
            keep = ~any_stop
            count_next = out["count"]
            prev_next = out["prev_pred"]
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
                count_next = count_next[keep]
                prev_next = prev_next[keep]
                nb = self._next_bucket(newBa)
                if nb != bucket:
                    tgt = self.models[nb]
                    tgt.copy_state_from_(m, newBa)
                    m = tgt
                    bucket = nb
            state = {"count": count_next, "prev_pred": prev_next}
            if t0 + T_real >= L:
                break

        stop = torch.where(stop < 0, torch.full_like(stop, L - 1), stop)
        steps = stop + 1
        return final, {
            "stop_step": stop,
            "steps": steps,
            "backend": ("cuda_graph" if self.backend == "cuda_graph"
                        else "pytorch"),
            "graph_errors": dict(self.graph_errors),
            "buckets": list(self.buckets),
            "chunk_size": self.chunk_size,
            "gate_len": gate,
            "policy": self.models[bucket].policy.describe(),
        }

    def describe(self):
        return {
            "buckets": list(self.buckets),
            "chunk_size": self.chunk_size,
            "backend": self.backend,
            "family": self.family,
            "gate_len": (gate_len_for(self.family, self.policy_params,
                                      int(self.payload.get("config", {}).get("seq_len", 0) or 0))
                         if self.family != "none" else 0),
            "graph_errors": dict(self.graph_errors),
            "policy": self.models[self.buckets[0]].policy.describe(),
        }
