"""Batch=1 fast S4D early-exit model.

特点：
- 扁平参数（encoder + 每层 A_bar/B_bar/C/D/W/b/ln + decoder），不依赖原模块树；
- 只支持 batch=1；
- 所有运行时状态是固定 buffer，可在 CUDA Graph 捕获后原地复用；
- 早退阈值/停止条件全部在 GPU tensor 上计算，停止后 mask 掉 state/pool 更新。
"""

import torch
import torch.nn.functional as F

from fast_exit.graph import GraphStepper
from fast_exit.policy import FastExitPolicy

FORMAT = "s4d-fast-exit-v1"


class FastS4DExitModel(GraphStepper):
    def __init__(self, payload, device=None, backend=None, batch_size=1):
        if payload.get("format") != FORMAT:
            raise ValueError(f"unsupported fast model format: {payload.get('format')!r}")
        self.payload = payload
        self.config = payload["config"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.d_input = int(self.config["d_input"])
        self.d_model = int(self.config["d_model"])
        self.d_output = int(self.config["d_output"])
        self.prenorm = bool(self.config.get("prenorm", False))
        self.seq_len = int(self.config.get("seq_len", 0) or 0)
        self.batch_size = int(batch_size)

        p = payload["params"]
        self.encoder_w = self._t(p["encoder_w"])
        self.encoder_b = self._t(p["encoder_b"])
        self.decoder_w = self._t(p["decoder_w"])
        self.decoder_b = self._t(p["decoder_b"])
        self.layers = []
        for layer in p["layers"]:
            self.layers.append({k: self._t(v) for k, v in layer.items()})

        policy_doc = payload.get("exit_policy") or {"family": "none", "params": {}}
        self.policy = FastExitPolicy(policy_doc.get("family", "none"),
                                     policy_doc.get("params", {}), self.device,
                                     batch_size=self.batch_size)

        A = self.layers[0]["A_bar"]
        # 每层一个独立的 recurrent state
        self._states = [
            torch.zeros(self.batch_size, self.d_model, A.shape[-1], dtype=A.dtype,
                        device=self.device)
            for _ in self.layers
        ]
        self._pool = torch.zeros(self.batch_size, self.d_model, dtype=self.encoder_w.dtype,
                                 device=self.device)
        self._final = torch.zeros(self.batch_size, self.d_output, dtype=self.decoder_w.dtype,
                                  device=self.device)
        self._x_buf = torch.zeros(self.batch_size, self.d_input, dtype=self.encoder_w.dtype,
                                  device=self.device)
        self._step_t = torch.ones(1, dtype=torch.float32, device=self.device)
        self._input_dtype = self.encoder_w.dtype

        requested = backend or payload.get("backend") or "auto"
        self._init_graph_backend(requested, self.device)

    def _t(self, x):
        return torch.as_tensor(x, device=self.device).contiguous()

    # ------------------------------------------------------------------
    # state / length
    # ------------------------------------------------------------------
    def _reset_state(self):
        for state in self._states:
            state.zero_()
        self._pool.zero_()
        self._final.zero_()
        self._step_t.fill_(1.0)
        self.policy.reset()

    def copy_state_from_(self, src, n):
        """从另一 batch bucket 的模型复制前 n 个 active 样本的 state/pool/final/policy。"""
        n = int(n)
        for dst, s in zip(self._states, src._states):
            dst.zero_()
            dst[:n].copy_(s[:n])
        self._pool.zero_()
        self._pool[:n].copy_(src._pool[:n])
        self._final.zero_()
        self._final[:n].copy_(src._final[:n])
        self.policy.load_active_from_(src.policy, n)

    def compact_(self, keep, n_keep):
        """原地压缩当前 bucket 的 active 行；keep 长度 = batch_size。"""
        keep = keep.to(device=self.device, dtype=torch.bool)
        n_keep = int(n_keep)
        for state in self._states:
            tmp = state[keep].clone()
            state.zero_()
            state[:n_keep].copy_(tmp)
        tmp = self._pool[keep].clone()
        self._pool.zero_()
        self._pool[:n_keep].copy_(tmp)
        tmp = self._final[keep].clone()
        self._final.zero_()
        self._final[:n_keep].copy_(tmp)
        self.policy.compact_(keep, n_keep)

    # ------------------------------------------------------------------
    # core step
    # ------------------------------------------------------------------
    def _step_core(self, apply_policy=True, x=None, mask=True,
                   logits_out=None, step_index=None):
        B = self.batch_size
        inp = self._x_buf if x is None else x
        u = F.linear(inp, self.encoder_w, self.encoder_b)  # (B,H)
        if mask:
            active = ~self.policy.stopped                           # (B,)
            for state, layer in zip(self._states, self.layers):
                u_in = u
                z = (F.layer_norm(u_in, (self.d_model,), layer["ln_w"],
                                  layer["ln_b"], eps=1e-5)
                     if self.prenorm else u_in)
                # 与 S4DRecurrentKernel.forward_step 保持相同的原地运算顺序，
                # 以降低 1600 步累计的 float32 漂移。
                new_state = state.clone()
                new_state.mul_(layer["A_bar"]).addcmul_(layer["B_bar"], z.unsqueeze(-1))
                state.copy_(torch.where(active.view(B, 1, 1), new_state, state))
                y = 2.0 * (layer["C"] * state).sum(dim=-1).real  # (B,H)
                y.addcmul_(layer["D"], z)
                y = F.gelu(y)
                y = F.linear(y, layer["W"], layer["b"])
                y = F.glu(y, dim=-1)
                u_new = y + u_in
                if not self.prenorm:
                    u_new = F.layer_norm(u_new, (self.d_model,),
                                         layer["ln_w"], layer["ln_b"], eps=1e-5)
                u = torch.where(active.view(B, 1), u_new, u_in)

            pool_new = self._pool.clone()
            pool_new.add_(u)
            self._pool.copy_(torch.where(active.view(B, 1), pool_new, self._pool))
            logits = F.linear(self._pool / self._step_t,
                              self.decoder_w, self.decoder_b)

            # 先冻结 final（退出时刻语义），再更新 policy
            self._final.copy_(torch.where(self.policy.stopped.view(B, 1),
                                          self._final, logits))
            if apply_policy:
                self.policy.step(logits, self._step_t.long())
            return logits

        # chunk 前向快速路径：无策略、无 active mask（chunk 末统一判退）
        for state, layer in zip(self._states, self.layers):
            u_in = u
            z = (F.layer_norm(u_in, (self.d_model,), layer["ln_w"],
                              layer["ln_b"], eps=1e-5)
                 if self.prenorm else u_in)
            state.mul_(layer["A_bar"]).addcmul_(layer["B_bar"], z.unsqueeze(-1))
            y = 2.0 * (layer["C"] * state).sum(dim=-1).real  # (B,H)
            y.addcmul_(layer["D"], z)
            y = F.gelu(y)
            y = F.linear(y, layer["W"], layer["b"])
            y = F.glu(y, dim=-1)
            u_new = y + u_in
            if not self.prenorm:
                u_new = F.layer_norm(u_new, (self.d_model,),
                                     layer["ln_w"], layer["ln_b"], eps=1e-5)
            u = u_new
        self._pool.add_(u)
        logits = F.linear(self._pool / self._step_t, self.decoder_w, self.decoder_b)
        if logits_out is not None and step_index is not None:
            logits_out[:, step_index].copy_(logits)
        if apply_policy:
            self._final.copy_(logits)
            self.policy.step(logits, self._step_t.long())
        return logits

    def describe(self):
        return {
            "format": FORMAT,
            "backend": self.backend,
            "policy": self.policy.describe(),
            "d_input": self.d_input,
            "d_model": self.d_model,
            "d_output": self.d_output,
            "prenorm": self.prenorm,
        }


def load_fast_exit_model(path, device=None, backend=None):
    payload = torch.load(path, map_location="cpu")
    return FastS4DExitModel(payload, device=device, backend=backend)
