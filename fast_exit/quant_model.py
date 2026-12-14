"""Batch=1 fake-quant fast early-exit model（CUDA Graph + GPU 策略）。

与 FP 版 `FastS4DExitModel` 共用：
- `fast_exit.graph.GraphStepper` 的 graph 捕获/回放/fallback；
- `fast_exit.policy.FastExitPolicy` 的 GPU 侧早退策略；
- 单文件 payload 的 `config` / `exit_policy` / `backend` 字段约定。

与 FP 版不同的是：这里不折叠成扁平参数，而是**直接复用现有量化模型模块**
（`QuantS4DClassification` 的 backbone.forward_step / q_head / decoder 与全部
UniformQuantizer），只把状态、池化、final、step_t 换成固定 buffer，从而满足
CUDA Graph 的原地复用要求。
"""

import torch

from fast_exit.graph import GraphStepper
from fast_exit.policy import FastExitPolicy

FORMAT = "s4d-fast-exit-v2-quant"


class QuantFastS4DExitModel(GraphStepper):
    def __init__(self, model, config, policy_doc=None, device=None, backend=None):
        self.model = model
        self.config = dict(config)
        self.device = torch.device(device or next(model.parameters()).device)
        self.d_input = int(self.config["d_input"])
        self.d_model = int(self.config["d_model"])
        self.d_output = int(self.config["d_output"])
        self.prenorm = bool(self.config.get("prenorm", False))
        self.seq_len = int(self.config.get("seq_len", 0) or 0)

        cfg = model.cfg
        self._input_dtype = torch.float32
        self._q_head_active = bool(
            cfg.quantize_activations and (model.q_head.enabled or model.q_head.observing)
        )

        policy_doc = policy_doc or {"family": "none", "params": {}}
        self.policy = FastExitPolicy(
            policy_doc.get("family", "none"),
            policy_doc.get("params", {}),
            self.device,
        )

        # 固定 buffer（capture 后只能原地更新，不能重新分配/绑定）
        self._states = []
        for layer in model.backbone.s4_layers:
            kernel = layer.kernel
            self._states.append(
                torch.zeros(1, kernel.H, kernel.N_half, dtype=torch.cfloat,
                            device=self.device)
            )
        self._state_prev = [torch.empty_like(s) for s in self._states]
        self._pool = torch.zeros(1, self.d_model, dtype=torch.float32,
                                 device=self.device)
        self._final = torch.zeros(1, self.d_output, dtype=torch.float32,
                                  device=self.device)
        self._x_buf = torch.zeros(1, self.d_input, dtype=torch.float32,
                                  device=self.device)
        self._step_t = torch.ones(1, dtype=torch.float32, device=self.device)

        requested = backend or self.config.get("backend") or "auto"
        self._init_graph_backend(requested, self.device)

    # ------------------------------------------------------------------
    # 固定 buffer / 单步
    # ------------------------------------------------------------------
    def _reset_state(self):
        for state, prev in zip(self._states, self._state_prev):
            state.zero_()
            prev.zero_()
        self._pool.zero_()
        self._final.zero_()
        self._step_t.fill_(1.0)
        self.policy.reset()

    def _step_core(self, apply_policy=True):
        active = ~self.policy.stopped                     # (1,)
        for state, prev in zip(self._states, self._state_prev):
            prev.copy_(state)

        # 复用量化骨干的逐步前向（encoder/q_in/各层/q_block 全部量化算子）
        u = self.model.backbone.forward_step(self._x_buf, states=self._states)

        # 已退出样本冻结状态/池化（与 FP fast 的 where 语义一致）
        mask = active.view(1, 1, 1)
        for state, prev in zip(self._states, self._state_prev):
            # torch.where 在旧版 torch 上对 complex 支持不稳定，实/虚部分别 mask
            state.copy_(torch.complex(
                torch.where(mask, state.real, prev.real),
                torch.where(mask, state.imag, prev.imag),
            ))
        pool_new = self._pool + u
        self._pool.copy_(torch.where(active.view(1, 1), pool_new, self._pool))

        feats = self._pool / self._step_t
        if self._q_head_active:
            feats = self.model.q_head(feats)
        logits = self.model.decoder(feats)

        # 先冻结 final（退出时刻语义），再更新策略
        self._final.copy_(torch.where(self.policy.stopped.view(1, 1),
                                      self._final, logits))
        if apply_policy:
            self.policy.step(logits, self._step_t.long())
        return logits

    # ------------------------------------------------------------------
    def describe(self):
        qcfg = self.model.cfg
        return {
            "format": FORMAT,
            "backend": self.backend,
            "policy": self.policy.describe(),
            "d_input": self.d_input,
            "d_model": self.d_model,
            "d_output": self.d_output,
            "prenorm": self.prenorm,
            "quant": qcfg.describe(),
        }
