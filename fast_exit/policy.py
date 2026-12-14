"""Batch=1 的 GPU 侧早退策略。

与 `policies/conf_step_exit.py` 语义一致，但所有状态（count/stopped/stop_step/
prev_pred）都是 GPU tensor，阈值由 `t`/`L` 张量计算，避免每步 Python 比较和
`.item()` 同步。这样整个 step（含策略）可以放进 CUDA Graph。
"""

import math

import torch

from policies import build_exit_policy
from policies.conf_step_exit import (
    AnnealedConfidenceStepExit,
    ComboStepExit,
    MarginStepExit,
    StaticConfidenceStepExit,
    ThreeStageExit,
)


def build_host_policy(family, params):
    """构造原模型的 CPU/GPU 策略对象（用于 parity/bench）。"""
    if family in (None, "none"):
        return build_exit_policy("none")
    p = params or {}
    common = dict(
        patience=int(p.get("patience", p.get("n", 3))),
        rho_min=float(p.get("rho_min", 0.10)),
        rho_max=float(p.get("rho_max", 1.0)),
        require_stable_pred=bool(p.get("require_stable_pred", p.get("stable", False))),
    )
    if family == "conf-static":
        return StaticConfidenceStepExit(tau=float(p["tau"]), **common)
    if family == "margin-static":
        return MarginStepExit(tau_margin=float(p["tau_margin"]), **common)
    if family == "combo-static":
        return ComboStepExit(tau_conf=float(p["tau_conf"]),
                             tau_margin=float(p["tau_margin"]), **common)
    if family == "conf-annealed":
        return AnnealedConfidenceStepExit(
            tau_hi=float(p["tau_hi"]), tau_lo=float(p["tau_lo"]),
            gamma=float(p.get("gamma", 1.0)), **common,
        )
    if family == "conf-3stage":
        return ThreeStageExit(
            tau1=float(p["tau1"]), tau2=float(p["tau2"]), tau3=float(p["tau3"]),
            n1=int(p["n1"]), n2=int(p["n2"]), n3=int(p["n3"]),
            b1=float(p.get("b1", 0.35)), b2=float(p.get("b2", 0.70)),
            rho_min=float(p.get("rho_min", 0.10)),
            rho_max=float(p.get("rho_max", 1.0)),
            require_stable_pred=bool(p.get("require_stable_pred", False)),
        )
    raise ValueError(f"unknown family: {family!r}")


class FastExitPolicy:
    def __init__(self, family, params, device, batch_size=1):
        self.family = family or "none"
        self.device = device
        self.batch_size = int(batch_size)
        p = params or {}
        self.patience = int(p.get("patience", p.get("n", 3)))
        self.rho_min = float(p.get("rho_min", 0.10))
        self.rho_max = float(p.get("rho_max", 1.0))
        self.stable = bool(p.get("require_stable_pred", p.get("stable", False)))
        self.tau = float(p.get("tau", 0.99))
        self.tau_margin = float(p.get("tau_margin", 0.8))
        self.tau_conf = float(p.get("tau_conf", 0.98))
        self.tau_hi = float(p.get("tau_hi", 0.999))
        self.tau_lo = float(p.get("tau_lo", 0.95))
        self.gamma = float(p.get("gamma", 1.0))
        self.tau1 = float(p.get("tau1", 0.999))
        self.tau2 = float(p.get("tau2", 0.99))
        self.tau3 = float(p.get("tau3", 0.95))
        self.n1 = int(p.get("n1", 5))
        self.n2 = int(p.get("n2", 3))
        self.n3 = int(p.get("n3", 2))
        self.b1 = float(p.get("b1", 0.35))
        self.b2 = float(p.get("b2", 0.70))
        self._t_min = None
        self._t_max = None
        self._L = None
        # 固定 buffer：CUDA Graph 捕获后不能在 reset/step 里重新分配
        B = self.batch_size
        self.stopped = torch.zeros(B, dtype=torch.bool, device=self.device)
        self.count = torch.zeros(B, dtype=torch.long, device=self.device)
        self.prev_pred = torch.full((B,), -1, dtype=torch.long, device=self.device)
        self.stop_step = torch.full((B,), -1, dtype=torch.long, device=self.device)

    def set_length(self, L):
        self._L = int(L)
        self._t_min = max(1, int(math.ceil(self.rho_min * self._L)))
        self._t_max = max(self._t_min, int(math.ceil(self.rho_max * self._L)))
        self._t_min_t = torch.tensor([self._t_min], dtype=torch.long, device=self.device)
        self._t_max_t = torch.tensor([self._t_max], dtype=torch.long, device=self.device)
        self._L_t = torch.tensor([float(self._L)], dtype=torch.float32, device=self.device)

    def reset(self):
        self.stopped.zero_()
        self.count.zero_()
        self.prev_pred.fill_(-1)
        self.stop_step.fill_(-1)

    def compact_(self, keep, n_keep):
        """把当前 bucket 的 keep 行压到前 n_keep 行（原地，保持 graph buffer 地址）。"""
        keep = keep.to(device=self.device, dtype=torch.bool)
        n_keep = int(n_keep)
        for name in ("stopped", "count", "prev_pred", "stop_step"):
            t = getattr(self, name)
            tmp = t[keep].clone()
            t.zero_()
            t[:n_keep].copy_(tmp)

    def load_active_from_(self, src, n):
        """从另一个 bucket 的 policy 复制前 n 个 active 样本（其余清零）。"""
        n = int(n)
        for name in ("stopped", "count", "prev_pred", "stop_step"):
            dst = getattr(self, name)
            s = getattr(src, name)
            dst.zero_()
            dst[:n].copy_(s[:n])

    def _threshold(self, t):
        if self.family == "conf-static":
            return torch.full_like(t, self.tau)
        if self.family == "margin-static":
            return torch.full_like(t, self.tau_margin)
        if self.family == "combo-static":
            return torch.full_like(t, self.tau_conf)
        if self.family == "conf-annealed":
            u = t / self._L_t.clamp_min(1.0)
            return self.tau_hi - (self.tau_hi - self.tau_lo) * u.pow(self.gamma)
        if self.family == "conf-3stage":
            u = t / self._L_t.clamp_min(1.0)
            tau1 = torch.full_like(u, self.tau1) if hasattr(self, "tau1") else torch.full_like(u, 0.999)
            # 3stage 的阈值由 _stage_threshold 单独处理；这里保留标量接口
            return tau1
        return torch.full_like(t, 1.0)

    def _stage(self, t):
        u = t / self._L_t.clamp_min(1.0)
        return torch.where(u < self.b1, 0,
                           torch.where(u < self.b2, 1, 2))

    def step(self, logits, t):
        probs = torch.softmax(logits, dim=-1)
        conf, pred = probs.max(dim=-1)
        margin = None
        if self.family in ("margin-static", "combo-static"):
            top2 = probs.topk(2, dim=-1).values
            margin = top2[:, 0] - top2[:, 1]

        active = ~self.stopped
        mature = t >= self._t_min_t
        hard = t >= self._t_max_t

        if self.family == "none":
            hit = torch.zeros_like(active)
        elif self.family == "conf-static":
            hit = conf >= self.tau
        elif self.family == "margin-static":
            hit = margin >= self.tau_margin
        elif self.family == "combo-static":
            hit = (conf >= self.tau_conf) & (margin >= self.tau_margin)
        elif self.family == "conf-annealed":
            hit = conf >= self._threshold(t)
        elif self.family == "conf-3stage":
            stage = self._stage(t)
            tau1 = getattr(self, "tau1", 0.999)
            tau2 = getattr(self, "tau2", 0.99)
            tau3 = getattr(self, "tau3", 0.95)
            tau = torch.where(stage == 0, torch.full_like(conf, tau1),
                              torch.where(stage == 1, torch.full_like(conf, tau2),
                                          torch.full_like(conf, tau3)))
            hit = conf >= tau
        else:
            raise ValueError(f"unknown family: {self.family}")

        if self.stable:
            same = (self.prev_pred < 0) | (pred == self.prev_pred)
            hit = hit & same
        self.prev_pred.copy_(pred.to(torch.long))

        ok = active & mature & hit
        self.count.copy_(torch.where(ok, self.count + 1,
                                     torch.zeros_like(self.count)))

        if self.family == "conf-3stage":
            stage = self._stage(t)
            need = torch.where(stage == 0, torch.full_like(self.count, self.n1),
                               torch.where(stage == 1, torch.full_like(self.count, self.n2),
                                           torch.full_like(self.count, self.n3)))
        else:
            need = torch.full_like(self.count, self.patience)

        soft = mature & (self.count >= need)
        stop = active & (soft | hard)
        self.stop_step.copy_(torch.where(stop & (self.stop_step < 0),
                                         t.long() - 1, self.stop_step))
        self.stopped.copy_(self.stopped | stop)
        return self.stopped, self.stop_step

    def describe(self):
        return (f"fast({self.family}, rho=[{self.rho_min},{self.rho_max}], "
                f"patience={self.patience}, stable={self.stable})")
