"""推理期早退策略：置信度 / margin / 动态阈值 / 三段阈值。

本模块是**运行时策略与离线回放的唯一事实源**：

- 运行时：`Model.forward_step` 每步调用 `should_stop(logits, step, total_steps)`；
- 离线：`simulate_exit(policy, conf, margin, pred, L)` 直接调用同一个 `policy.step(...)`，
  因此不存在“调参一套、部署一套”的偏差。

策略语义（t 为 1-based 执行步数，u = t / L）：

    t_min = ceil(rho_min * L)                  # warm-up，之前不允许退出
    t_max = max(t_min, ceil(rho_max * L))      # 硬预算，到点强制退出
    T     = min{ t >= t_min : cond_t 连续 n 步为真 }   # 且 T <= t_max
    cond_t = score_t >= tau(u)                 # 可选：最近 n 步预测类别一致

- 退出时使用第 T 步的 logits（由模型侧 `_final_logits` 保证）。
- 已停止样本必须持续返回 True（单调性）。
- 策略状态必须按 batch 重置；模型在 `reset_state` 中负责调用 `policy.reset`。

设计依据见 `research/early_exit_rule_design.md` 与 `research/early_exit_suggestion.md`。
"""

import math
import warnings

import torch


# ----------------------------------------------------------------------
# 公共工具
# ----------------------------------------------------------------------
def _budget(total_steps, rho):
    """比例预算 -> 步数（1-based 上限），total_steps 为空时返回 None。"""
    if not total_steps:
        return None
    return max(1, int(math.ceil(float(rho) * int(total_steps))))


def _annealed_threshold(t, total_steps, tau_hi, tau_lo, gamma):
    """tau(u) = tau_hi - (tau_hi - tau_lo) * u**gamma，u = t / L。"""
    L = max(int(total_steps or 0), 1)
    u = min(max(float(t) / float(L), 0.0), 1.0)
    return float(tau_hi) - (float(tau_hi) - float(tau_lo)) * (u ** float(gamma))


# ----------------------------------------------------------------------
# 公共骨架
# ----------------------------------------------------------------------
class _BudgetedExitBase:
    """预算层（warm-up / 硬上限）+ 持续窗口层的公共实现。"""

    name = "base"
    _needs_margin = False

    def __init__(self, patience=3, rho_min=0.10, rho_max=1.0,
                 require_stable_pred=False):
        if int(patience) < 1:
            raise ValueError(f"patience must be >= 1, got {patience!r}")
        if not (0.0 <= float(rho_min) <= float(rho_max) <= 1.0):
            raise ValueError(
                f"require 0 <= rho_min <= rho_max <= 1, got "
                f"rho_min={rho_min!r}, rho_max={rho_max!r}"
            )
        self.patience = int(patience)
        self.rho_min = float(rho_min)
        self.rho_max = float(rho_max)
        self.require_stable_pred = bool(require_stable_pred)

        self.stopped = None
        self.count = None
        self._prev_pred = None
        self._total_steps = 0
        self._t_min = None
        self._t_max = None

    # ---- 生命周期 ----
    def reset(self, batch_size, total_steps=None, device=None):
        batch_size = int(batch_size)
        self._total_steps = int(total_steps or 0)
        self.stopped = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self.count = torch.zeros(batch_size, dtype=torch.long, device=device)
        self._prev_pred = torch.full((batch_size,), -1, dtype=torch.long, device=device)
        if self._total_steps:
            self._t_min = _budget(self._total_steps, self.rho_min)
            self._t_max = _budget(self._total_steps, self.rho_max)
            self._t_max = max(self._t_max, self._t_min)
        else:
            self._t_min = None
            self._t_max = None

    def select_active(self, keep):
        """ragged batching：把内部状态压缩到仍活跃的样本。"""
        if self.stopped is None:
            return
        keep = keep.to(device=self.stopped.device, dtype=torch.bool)
        if keep.numel() != self.stopped.numel():
            raise ValueError("keep mask size does not match policy state")
        self.stopped = self.stopped[keep]
        self.count = self.count[keep]
        if self._prev_pred is not None:
            self._prev_pred = self._prev_pred[keep]

    # ---- 子类实现 ----
    def _threshold(self, t, total_steps):
        raise NotImplementedError

    def _hit(self, conf, margin, t, total_steps):
        return conf >= self._threshold(t, total_steps)

    def _patience_at(self, t, total_steps):
        return self.patience

    def describe(self):
        raise NotImplementedError

    def state_dict(self):
        return dict(name=self.name, patience=self.patience, rho_min=self.rho_min,
                    rho_max=self.rho_max,
                    require_stable_pred=self.require_stable_pred)

    # ---- 单步决策（运行时与离线共用）----
    def step(self, conf, margin, pred, t, total_steps):
        """返回 (B,) bool；t 为 1-based 执行步数。"""
        batch = int(conf.shape[0])
        device = conf.device
        L = int(total_steps or self._total_steps or 0)

        if self.stopped is None or self.stopped.shape[0] != batch or self._total_steps != L:
            self.reset(batch, L, device)

        hard = torch.zeros(batch, dtype=torch.bool, device=device)
        if self._t_max is not None and int(t) >= self._t_max:
            hard = torch.ones(batch, dtype=torch.bool, device=device)

        mature = (self._t_min is None) or (int(t) >= self._t_min)
        if mature:
            hit = self._hit(conf, margin, int(t), L)
            if self.require_stable_pred:
                same = (self._prev_pred < 0) | (pred == self._prev_pred)
                ok = hit & same
            else:
                ok = hit
            self.count = torch.where(ok, self.count + 1, torch.zeros_like(self.count))
            need = int(self._patience_at(int(t), L))
            soft = self.count >= need
        else:
            # warm-up 内的命中不计入连续窗口，避免“冷启动高置信”被带到 t_min
            self.count = torch.zeros_like(self.count)
            soft = torch.zeros(batch, dtype=torch.bool, device=device)

        self._prev_pred = pred.to(dtype=torch.long)
        stop = self.stopped | hard | soft
        self.stopped = stop
        return stop

    # ---- 运行时接口 ----
    @torch.no_grad()
    def should_stop(self, logits, step, total_steps=None, return_info=True):
        probs = torch.softmax(logits, dim=-1)
        conf, pred = probs.max(dim=-1)
        if self._needs_margin:
            top2 = probs.topk(2, dim=-1).values
            margin = top2[:, 0] - top2[:, 1]
        else:
            margin = torch.zeros_like(conf)

        t = int(step) + 1
        stop = self.step(conf, margin, pred, t, total_steps)
        if not return_info:
            return stop, None
        # 注意：这些 float(...) 每个都会触发 device->host 同步。
        # 热循环里必须传 return_info=False。
        info = {
            "conf_mean": float(conf.mean()),
            "margin_mean": float(margin.mean()),
            "tau": float(self._threshold(t, total_steps)) if total_steps else float("nan"),
            "t": t,
            "t_min": self._t_min,
            "t_max": self._t_max,
            "count_mean": float(self.count.float().mean()),
            "stopped_frac": float(stop.float().mean()),
        }
        return stop, info


# ----------------------------------------------------------------------
# 固定 confidence 阈值
# ----------------------------------------------------------------------
class StaticConfidenceStepExit(_BudgetedExitBase):
    """conf_t >= tau 连续 n 步 -> 退出。"""

    name = "conf-static"

    def __init__(self, tau=0.99, patience=3, rho_min=0.10, rho_max=1.0,
                 require_stable_pred=False):
        super().__init__(patience=patience, rho_min=rho_min, rho_max=rho_max,
                         require_stable_pred=require_stable_pred)
        self.tau = float(tau)

    def _threshold(self, t, total_steps):
        return self.tau

    def describe(self):
        return (f"conf-static(tau={self.tau}, n={self.patience}, "
                f"rho=[{self.rho_min},{self.rho_max}], "
                f"stable={self.require_stable_pred})")

    def state_dict(self):
        d = super().state_dict()
        d["tau"] = self.tau
        return d


# ----------------------------------------------------------------------
# 固定 margin 阈值
# ----------------------------------------------------------------------
class MarginStepExit(_BudgetedExitBase):
    """margin_t = p_(1) - p_(2) >= tau_margin 连续 n 步 -> 退出。

    与 confidence 的区别：margin 对“两个类接近”的高置信样本更敏感，
    是 CICIoT pixel 这类“conf 早已饱和但 acc 未饱和”结构的候选解法。
    """

    name = "margin-static"
    _needs_margin = True

    def __init__(self, tau_margin=0.8, patience=3, rho_min=0.10, rho_max=1.0,
                 require_stable_pred=False):
        super().__init__(patience=patience, rho_min=rho_min, rho_max=rho_max,
                         require_stable_pred=require_stable_pred)
        self.tau_margin = float(tau_margin)

    def _threshold(self, t, total_steps):
        return self.tau_margin

    def _hit(self, conf, margin, t, total_steps):
        return margin >= self.tau_margin

    def describe(self):
        return (f"margin-static(tau={self.tau_margin}, n={self.patience}, "
                f"rho=[{self.rho_min},{self.rho_max}], "
                f"stable={self.require_stable_pred})")

    def state_dict(self):
        d = super().state_dict()
        d["tau_margin"] = self.tau_margin
        return d


# ----------------------------------------------------------------------
# confidence + margin 综合
# ----------------------------------------------------------------------
class ComboStepExit(_BudgetedExitBase):
    """conf >= tau_conf 且 margin >= tau_margin 连续 n 步 -> 退出。

    注意：不能折叠成 min(conf, margin) >= max(tau_conf, tau_margin)；
    当两个阈值不相等时两者并不等价。
    """

    name = "combo-static"
    _needs_margin = True

    def __init__(self, tau_conf=0.98, tau_margin=0.8, patience=3,
                 rho_min=0.10, rho_max=1.0, require_stable_pred=False):
        super().__init__(patience=patience, rho_min=rho_min, rho_max=rho_max,
                         require_stable_pred=require_stable_pred)
        self.tau_conf = float(tau_conf)
        self.tau_margin = float(tau_margin)

    def _threshold(self, t, total_steps):
        # 仅用于 info；真实条件是两个独立阈值
        return max(self.tau_conf, self.tau_margin)

    def _hit(self, conf, margin, t, total_steps):
        return (conf >= self.tau_conf) & (margin >= self.tau_margin)

    def describe(self):
        return (f"combo-static(conf>={self.tau_conf}, margin>={self.tau_margin}, "
                f"n={self.patience}, rho=[{self.rho_min},{self.rho_max}], "
                f"stable={self.require_stable_pred})")

    def state_dict(self):
        d = super().state_dict()
        d.update(tau_conf=self.tau_conf, tau_margin=self.tau_margin)
        return d


# ----------------------------------------------------------------------
# 动态阈值（幂律退火）
# ----------------------------------------------------------------------
class AnnealedConfidenceStepExit(_BudgetedExitBase):
    """tau(u) = tau_hi - (tau_hi - tau_lo) * u**gamma，u = t / L。

    早期要求接近“确定”（tau_hi），后期放宽到 tau_lo。
    与 `shared/scripts/exit_rule_analysis.py` 的 power-law 形式一致。
    """

    name = "conf-annealed"

    def __init__(self, tau_hi=0.999, tau_lo=0.95, gamma=1.0, beta=None,
                 patience=3, rho_min=0.10, rho_max=1.0,
                 require_stable_pred=False):
        super().__init__(patience=patience, rho_min=rho_min, rho_max=rho_max,
                         require_stable_pred=require_stable_pred)
        if beta is not None:
            warnings.warn(
                "AnnealedConfidenceStepExit: `beta` is deprecated; the runtime "
                "threshold now uses the power law with `gamma`. `beta` is ignored.",
                DeprecationWarning, stacklevel=2,
            )
        if not (0.0 < float(tau_lo) <= float(tau_hi) <= 1.0):
            raise ValueError("require 0 < tau_lo <= tau_hi <= 1")
        if float(gamma) <= 0.0:
            raise ValueError("gamma must be > 0")
        self.tau_hi = float(tau_hi)
        self.tau_lo = float(tau_lo)
        self.gamma = float(gamma)

    def _threshold(self, t, total_steps):
        return _annealed_threshold(t, total_steps, self.tau_hi, self.tau_lo, self.gamma)

    def describe(self):
        return (f"conf-annealed(hi={self.tau_hi}, lo={self.tau_lo}, "
                f"gamma={self.gamma}, n={self.patience}, "
                f"rho=[{self.rho_min},{self.rho_max}], "
                f"stable={self.require_stable_pred})")

    def state_dict(self):
        d = super().state_dict()
        d.update(tau_hi=self.tau_hi, tau_lo=self.tau_lo, gamma=self.gamma)
        return d


# ----------------------------------------------------------------------
# 三段阈值 + 三段持续窗口
# ----------------------------------------------------------------------
class ThreeStageExit(_BudgetedExitBase):
    """按 u = t/L 分三段：前段严格、中段放宽、后段最宽。

    约束：tau1 >= tau2 >= tau3，n1 >= n2 >= n3。
    """

    name = "conf-3stage"

    def __init__(self, tau1=0.999, tau2=0.99, tau3=0.95,
                 n1=5, n2=3, n3=2, b1=0.35, b2=0.70,
                 rho_min=0.10, rho_max=1.0, require_stable_pred=False):
        if not (tau1 >= tau2 >= tau3):
            raise ValueError("require tau1 >= tau2 >= tau3")
        if not (n1 >= n2 >= n3 >= 1):
            raise ValueError("require n1 >= n2 >= n3 >= 1")
        if not (0.0 < b1 < b2 < 1.0):
            raise ValueError("require 0 < b1 < b2 < 1")
        super().__init__(patience=int(n1), rho_min=rho_min, rho_max=rho_max,
                         require_stable_pred=require_stable_pred)
        self.tau1, self.tau2, self.tau3 = float(tau1), float(tau2), float(tau3)
        self.n1, self.n2, self.n3 = int(n1), int(n2), int(n3)
        self.b1, self.b2 = float(b1), float(b2)

    def _stage(self, t, total_steps):
        L = max(int(total_steps or 0), 1)
        u = min(max(float(t) / float(L), 0.0), 1.0)
        if u < self.b1:
            return 0
        if u < self.b2:
            return 1
        return 2

    def _threshold(self, t, total_steps):
        return (self.tau1, self.tau2, self.tau3)[self._stage(t, total_steps)]

    def _patience_at(self, t, total_steps):
        return (self.n1, self.n2, self.n3)[self._stage(t, total_steps)]

    def describe(self):
        return (f"conf-3stage(tau=({self.tau1},{self.tau2},{self.tau3}), "
                f"n=({self.n1},{self.n2},{self.n3}), "
                f"b=({self.b1},{self.b2}), rho=[{self.rho_min},{self.rho_max}], "
                f"stable={self.require_stable_pred})")

    def state_dict(self):
        d = super().state_dict()
        d.update(tau1=self.tau1, tau2=self.tau2, tau3=self.tau3,
                 n1=self.n1, n2=self.n2, n3=self.n3, b1=self.b1, b2=self.b2)
        return d


# ----------------------------------------------------------------------
# 离线回放：与运行时共用 policy.step
# ----------------------------------------------------------------------
@torch.no_grad()
def simulate_exit(policy, conf, margin, pred, total_steps):
    """在逐样本轨迹上回放策略。

    Args:
        policy: `_BudgetedExitBase` 子类实例（会被 reset）
        conf:   (N, L) float tensor
        margin: (N, L) float tensor
        pred:   (N, L) long tensor
        total_steps: L
    Returns:
        exits: (N,) long，1-based 退出步数
        stopped: (N,) bool，是否由策略触发（否则跑到 L）
    """
    conf = torch.as_tensor(conf)
    margin = torch.as_tensor(margin)
    pred = torch.as_tensor(pred, dtype=torch.long)
    N, L = conf.shape
    assert int(total_steps) == L, (total_steps, L)
    policy.reset(N, L, conf.device)
    exits = torch.full((N,), L, dtype=torch.long, device=conf.device)
    done = torch.zeros(N, dtype=torch.bool, device=conf.device)
    for t in range(1, L + 1):
        stop = policy.step(conf[:, t - 1], margin[:, t - 1], pred[:, t - 1], t, L)
        newly = stop & ~done
        exits[newly] = t
        done = done | stop
        if bool(done.all()):
            break
    return exits, done


@torch.no_grad()
def simulate_exit_fast(policy, conf, margin, pred, total_steps):
    """向量化回放：与 `simulate_exit` 等价，但用窗口 all() 一次算完。

    仅支持本模块的固定/动态/combo/三段族；未知子类回退到 `simulate_exit`。
    这样离线调参不必对每个配置跑 L 次 Python 循环。
    """
    conf = torch.as_tensor(conf)
    margin = torch.as_tensor(margin)
    pred = torch.as_tensor(pred, dtype=torch.long)
    N, L = conf.shape
    assert int(total_steps) == L, (total_steps, L)
    device = conf.device
    t = torch.arange(1, L + 1, device=device, dtype=torch.float32)

    t_min = _budget(L, policy.rho_min) or 1
    t_max = max(t_min, _budget(L, policy.rho_max) or L)

    patience_seq = None
    if isinstance(policy, ThreeStageExit):
        stage = torch.tensor(
            [policy._stage(int(ti), L) for ti in t.tolist()], device=device
        )
        tau = torch.tensor(
            [policy._threshold(int(ti), L) for ti in t.tolist()], device=device
        )
        patience_seq = torch.tensor(
            [policy._patience_at(int(ti), L) for ti in t.tolist()], device=device
        )
        hit = conf >= tau.unsqueeze(0)
    elif isinstance(policy, ComboStepExit):
        hit = (conf >= policy.tau_conf) & (margin >= policy.tau_margin)
    elif isinstance(policy, MarginStepExit):
        hit = margin >= policy.tau_margin
    elif isinstance(policy, StaticConfidenceStepExit):
        hit = conf >= policy.tau
    elif isinstance(policy, AnnealedConfidenceStepExit):
        u = (t / float(L)).clamp(0.0, 1.0)
        tau = policy.tau_hi - (policy.tau_hi - policy.tau_lo) * u.pow(policy.gamma)
        hit = conf >= tau.unsqueeze(0)
    else:
        return simulate_exit(policy, conf, margin, pred, total_steps)

    ok = hit
    if policy.require_stable_pred:
        same = torch.ones_like(hit)
        same[:, 1:] = pred[:, 1:] == pred[:, :-1]
        ok = hit & same

    if t_min > 1:
        ok = ok.clone()
        ok[:, : t_min - 1] = False

    if patience_seq is None:
        n = int(policy.patience)
        if n > L:
            exits = torch.full((N,), t_max, dtype=torch.long, device=device)
            return exits, exits < L
        run = ok.unfold(1, n, 1).all(dim=-1)          # (N, L-n+1)
        run_full = torch.zeros(N, L, dtype=torch.bool, device=device)
        run_full[:, n - 1:] = run
        has = run_full.any(dim=1)
        first = run_full.to(torch.int64).argmax(dim=1) + 1
        exits = torch.where(has, first,
                            torch.full_like(first, int(t_max)))
    else:
        cand = torch.zeros(N, L, dtype=torch.bool, device=device)
        for n in torch.unique(patience_seq).tolist():
            n = int(n)
            if n > L:
                continue
            run = ok.unfold(1, n, 1).all(dim=-1)
            run_full = torch.zeros(N, L, dtype=torch.bool, device=device)
            run_full[:, n - 1:] = run
            stage_mask = (patience_seq == n).unsqueeze(0)
            cand = cand | (run_full & stage_mask)
        has = cand.any(dim=1)
        first = cand.to(torch.int64).argmax(dim=1) + 1
        exits = torch.where(has, first, torch.full_like(first, int(t_max)))

    exits = torch.minimum(exits, torch.full_like(exits, int(t_max)))
    return exits, exits < L


# ----------------------------------------------------------------------
# 工厂
# ----------------------------------------------------------------------
def build_policy_from_args(args):
    """从 argparse Namespace 构建策略（供 test.py / dump 脚本共用）。"""
    name = getattr(args, "exit_policy", "none") or "none"
    common = dict(
        patience=int(getattr(args, "patience", 3)),
        rho_min=float(getattr(args, "rho_min", 0.10)),
        rho_max=float(getattr(args, "rho_max", 1.0)),
        require_stable_pred=bool(getattr(args, "stable_pred", False)),
    )
    if name == "none":
        return None
    if name == "conf-static":
        return StaticConfidenceStepExit(tau=float(getattr(args, "tau", 0.99)), **common)
    if name == "margin-static":
        return MarginStepExit(tau_margin=float(getattr(args, "tau_margin", 0.8)), **common)
    if name == "combo-static":
        return ComboStepExit(
            tau_conf=float(getattr(args, "tau_conf", 0.98)),
            tau_margin=float(getattr(args, "tau_margin", 0.8)),
            **common,
        )
    if name == "conf-annealed":
        return AnnealedConfidenceStepExit(
            tau_hi=float(getattr(args, "tau_hi", 0.999)),
            tau_lo=float(getattr(args, "tau_lo", 0.95)),
            gamma=float(getattr(args, "gamma", 1.0)),
            beta=getattr(args, "beta", None),
            **common,
        )
    if name == "conf-3stage":
        return ThreeStageExit(
            tau1=float(getattr(args, "tau1", 0.999)),
            tau2=float(getattr(args, "tau2", 0.99)),
            tau3=float(getattr(args, "tau3", 0.95)),
            n1=int(getattr(args, "n1", 5)),
            n2=int(getattr(args, "n2", 3)),
            n3=int(getattr(args, "n3", 2)),
            b1=float(getattr(args, "b1", 0.35)),
            b2=float(getattr(args, "b2", 0.70)),
            rho_min=common["rho_min"], rho_max=common["rho_max"],
            require_stable_pred=common["require_stable_pred"],
        )
    raise ValueError(f"unknown exit policy: {name!r}")


# ----------------------------------------------------------------------
# 兼容旧接口：预算 -> 精度、截止期 -> 预算、简单标定
# ----------------------------------------------------------------------
ACC_BUDGET_FIT = {"CICIoT2022": (0.637, 0.0775), "CrossPlatform-Android": (None, None)}


def budget_to_accuracy(work_pct, dataset="CICIoT2022"):
    """acc ≈ a + b * ln(work%)；仅 CICIoT2022 有可用拟合。"""
    a, b = ACC_BUDGET_FIT.get(dataset, (None, None))
    if a is None:
        raise ValueError(f"{dataset} 没有可用的 acc(work) 拟合，请先标定")
    return a + b * math.log(work_pct)


def deadline_to_budget(deadline_ms, L, step_us):
    """给定截止期（ms）与每步代价（µs），换算预算比例 rho。"""
    return deadline_ms * 1000.0 / (L * step_us)


def calibrate(make_policy, evaluate, taus=(0.90, 0.95, 0.98, 0.99),
              rho_maxs=(0.5, 0.75, 1.0), target_loss=0.5):
    """在给定评估函数上做小网格搜索（保留旧接口，正式调参用 tuner）。"""
    records, best = [], None
    for tau in taus:
        for rho in rho_maxs:
            pol = make_policy(tau, rho)
            r = evaluate(pol)
            rec = dict(tau=tau, rho_max=rho, **r)
            records.append(rec)
            if r["acc_loss"] <= target_loss:
                if best is None or r["work_pct"] < best["work_pct"]:
                    best = rec
    if best is None:
        best = min(records, key=lambda x: x["acc_loss"])
    return best["tau"], best["rho_max"], records
