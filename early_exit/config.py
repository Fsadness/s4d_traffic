"""Early-exit 工程化的配置与策略构造。

这里只做两件事：
1. `ExitSpec`：用户输入的 ε / family / 目标函数等，负责校验；
2. `policy_from_params`：把 bundle 里持久化的参数字典还原成 `policies` 策略对象。

策略语义本身在 `policies/conf_step_exit.py`，本模块不重复实现。
"""

from dataclasses import asdict, dataclass
from typing import Optional

from policies.conf_step_exit import (
    AnnealedConfidenceStepExit,
    ComboStepExit,
    MarginStepExit,
    StaticConfidenceStepExit,
    ThreeStageExit,
)

FAMILIES = (
    "conf-static",
    "margin-static",
    "combo-static",
    "conf-annealed",
    "conf-3stage",
)
FAMILY_CHOICES = ("auto",) + FAMILIES
COMPLEXITY_RANK = {name: i for i, name in enumerate(FAMILIES)}
OBJECTIVES = ("mean_steps", "p95_steps")
EPSILON_UNITS = ("pt",)


@dataclass
class ExitSpec:
    """一次标定的输入规格。

    Attributes:
        epsilon: 允许的精度损失（百分点）。0.5 表示 A_full - A_exit <= 0.5 pt。
        family: `auto` 或具体策略族。
        epsilon_unit: 目前只支持 "pt"（百分点）。
        objective: "mean_steps" 或 "p95_steps"。
        tail_ratio: 可选硬约束，p95_steps <= tail_ratio * L。
        calibration_split: 标定 split，默认 valid。
        max_samples: 0/None 表示全量。
        allow_fallback: 无可行策略时是否回退到 none。
        refine: 是否在最优配置附近做局部细化。
        quick: 使用缩小网格，用于冒烟。
    """

    epsilon: float
    family: str
    epsilon_unit: str = "pt"
    objective: str = "mean_steps"
    tail_ratio: Optional[float] = None
    calibration_split: str = "valid"
    max_samples: Optional[int] = None
    allow_fallback: bool = True
    refine: bool = True
    quick: bool = False

    def __post_init__(self):
        if self.family not in FAMILY_CHOICES:
            raise ValueError(f"family must be one of {FAMILY_CHOICES}, got {self.family!r}")
        if self.epsilon < 0:
            raise ValueError(f"epsilon must be >= 0, got {self.epsilon}")
        if self.epsilon_unit not in EPSILON_UNITS:
            raise ValueError(f"epsilon_unit must be one of {EPSILON_UNITS}")
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")
        if self.tail_ratio is not None and not (0.0 < float(self.tail_ratio) <= 1.0):
            raise ValueError("tail_ratio must be in (0, 1]")
        if self.calibration_split not in ("valid", "test"):
            raise ValueError("calibration_split must be 'valid' or 'test'")
        if self.max_samples is not None and int(self.max_samples) < 0:
            raise ValueError("max_samples must be >= 0 or None")

    def to_dict(self):
        return asdict(self)


def _common(params, patience_key="patience"):
    return dict(
        patience=int(params.get(patience_key, params.get("n", 3))),
        rho_min=float(params.get("rho_min", 0.10)),
        rho_max=float(params.get("rho_max", 1.0)),
        require_stable_pred=bool(
            params.get("require_stable_pred", params.get("stable", False))
        ),
    )


def policy_from_params(family, params):
    """把持久化的参数字典还原成策略对象。

    兼容两种键名：
    - bundle 里持久化的 canonical 键（`patience` / `require_stable_pred`）；
    - 搜索阶段使用的短键（`n` / `stable`）。
    """
    if family == "none":
        from policies import build_exit_policy
        return build_exit_policy("none")

    if family not in FAMILIES:
        raise ValueError(f"unknown family: {family!r}")

    common = _common(params)
    if family == "conf-static":
        return StaticConfidenceStepExit(tau=float(params["tau"]), **common)
    if family == "margin-static":
        return MarginStepExit(tau_margin=float(params["tau_margin"]), **common)
    if family == "combo-static":
        return ComboStepExit(
            tau_conf=float(params["tau_conf"]),
            tau_margin=float(params["tau_margin"]),
            **common,
        )
    if family == "conf-annealed":
        return AnnealedConfidenceStepExit(
            tau_hi=float(params["tau_hi"]),
            tau_lo=float(params["tau_lo"]),
            gamma=float(params.get("gamma", 1.0)),
            **common,
        )
    if family == "conf-3stage":
        return ThreeStageExit(
            tau1=float(params["tau1"]),
            tau2=float(params["tau2"]),
            tau3=float(params["tau3"]),
            n1=int(params["n1"]),
            n2=int(params["n2"]),
            n3=int(params["n3"]),
            b1=float(params.get("b1", 0.35)),
            b2=float(params.get("b2", 0.70)),
            rho_min=float(params.get("rho_min", 0.10)),
            rho_max=float(params.get("rho_max", 1.0)),
            require_stable_pred=bool(params.get("require_stable_pred", False)),
        )
    raise AssertionError(family)


def canonical_params(policy):
    """策略的持久化参数（去掉 `name`，保留全部构造参数）。"""
    d = dict(policy.state_dict())
    d.pop("name", None)
    return d
