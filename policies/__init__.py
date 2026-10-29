"""推理期策略：默认不早退 + 置信度 / margin / 动态 / 三段阈值。"""

from policies.base import POLICIES, ExitPolicy, build_exit_policy
from policies.conf_step_exit import (
    AnnealedConfidenceStepExit,
    ComboStepExit,
    MarginStepExit,
    StaticConfidenceStepExit,
    ThreeStageExit,
    build_policy_from_args,
    simulate_exit,
    simulate_exit_fast,
)

__all__ = [
    "ExitPolicy",
    "POLICIES",
    "build_exit_policy",
    "StaticConfidenceStepExit",
    "MarginStepExit",
    "ComboStepExit",
    "AnnealedConfidenceStepExit",
    "ThreeStageExit",
    "build_policy_from_args",
    "simulate_exit",
    "simulate_exit_fast",
]
