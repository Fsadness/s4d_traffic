"""推理期早退策略注册表与默认实现。

默认 `ExitPolicy` 永不提前结束（始终返回全 False），因此不接策略时模型行为
与“完整递推”完全一致。

接口约定（与 `models/networks/s4d_classification.py` 的 `streaming=True` 分支对齐）：

- `reset(batch_size, total_steps, device)`：每段序列开始前重置内部状态；
- `should_stop(logits, step, total_steps)`：返回 `(B,)` bool 掩码与可选 info；
  - 已经停止的样本必须持续返回 True（单调性）；
  - 只依赖 logits，因此量化后的 logits 可以直接复用同一套策略。

注意：这里的“早退”是**推理期**提前结束，与训练的早停（`--use_early_stop`）无关。
"""

import torch

from policies.conf_step_exit import (
    AnnealedConfidenceStepExit,
    ComboStepExit,
    MarginStepExit,
    StaticConfidenceStepExit,
    ThreeStageExit,
)


class ExitPolicy:
    """默认策略：不早退。"""

    name = "none"

    def reset(self, batch_size, total_steps=None, device=None):
        return None

    def should_stop(self, logits, step, total_steps=None, return_info=True):
        should_stop = torch.zeros(
            logits.size(0), dtype=torch.bool, device=logits.device
        )
        return should_stop, None

    def select_active(self, keep):
        """ragged batching：无状态策略不需要压缩。"""
        return None

    def describe(self):
        return self.name

    def state_dict(self):
        return {}


# 策略注册表：名字 -> 类。新增策略时在这里登记。
POLICIES = {
    "none": ExitPolicy,
    "conf-static": StaticConfidenceStepExit,
    "margin-static": MarginStepExit,
    "combo-static": ComboStepExit,
    "conf-annealed": AnnealedConfidenceStepExit,
    "conf-3stage": ThreeStageExit,
}


def build_exit_policy(name="none", **kwargs):
    """按名字构建策略；`none` 忽略多余参数，便于 CLI 统一传参。"""
    if name not in POLICIES:
        raise ValueError(
            f"Unknown exit policy: {name}. Available: {sorted(POLICIES)}"
        )
    if name == "none":
        return POLICIES[name]()
    return POLICIES[name](**kwargs)
