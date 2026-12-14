"""INT8 true-quant 推理转换入口（Phase A，仅推理）。

PTQ/QAT 训练/校准仍使用 fake quant；本模块把已校准的 fake 模型在推理时
切换为整数数据通路（SSM 递推核 A/B/state/C 读出 + Q15 requant）。
"""


def to_true_quant(module, enabled=True, fixed_point_bits=28):
    """原地切换 true_quant 推理；接受 QuantS4DClassification 或 QuantExitModel。"""
    target = getattr(module, "model", module)
    if not hasattr(target, "enable_true_quant"):
        raise TypeError("to_true_quant 需要 QuantS4DClassification 或包含它的运行时")
    if enabled:
        target.enable_true_quant(fixed_point_bits=fixed_point_bits)
    else:
        target.disable_true_quant()
    return module


def is_true_quant(module) -> bool:
    target = getattr(module, "model", module)
    return bool(getattr(target, "true_quant", False))
