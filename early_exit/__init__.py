"""Early-exit 工程化 API。

典型用法：

    from early_exit import ExitSpec, calibrate, load_exit_model

    spec = ExitSpec(epsilon=0.5, family="auto")
    res = calibrate("experiments/.../20261029_034347", spec, "exports/ciciot_e0.5")
    model = load_exit_model(res.bundle_path)
    logits, info = model.predict(x)
"""

from early_exit.bundle import export_single_file
from early_exit.calibrate import CalibrationResult, calibrate
from early_exit.config import FAMILIES, ExitSpec, policy_from_params
from early_exit.runtime import ExitModel, load_exit_model

__all__ = [
    "ExitSpec",
    "FAMILIES",
    "CalibrationResult",
    "calibrate",
    "load_exit_model",
    "ExitModel",
    "export_single_file",
    "policy_from_params",
]
