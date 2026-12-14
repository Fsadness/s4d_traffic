"""true_quant（Phase A，PyTorch 整数参考）：GELU/qGELU 下的等价性 smoke test。"""

import os
import sys
import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from quant.calibrate import calibrate_model  # noqa: E402
from quant.config import uniform_config  # noqa: E402
from quant.model import QuantS4DClassification  # noqa: E402
from quant.true_quant import is_true_quant, to_true_quant  # noqa: E402


def _calibrated(use_qgelu, length=16):
    cfg = uniform_config(bits=8, use_qgelu=use_qgelu)
    model = QuantS4DClassification(
        d_input=4, d_output=3, d_model=8, n_layers=1, dropout=0.0,
        prenorm=False, cfg=cfg, param_mode="continuous",
        streaming=False, debug=False,
    )
    model.calibrate_weights()
    loader = DataLoader(
        TensorDataset(torch.randn(8, length, 4), torch.randint(0, 3, (8,))),
        batch_size=2,
    )
    calibrate_model(model, loader, device="cpu", max_batches=2, verbose=False)
    model.eval()
    model.set_quantization(True)
    return model, torch.randn(2, length, 4)


class TrueQuantTest(unittest.TestCase):
    def _check(self, use_qgelu):
        model, x = _calibrated(use_qgelu)
        with torch.no_grad():
            fake = model(x)
        model.enable_streaming(early_stop_strategy=None, debug=False)
        with torch.no_grad():
            fake_step = model.forward_step_logits(x)
        model.streaming = False
        to_true_quant(model)
        self.assertTrue(is_true_quant(model))
        with torch.no_grad():
            true = model(x)
        model.enable_streaming(early_stop_strategy=None, debug=False)
        with torch.no_grad():
            true_step = model.forward_step_logits(x)
        self.assertEqual(tuple(true.shape), tuple(fake.shape))
        max_diff = float((true - fake).abs().max())
        self.assertLess(max_diff, 0.2, msg=f"use_qgelu={use_qgelu} max_diff={max_diff}")
        self.assertTrue(bool((true.argmax(-1) == fake.argmax(-1)).all()))
        step_diff = float((true_step - fake_step).abs().max())
        self.assertLess(step_diff, 0.2, msg=f"step max_diff={step_diff}")

    def test_gelu(self):
        self._check(use_qgelu=False)

    def test_qgelu(self):
        self._check(use_qgelu=True)

    def test_disable_roundtrip(self):
        model, x = _calibrated(True)
        with torch.no_grad():
            fake = model(x)
        to_true_quant(model)
        to_true_quant(model, enabled=False)
        self.assertFalse(is_true_quant(model))
        with torch.no_grad():
            again = model(x)
        self.assertLess(float((again - fake).abs().max()), 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
