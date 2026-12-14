"""fake-quant batch=1 fast early-exit：转换 / parity / CUDA Graph 测试。"""

import json
import os
import shutil
import sys
import tempfile
import unittest

import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fast_exit.quant_convert import convert_quant_fast_model, load_quant_fast_model  # noqa: E402
from fast_exit.quant_model import QuantFastS4DExitModel  # noqa: E402
from fast_exit.quant_parity import parity_random  # noqa: E402
from quant.config import uniform_config  # noqa: E402
from quant.model import QuantS4DClassification, save_quant_checkpoint  # noqa: E402


def _calibrated_quant_model(d_input=4, d_output=3, d_model=8, length=16):
    cfg = uniform_config(bits=8)
    model = QuantS4DClassification(
        d_input=d_input, d_output=d_output, d_model=d_model, n_layers=1,
        dropout=0.0, prenorm=False, cfg=cfg, param_mode="continuous",
        streaming=True, debug=False,
    )
    model.calibrate_weights()
    model.eval()
    model.set_quantization(False)
    model.set_observing(True)
    with torch.no_grad():
        for _ in range(2):
            model(torch.randn(2, length, d_input))
    model.set_observing(False)
    for q in model.quantizers():
        q.freeze()
    model.set_quantization(True)
    return model


def _tiny_quant_exp(root):
    exp = os.path.join(root, "exp")
    os.makedirs(exp, exist_ok=True)
    model = _calibrated_quant_model()
    save_quant_checkpoint(model, os.path.join(exp, "quant_best.pth"), meta={"tag": "tiny"})
    cfg = {
        "data_dir": root, "dataset": "toy", "img_size": 16,
        "batch_size": 1, "num_workers": 0, "model": "s4d_classification",
        "n_layers": 1, "d_model": 8, "dropout": 0.0, "prenorm": False,
        "tokenizer": "pixel", "lr": 0.001, "seed": 0,
    }
    with open(os.path.join(exp, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    return exp


class QuantFastExitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="quant_fast_exit_test_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _convert(self, out_name, **kwargs):
        exp = _tiny_quant_exp(self.tmp)
        payload, path = convert_quant_fast_model(
            source=exp, quant_ckpt=os.path.join(exp, "quant_best.pth"),
            out_path=os.path.join(self.tmp, out_name), device="cpu",
            backend="pytorch", **kwargs,
        )
        return payload, path

    def test_convert_no_early_exit(self):
        payload, path = self._convert("no_exit.pth", no_early_exit=True)
        self.assertEqual(payload["format"], "s4d-fast-exit-v2-quant")
        self.assertEqual(payload["exit_policy"]["family"], "none")
        # config 与 FP fast payload 的键约定一致
        for key in ("d_input", "d_model", "d_output", "n_layers", "prenorm", "seq_len"):
            self.assertIn(key, payload["config"])
        fast = load_quant_fast_model(path, device="cpu")
        self.assertIsInstance(fast, QuantFastS4DExitModel)
        L = int(payload["config"]["seq_len"])
        x = torch.randn(1, L, payload["config"]["d_input"])
        logits, info = fast.predict(x)
        self.assertEqual(tuple(logits.shape), (1, payload["config"]["d_output"]))
        self.assertEqual(info["steps"], L)  # no early exit
        res = parity_random(payload, samples=2, device="cpu", atol=1e-5)
        self.assertTrue(res["ok"], msg=res)

    def test_early_exit_option_and_parity(self):
        params = {"tau": 0.5, "patience": 1, "rho_min": 0.0, "rho_max": 1.0}
        payload, path = self._convert(
            "early_exit.pth", no_early_exit=False,
            family="conf-static", params=params,
        )
        self.assertEqual(payload["exit_policy"]["family"], "conf-static")
        fast = load_quant_fast_model(path, device="cpu")
        L = int(payload["config"]["seq_len"])
        x = torch.randn(1, L, payload["config"]["d_input"])
        _, info = fast.predict(x)
        self.assertGreaterEqual(info["steps"], 1)
        self.assertLessEqual(info["steps"], L)
        res = parity_random(payload, samples=2, device="cpu", atol=1e-5)
        self.assertTrue(res["ok"], msg=res)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_graph_backend(self):
        params = {"tau": 0.5, "patience": 1, "rho_min": 0.0, "rho_max": 1.0}
        exp = _tiny_quant_exp(self.tmp)
        payload, path = convert_quant_fast_model(
            source=exp, quant_ckpt=os.path.join(exp, "quant_best.pth"),
            out_path=os.path.join(self.tmp, "graph.pth"), device="cuda",
            backend="cuda_graph", family="conf-static", params=params,
        )
        fast = load_quant_fast_model(path, device="cuda")
        L = int(payload["config"]["seq_len"])
        x = torch.randn(1, L, payload["config"]["d_input"], device="cuda")
        logits, info = fast.predict(x)
        self.assertEqual(tuple(logits.shape), (1, payload["config"]["d_output"]))
        self.assertIn(info["backend"], ("cuda_graph", "pytorch"))
        res = parity_random(payload, samples=2, device="cuda", atol=1e-5)
        self.assertTrue(res["ok"], msg=res)


if __name__ == "__main__":
    unittest.main(verbosity=2)
