"""batch=1 fast 模型：转换 / 等价性 / CUDA Graph 测试。"""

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

from fast_exit.convert import convert_fast_model  # noqa: E402
from fast_exit.model import load_fast_exit_model  # noqa: E402
from fast_exit.parity import parity_random  # noqa: E402
from models.networks.s4d_classification import Model  # noqa: E402


def _tiny_exp(root, tokenizer="patch"):
    exp = os.path.join(root, "exp")
    os.makedirs(exp, exist_ok=True)
    torch.manual_seed(0)
    d_input = 16 if tokenizer == "patch" else 1
    model = Model(d_input=d_input, d_output=3, d_model=8, n_layers=1, dropout=0.0,
                  kernel_type="conv", streaming=False, debug=False).eval()
    torch.save({"model": model.state_dict()}, os.path.join(exp, "best.pth"))
    cfg = {
        "data_dir": root, "dataset": "toy", "img_size": 40,
        "batch_size": 1, "num_workers": 0, "model": "s4d_classification",
        "n_layers": 1, "d_model": 8, "dropout": 0.0, "prenorm": False,
        "tokenizer": tokenizer, "patch_size": 4, "lr": 0.001, "seed": 0,
    }
    with open(os.path.join(exp, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    return exp


class FastExitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="fast_exit_test_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_convert_and_parity_no_policy(self):
        exp = _tiny_exp(self.tmp)
        out = os.path.join(self.tmp, "fast.pth")
        payload, path = convert_fast_model(exp, out, backend="pytorch", device="cpu")
        self.assertEqual(payload["format"], "s4d-fast-exit-v1")
        self.assertEqual(payload["exit_policy"]["family"], "none")
        fast = load_fast_exit_model(path, device="cpu")
        x = torch.randn(1, payload["config"]["seq_len"], payload["config"]["d_input"])
        logits, info = fast.predict(x)
        self.assertEqual(tuple(logits.shape), (1, 3))
        self.assertEqual(info["steps"], payload["config"]["seq_len"])
        res = parity_random(payload, samples=2, device="cpu", atol=1e-5)
        self.assertTrue(res["ok"], msg=res)

    def test_convert_and_parity_with_policy(self):
        exp = _tiny_exp(self.tmp)
        policy = {"family": "conf-static",
                  "params": {"tau": 0.99, "patience": 1, "rho_min": 0.2,
                             "rho_max": 1.0, "require_stable_pred": False}}
        pp = os.path.join(self.tmp, "policy.json")
        with open(pp, "w", encoding="utf-8") as f:
            json.dump(policy, f)
        out = os.path.join(self.tmp, "fast_policy.pth")
        payload, path = convert_fast_model(exp, out, policy_json=pp,
                                           backend="pytorch", device="cpu")
        self.assertEqual(payload["exit_policy"]["family"], "conf-static")
        fast = load_fast_exit_model(path, device="cpu")
        x = torch.randn(1, payload["config"]["seq_len"], payload["config"]["d_input"])
        _, info = fast.predict(x)
        self.assertGreaterEqual(info["steps"], 1)
        res = parity_random(payload, samples=2, device="cpu", atol=1e-5)
        self.assertTrue(res["ok"], msg=res)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_graph_parity(self):
        exp = _tiny_exp(self.tmp)
        out = os.path.join(self.tmp, "fast_graph.pth")
        policy = {"family": "conf-static",
                  "params": {"tau": 0.99, "patience": 1, "rho_min": 0.2,
                             "rho_max": 1.0, "require_stable_pred": False}}
        pp = os.path.join(self.tmp, "policy.json")
        with open(pp, "w", encoding="utf-8") as f:
            json.dump(policy, f)
        payload, path = convert_fast_model(exp, out, policy_json=pp,
                                           backend="cuda_graph", device="cuda")
        fast = load_fast_exit_model(path, device="cuda")
        x = torch.randn(1, payload["config"]["seq_len"], payload["config"]["d_input"],
                        device="cuda")
        logits, info = fast.predict(x)
        self.assertEqual(tuple(logits.shape), (1, 3))
        # capture 成功后 backend 应为 cuda_graph；失败会自动 fallback
        self.assertIn(info["backend"], ("cuda_graph", "pytorch"))
        res = parity_random(payload, samples=2, device="cuda", atol=1e-5)
        self.assertTrue(res["ok"], msg=res)


if __name__ == "__main__":
    unittest.main(verbosity=2)
