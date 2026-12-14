"""FP fast batch / bucket CUDA Graph 测试（CPU fallback 路径即可验证语义）。"""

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

from fast_exit.bucket import FastBucketExitModel  # noqa: E402
from fast_exit.convert import convert_fast_model  # noqa: E402
from fast_exit.model import FastS4DExitModel  # noqa: E402
from models.networks.s4d_classification import Model  # noqa: E402


def _tiny_exp(root, tokenizer="patch"):
    exp = os.path.join(root, "exp")
    os.makedirs(exp, exist_ok=True)
    torch.manual_seed(0)
    d_input = 16 if tokenizer == "patch" else 1
    model = Model(d_input=d_input, d_output=3, d_model=8, n_layers=1,
                  dropout=0.0, kernel_type="conv", streaming=False,
                  debug=False).eval()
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


class FastBucketTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="fast_bucket_test_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _payload(self, policy=None):
        exp = _tiny_exp(self.tmp)
        pj = None
        if policy is not None:
            pj = os.path.join(self.tmp, "policy.json")
            with open(pj, "w", encoding="utf-8") as f:
                json.dump(policy, f)
        out = os.path.join(self.tmp, "fast.pth")
        payload, _ = convert_fast_model(exp, out, policy_json=pj,
                                        backend="pytorch", device="cpu")
        return payload

    def test_bucket_matches_per_sample(self):
        policy = {"family": "conf-static",
                  "params": {"tau": 0.99, "patience": 1, "rho_min": 0.2,
                             "rho_max": 1.0, "require_stable_pred": False}}
        payload = self._payload(policy)
        L = int(payload["config"]["seq_len"])
        x = torch.randn(4, L, payload["config"]["d_input"])
        one = FastS4DExitModel(payload, device="cpu", backend="pytorch",
                               batch_size=1)
        ref_f, ref_s = [], []
        for i in range(x.shape[0]):
            f, info = one.predict(x[i:i + 1])
            ref_f.append(f)
            ref_s.append(int(info["steps"]))
        bucket = FastBucketExitModel(payload, device="cpu",
                                     buckets=(1, 2, 4, 8),
                                     chunk_size=8, backend="pytorch")
        got_f, got_info = bucket.predict(x)
        self.assertEqual(tuple(got_f.shape), (4, payload["config"]["d_output"]))
        self.assertEqual(got_info["steps"].tolist(), ref_s)
        self.assertLessEqual(float((torch.cat(ref_f) - got_f).abs().max()), 2e-5)

    def test_batch_noexit(self):
        payload = self._payload(None)
        L = int(payload["config"]["seq_len"])
        x = torch.randn(4, L, payload["config"]["d_input"])
        bucket = FastBucketExitModel(payload, device="cpu", buckets=(4,),
                                     chunk_size=8, backend="pytorch")
        f, info = bucket.predict(x)
        self.assertEqual(info["steps"].tolist(), [L] * 4)
        one = FastS4DExitModel(payload, device="cpu", backend="pytorch",
                               batch_size=1)
        ref = torch.cat([one.predict(x[i:i + 1])[0] for i in range(4)])
        self.assertLessEqual(float((ref - f).abs().max()), 2e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
