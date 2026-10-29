"""Early-exit 工程化 API 的单元/集成测试（CPU，秒级）。

覆盖：
- 受约束搜索：可行时选最小步数；不可行时 fallback none；
- bundle 保存/加载/哈希校验/篡改检测；
- 单文件导出/加载；
- 小型 checkpoint 的 predict 形状与 stop_step；
- 策略参数 canonical round-trip。
"""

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

from early_exit import ExitSpec, calibrate, load_exit_model  # noqa: E402
from early_exit.bundle import (  # noqa: E402
    BundleIntegrityError,
    export_single_file,
    save_bundle,
    verify_bundle,
)
from early_exit.config import policy_from_params  # noqa: E402
from early_exit.config import FAMILIES  # noqa: E402
from early_exit.search import TraceSet, _select, grids, search_best  # noqa: E402
from models.networks.s4d_classification import Model  # noqa: E402


def _tiny_exp(root):
    exp = os.path.join(root, "exp")
    os.makedirs(exp, exist_ok=True)
    torch.manual_seed(0)
    model = Model(d_input=1, d_output=3, d_model=8, n_layers=1, dropout=0.0,
                  kernel_type="conv", streaming=False, debug=False).eval()
    torch.save({"model": model.state_dict()}, os.path.join(exp, "best.pth"))
    cfg = {
        "data_dir": root, "dataset": "toy", "img_size": 40,
        "batch_size": 2, "num_workers": 0, "model": "s4d_classification",
        "n_layers": 1, "d_model": 8, "dropout": 0.0, "prenorm": False,
        "tokenizer": "pixel", "lr": 0.001, "seed": 0,
    }
    with open(os.path.join(exp, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    return exp


def _trace(n=8, L=20, high=True):
    conf = torch.full((n, L), 0.5)
    if high:
        conf[:, 5:] = 0.99
    margin = torch.zeros(n, L)
    pred = torch.zeros(n, L, dtype=torch.long)
    correct = torch.ones(n, L, dtype=torch.bool)
    y = torch.zeros(n, dtype=torch.long)
    return TraceSet(conf, margin, pred, correct, y,
                    meta={"n": n, "L": L, "full_acc": 100.0})


class EarlyExitAPITest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="early_exit_test_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_search_selects_feasible_min_steps(self):
        ts = _trace(high=True)
        spec = ExitSpec(epsilon=0.0, family="conf-static", quick=True, refine=False)
        res = search_best(ts, spec)
        self.assertTrue(res.feasible)
        self.assertEqual(res.family, "conf-static")
        self.assertLess(res.metrics["mean_steps"], ts.L)
        self.assertLessEqual(res.metrics["delta_acc"], 1e-6)

    def test_search_falls_back_to_none(self):
        ts = _trace(high=False)
        spec = ExitSpec(epsilon=0.0, family="conf-static", quick=True, refine=False)
        res = search_best(ts, spec)
        self.assertFalse(res.feasible)
        self.assertEqual(res.family, "none")
        self.assertAlmostEqual(res.metrics["mean_steps"], ts.L)

    def test_all_standard_grids_are_valid(self):
        for family in FAMILIES:
            for params in grids(family, quick=False):
                policy_from_params(family, params)  # 不应抛异常

    def test_tail_constraint_and_p95_objective(self):
        rows = [
            dict(family="conf-static", mean_steps=5, p95_steps=10, feasible=True),
            dict(family="margin-static", mean_steps=6, p95_steps=5, feasible=True),
        ]
        spec_mean = ExitSpec(epsilon=0.5, family="conf-static")
        self.assertEqual(_select(rows, spec_mean, 20)["family"], "conf-static")

        spec_p95 = ExitSpec(epsilon=0.5, family="conf-static", objective="p95_steps")
        self.assertEqual(_select(rows, spec_p95, 20)["family"], "margin-static")

        spec_tail = ExitSpec(epsilon=0.5, family="conf-static", tail_ratio=0.3)
        self.assertEqual(_select(rows, spec_tail, 20)["family"], "margin-static")

    def test_policy_params_roundtrip(self):
        cases = [
            ("conf-static", dict(tau=0.99, patience=2, rho_min=0.2,
                                 rho_max=1.0, require_stable_pred=False)),
            ("margin-static", dict(tau_margin=0.8, patience=2, rho_min=0.2,
                                   rho_max=1.0, require_stable_pred=False)),
            ("combo-static", dict(tau_conf=0.98, tau_margin=0.8, patience=2,
                                  rho_min=0.2, rho_max=1.0, require_stable_pred=False)),
            ("conf-annealed", dict(tau_hi=0.999, tau_lo=0.95, gamma=1.0,
                                   patience=2, rho_min=0.2, rho_max=1.0,
                                   require_stable_pred=False)),
            ("conf-3stage", dict(tau1=0.999, tau2=0.99, tau3=0.95,
                                 n1=5, n2=3, n3=2, b1=0.35, b2=0.70,
                                 rho_min=0.2, rho_max=1.0,
                                 require_stable_pred=False)),
        ]
        for fam, params in cases:
            p = policy_from_params(fam, params)
            d = p.state_dict()
            q = policy_from_params(fam, d)
            self.assertEqual(q.state_dict(), d, msg=fam)

    def test_bundle_roundtrip_and_tamper(self):
        exp = _tiny_exp(self.tmp)
        ts = _trace(high=True)
        spec = ExitSpec(epsilon=0.0, family="conf-static", quick=True, refine=False)
        res = search_best(ts, spec)
        out = os.path.join(self.tmp, "bundle")
        save_bundle(exp, out, res, ts.meta, spec)
        self.assertTrue(verify_bundle(out))

        model = load_exit_model(out, device="cpu")
        logits, info = model.predict(torch.randn(2, 20, 1))
        self.assertEqual(tuple(logits.shape), (2, 3))
        self.assertTrue((info["stop_step"] >= 0).all())
        self.assertTrue((info["stop_step"] < 20).all())
        logits_d, _ = model.predict_dense(torch.randn(2, 20, 1))
        self.assertEqual(tuple(logits_d.shape), (2, 3))

        single = export_single_file(out)
        model2 = load_exit_model(single, device="cpu")
        logits2, _ = model2.predict(torch.randn(2, 20, 1))
        self.assertEqual(tuple(logits2.shape), (2, 3))

        # 篡改权重后，默认校验必须失败
        with open(os.path.join(out, "best.pth"), "ab") as f:
            f.write(b"tamper")
        with self.assertRaises(BundleIntegrityError):
            load_exit_model(out, device="cpu", verify=True)

    def test_calibrate_tiny_integration(self):
        """真正走 calibrate（会尝试构建 loader，toy 数据不存在时应失败得清楚）。"""
        exp = _tiny_exp(self.tmp)
        spec = ExitSpec(epsilon=0.0, family="conf-static", quick=True,
                        max_samples=4, refine=False)
        # 没有 dataset_sampled，预期 FileNotFoundError/RuntimeError，而不是静默成功
        with self.assertRaises(Exception):
            calibrate(exp, spec, os.path.join(self.tmp, "b"), device="cpu",
                      cache_dir=os.path.join(self.tmp, "cache"))

    def test_exit_spec_validation(self):
        with self.assertRaises(ValueError):
            ExitSpec(epsilon=0.5, family="nope")
        with self.assertRaises(ValueError):
            ExitSpec(epsilon=-1, family="conf-static")
        with self.assertRaises(ValueError):
            ExitSpec(epsilon=0.5, family="conf-static", objective="acc")


if __name__ == "__main__":
    unittest.main(verbosity=2)
