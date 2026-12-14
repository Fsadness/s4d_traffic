#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""量化模型「顺序递推 + 提前退出」的单元/集成测试（CPU 可跑，秒级）。

覆盖：
- 流式逐步 logits 与整段 forward 等价；
- prefix-logits 与逐步 logits 的末步一致；
- ragged batching 与 dense 流式一致（无策略时）；
- 策略提前退出：stop_step/steps 正确，ragged 与 dense 一致；
- `segment_bits` 在流式模式下明确抛错；
- 量化 checkpoint 保存/加载后流式结果一致；
- `quant.runtime.QuantExitModel.evaluate` 的 exit/full 口径一致。

运行：
    python tests/test_quant_early_exit.py -v
"""

import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from policies.base import ExitPolicy  # noqa: E402
from quant.config import QuantConfig, parse_segment_bits  # noqa: E402
from quant.model import (  # noqa: E402
    QuantS4DClassification,
    load_quant_checkpoint,
    save_quant_checkpoint,
)
from quant.runtime import QuantExitModel  # noqa: E402


D_INPUT = 3
D_OUTPUT = 4
D_MODEL = 16
D_STATE = 8
LENGTH = 16


def _qcfg(segment_bits=None):
    return QuantConfig(
        bits_a=8, bits_b=4, bits_c=4, bits_d=4,
        bits_state=8, bits_act=6, bits_other=4,
        symmetric=False, per_head=True, percentile=99.999,
        calibration="static", param_mode="continuous",
        segment_bits=segment_bits or [],
    )


def _make_model(segment_bits=None, streaming=False, policy=None):
    torch.manual_seed(0)
    model = QuantS4DClassification(
        d_input=D_INPUT, d_output=D_OUTPUT, d_model=D_MODEL,
        n_layers=2, dropout=0.0, prenorm=False, lr=0.001,
        cfg=_qcfg(segment_bits), param_mode="continuous",
        d_state=D_STATE, streaming=streaming,
        early_stop_strategy=policy, debug=True,
    )
    _calibrate(model)
    return model


def _calibrate(model, batch=2, length=LENGTH, n_batches=2):
    """权重 + 激活/状态的静态校准（与 quant.calibrate 同流程，但用随机数据）。"""
    model.calibrate_weights()
    model.eval()
    model.set_quantization(False)
    model.set_observing(True)
    with torch.no_grad():
        for _ in range(n_batches):
            model(torch.randn(batch, length, D_INPUT))
    model.set_observing(False)
    for q in model.quantizers():
        q.freeze()
    model.set_quantization(True)
    model.prepare_for_inference()


def _x(batch=3, length=LENGTH, seed=7):
    torch.manual_seed(seed)
    return torch.randn(batch, length, D_INPUT)


class _StopAt(ExitPolicy):
    """测试用：step >= at 时所有样本退出。"""

    name = "test-stop-at"

    def __init__(self, at):
        self.at = int(at)

    def should_stop(self, logits, step, total_steps=None, return_info=True):
        should = torch.full(
            (logits.size(0),), bool(step >= self.at),
            dtype=torch.bool, device=logits.device,
        )
        return should, ({"reason": "test"} if return_info else None)


class QuantStreamingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="quant_exit_test_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_streaming_matches_full_forward(self):
        model = _make_model()
        x = _x()
        with torch.no_grad():
            full = model(x)

        model.enable_streaming(debug=True)
        with torch.no_grad():
            stream = model.forward_step_logits(x)[:, -1]

        torch.testing.assert_close(stream, full, atol=1e-4, rtol=1e-4)

    def test_prefix_logits_matches_last_step(self):
        model = _make_model()
        x = _x()
        with torch.no_grad():
            prefix = model.forward_prefix_logits(x)
        self.assertEqual(tuple(prefix.shape), (x.size(0), LENGTH, D_OUTPUT))

        model.enable_streaming(debug=True)
        with torch.no_grad():
            full = model.forward_step_logits(x)
        torch.testing.assert_close(prefix, full, atol=1e-4, rtol=1e-4)

    def test_ragged_matches_dense_without_policy(self):
        model = _make_model()
        model.enable_streaming(debug=True)
        x = _x()

        with torch.no_grad():
            dense_logits, dense_info = model._forward_stream(x, early_stop=False)
            ragged_logits, ragged_info = model.forward_stream_ragged(
                x, early_stop=False, sync_every=1
            )

        torch.testing.assert_close(ragged_logits, dense_logits, atol=1e-5, rtol=1e-5)
        self.assertTrue((ragged_info["stop_step"] == LENGTH - 1).all())
        self.assertTrue((dense_info["stop_step"] == LENGTH - 1).all())

    def test_policy_stops_at_expected_step(self):
        policy = _StopAt(at=4)
        model = _make_model(policy=policy)
        model.enable_streaming(early_stop_strategy=policy, debug=True)
        x = _x()

        with torch.no_grad():
            logits, info = model.forward_stream_ragged(x, sync_every=1)
        self.assertTrue((info["stop_step"] == 4).all())
        self.assertTrue((info["steps"] == 5).all())
        # 退出时刻的 logits 应固定为第 4 步（0-based）的 logits
        with torch.no_grad():
            step_logits = model.forward_step_logits(x)[:, 4]
        torch.testing.assert_close(logits, step_logits, atol=1e-4, rtol=1e-4)

    def test_dense_stream_stops_early(self):
        policy = _StopAt(at=4)
        model = _make_model(policy=policy)
        model.enable_streaming(early_stop_strategy=policy, debug=True)
        x = _x()
        with torch.no_grad():
            logits, info = model(x)
        self.assertEqual(tuple(logits.shape), (x.size(0), D_OUTPUT))
        self.assertTrue((info["stop_step"] == 4).all())

    def test_debug_info_keys(self):
        model = _make_model()
        model.enable_streaming(debug=True)
        x = _x()
        with torch.no_grad():
            logits, all_stop, info = model.forward_step(x[:, 0])
        self.assertEqual(tuple(logits.shape), (x.size(0), D_OUTPUT))
        for key in ("prediction", "confidence", "should_stop", "current_step", "info"):
            self.assertIn(key, info)
        self.assertFalse(bool(all_stop))

    def test_segment_bits_streaming_raises(self):
        model = _make_model(segment_bits=parse_segment_bits("0:8:8"))
        model.enable_streaming(debug=True)
        with self.assertRaises(RuntimeError):
            model.forward_step_logits(_x())

    def test_checkpoint_roundtrip_streaming(self):
        model = _make_model()
        model.enable_streaming(debug=True)
        path = os.path.join(self.tmp, "quant.pth")
        save_quant_checkpoint(model, path)

        restored = load_quant_checkpoint(
            path, map_location="cpu", streaming=True,
            early_stop_strategy=None, debug=True,
        )
        restored.eval()
        restored.set_quantization(True)
        restored.set_observing(False)
        restored.prepare_for_inference()

        x = _x()
        with torch.no_grad():
            before = model.forward_step_logits(x)[:, -1]
            after = restored.forward_step_logits(x)[:, -1]
        torch.testing.assert_close(after, before, atol=1e-5, rtol=1e-5)

    def test_runtime_evaluate_full_equals_exit(self):
        from torch.utils.data import DataLoader, TensorDataset

        model = _make_model()
        model.enable_streaming(early_stop_strategy=None, debug=True)
        wrapper = QuantExitModel(model, policy=None, meta={}, device="cpu")

        x = _x(batch=6)
        y = torch.randint(0, D_OUTPUT, (6,))
        loader = DataLoader(TensorDataset(x, y), batch_size=3)
        payload = wrapper.evaluate(loader, split="test", sync_every=1)

        s = payload["streaming"]
        self.assertAlmostEqual(s["exit_acc"], s["full_acc"], places=4)
        self.assertAlmostEqual(s["avg_steps"], LENGTH, places=6)
        self.assertEqual(s["total_steps"], LENGTH)
        for key in ("p50_steps", "p95_steps", "work_pct", "latency_ms_per_sample"):
            self.assertIn(key, s)

    def test_runtime_evaluate_trace_smoke(self):
        """离线 trace-replay 口径：none 策略下应跑满 L，且 mode 标记正确。"""
        from torch.utils.data import DataLoader, TensorDataset

        model = _make_model()
        model.enable_streaming(early_stop_strategy=None, debug=True)
        wrapper = QuantExitModel(model, policy=None, meta={}, device="cpu")

        x = _x(batch=6)
        y = torch.randint(0, D_OUTPUT, (6,))
        loader = DataLoader(TensorDataset(x, y), batch_size=3)
        payload = wrapper.evaluate_trace(loader, split="test")

        self.assertEqual(payload["mode"], "trace_replay")
        s = payload["streaming"]
        self.assertAlmostEqual(s["avg_steps"], LENGTH, places=6)
        self.assertAlmostEqual(s["exit_acc"], s["full_acc"], places=4)

    @staticmethod
    def _step_curve(model, x, y):
        with torch.no_grad():
            logits = model.forward_prefix_logits(x)
        pred = logits.argmax(-1)
        return (pred.eq(y.unsqueeze(1)).float().mean(0) * 100).numpy()

    def test_evaluate_trunc_fixed(self):
        from torch.utils.data import DataLoader, TensorDataset

        model = _make_model()
        model.enable_streaming(early_stop_strategy=None, debug=True)
        wrapper = QuantExitModel(model, policy=None, meta={}, device="cpu")
        x = _x(batch=6)
        y = torch.randint(0, D_OUTPUT, (6,))
        loader = DataLoader(TensorDataset(x, y), batch_size=3)

        curve = self._step_curve(model, x, y)
        T = 5
        payload = wrapper.evaluate_trunc(loader, steps=T, mode="trace")
        r = payload["trunc"]
        self.assertEqual(r["steps"], T)
        self.assertAlmostEqual(r["trunc_acc"], float(curve[T - 1]), places=3)
        self.assertAlmostEqual(r["full_acc"], float(curve[-1]), places=3)
        self.assertAlmostEqual(r["work_pct"], round(100.0 * T / LENGTH, 3), places=3)

    def test_evaluate_trunc_peak(self):
        from torch.utils.data import DataLoader, TensorDataset

        model = _make_model()
        model.enable_streaming(early_stop_strategy=None, debug=True)
        wrapper = QuantExitModel(model, policy=None, meta={}, device="cpu")
        xv, yv = _x(batch=8, seed=11), torch.randint(0, D_OUTPUT, (8,))
        xt, yt = _x(batch=8, seed=12), torch.randint(0, D_OUTPUT, (8,))
        valid_loader = DataLoader(TensorDataset(xv, yv), batch_size=4)
        test_loader = DataLoader(TensorDataset(xt, yt), batch_size=4)

        vcurve = self._step_curve(model, xv, yv)
        tcurve = self._step_curve(model, xt, yt)
        payload = wrapper.evaluate_trunc_peak(
            valid_loader, test_loader, mode="trace", grid="all"
        )
        r = payload["trunc_peak"]
        T_expected = int(vcurve.argmax()) + 1
        self.assertEqual(r["T_star"], T_expected)
        self.assertAlmostEqual(r["test_acc_at_Tstar"], float(tcurve[T_expected - 1]), places=3)
        self.assertAlmostEqual(r["full_test"], float(tcurve[-1]), places=3)
        self.assertAlmostEqual(r["delta_acc"],
                               round(float(tcurve[-1] - tcurve[T_expected - 1]), 4),
                               places=3)

        payload2 = wrapper.evaluate_trunc_peak(
            valid_loader, test_loader, mode="trace", grid="frac1pct"
        )
        T2 = payload2["trunc_peak"]["T_star"]
        candidates = QuantExitModel._trunc_grid(LENGTH, "frac1pct")
        best = candidates[int(vcurve[np.asarray(candidates) - 1].argmax())]
        self.assertEqual(T2, best)


@unittest.skipUnless(
    os.environ.get("QUANT_EXIT_INTEGRATION_EXP")
    and os.environ.get("QUANT_EXIT_INTEGRATION_CKPT"),
    "设置 QUANT_EXIT_INTEGRATION_EXP/CKPT/DATA 后运行真实 checkpoint 一致性验证",
)
class QuantExitIntegrationTest(unittest.TestCase):
    """真实量化 checkpoint：full 与 streaming 在确定性模式下应逐比特一致。"""

    def test_real_checkpoint_streaming_bitwise_parity(self):
        from quant.data import load_experiment_config, make_loader
        from quant.model import load_quant_checkpoint
        from quant.runtime import deterministic_quant_inference

        exp = os.environ["QUANT_EXIT_INTEGRATION_EXP"]
        ckpt = os.environ["QUANT_EXIT_INTEGRATION_CKPT"]
        data_dir = os.environ.get("QUANT_EXIT_INTEGRATION_DATA") or None
        device = "cuda" if torch.cuda.is_available() else "cpu"

        cfg = load_experiment_config(exp)
        loader = make_loader(cfg, split="test", data_dir=data_dir,
                             batch_size=16, num_workers=0,
                             max_samples=32, seed=0)
        inputs, _ = next(iter(loader))
        inputs = inputs.to(device)

        full = load_quant_checkpoint(ckpt, map_location=device, streaming=False)
        full.eval(); full.set_quantization(True); full.set_observing(False)
        full.prepare_for_inference()

        stream = load_quant_checkpoint(ckpt, map_location=device, streaming=True)
        stream.eval(); stream.set_quantization(True); stream.set_observing(False)
        stream.prepare_for_inference()
        stream.enable_streaming(debug=True)

        with deterministic_quant_inference():
            with torch.no_grad():
                ref = full(inputs)
                rag, info = stream.forward_stream_ragged(inputs, sync_every=8)

        diff = (ref - rag).abs().max().item()
        self.assertLess(diff, 1e-5, f"full vs streaming max|d|={diff}")
        self.assertTrue(bool((ref.argmax(1) == rag.argmax(1)).all()))
        self.assertTrue(bool((info["stop_step"] == inputs.size(1) - 1).all()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
