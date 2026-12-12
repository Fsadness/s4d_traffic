"""护栏测试：默认策略不早退 + 新策略的语义、重置、单调性与离线一致性。

运行：
    python tests/test_exit_policy.py
    python -m unittest tests.test_exit_policy -v
"""

import math
import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from policies import (  # noqa: E402
    AnnealedConfidenceStepExit,
    ComboStepExit,
    ExitPolicy,
    MarginStepExit,
    StaticConfidenceStepExit,
    ThreeStageExit,
    build_exit_policy,
    simulate_exit,
    simulate_exit_fast,
)


def _scores_from_logits(logits):
    probs = torch.softmax(logits, dim=-1)
    conf, pred = probs.max(dim=-1)
    top2 = probs.topk(2, dim=-1).values
    margin = top2[..., 0] - top2[..., 1]
    return conf, margin, pred


class ExitPolicyTest(unittest.TestCase):
    def test_default_policy_never_stops(self):
        policy = build_exit_policy("none")
        self.assertIsInstance(policy, ExitPolicy)
        policy.reset(batch_size=4, total_steps=100)

        logits = torch.randn(4, 6) * 100
        should_stop, info = policy.should_stop(logits, step=0, total_steps=100)

        self.assertEqual(should_stop.dtype, torch.bool)
        self.assertEqual(tuple(should_stop.shape), (4,))
        self.assertFalse(bool(should_stop.any()))
        self.assertIsNone(info)

    def test_streaming_model_runs_full_length(self):
        from models.networks.s4d_classification import Model

        length = 24
        model = Model(
            d_input=1,
            d_output=6,
            d_model=32,
            n_layers=1,
            dropout=0.0,
            kernel_type="recurrent",
            streaming=True,
            early_stop_strategy=build_exit_policy("none"),
            debug=True,
        ).eval()
        model.prepare_for_inference()

        x = torch.zeros(2, length, 1)
        with torch.no_grad():
            logits, info = model(x)

        self.assertEqual(tuple(logits.shape), (2, 6))
        self.assertEqual(model._total_steps, length)
        self.assertTrue(bool((info["stop_step"] == length - 1).all()))
        self.assertEqual(model.get_statistics()["avg_stop_step"], float(length - 1))

    def test_policy_is_reset_by_model(self):
        """同一 batch size 的第二个 batch 不能继承上一个 batch 的 stopped/count。"""
        from models.networks.s4d_classification import Model

        class CountingPolicy(ExitPolicy):
            def __init__(self):
                self.resets = 0

            def reset(self, batch_size, total_steps=None, device=None):
                self.resets += 1

        policy = CountingPolicy()
        model = Model(
            d_input=1, d_output=3, d_model=8, n_layers=1, dropout=0.0,
            kernel_type="recurrent", streaming=True,
            early_stop_strategy=policy, debug=False,
        ).eval()
        model.prepare_for_inference()
        model.reset_state(2, torch.device("cpu"), total_steps=4)
        self.assertEqual(policy.resets, 1)

    def test_policy_reset_clears_stopped_state(self):
        policy = StaticConfidenceStepExit(tau=0.9, patience=1, rho_min=0.0)
        policy.reset(2, 10)
        high = torch.tensor([[10.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        stop, _ = policy.should_stop(high, step=0, total_steps=10)
        self.assertTrue(bool(stop.all()))

        policy.reset(2, 10)
        low = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        stop, _ = policy.should_stop(low, step=0, total_steps=10)
        self.assertFalse(bool(stop.any()))

    def test_static_patience(self):
        policy = StaticConfidenceStepExit(tau=0.9, patience=2, rho_min=0.0)
        policy.reset(1, 10)
        logits = torch.tensor([[10.0, 0.0, 0.0]])
        stops = []
        for t in range(10):
            stop, _ = policy.should_stop(logits, step=t, total_steps=10)
            stops.append(bool(stop.item()))
        self.assertEqual(stops, [False, True] + [True] * 8)  # 第 2 次连续命中才停

    def test_margin_is_not_confidence(self):
        """conf 高但 margin 不足时，margin 策略不应停；conf 策略应停。"""
        # p = (0.85, 0.15, ~0)：conf=0.85, margin=0.70
        a = torch.tensor([[2.0, 0.265, -10.0]])
        # p ≈ (0.993, 0.0067, ~0)：conf/margin 都高
        b = torch.tensor([[5.0, 0.0, -10.0]])

        margin_pol = MarginStepExit(tau_margin=0.8, patience=1, rho_min=0.0)
        margin_pol.reset(1, 5)
        self.assertFalse(bool(margin_pol.should_stop(a, 0, 5)[0].item()))
        margin_pol.reset(1, 5)
        self.assertTrue(bool(margin_pol.should_stop(b, 0, 5)[0].item()))

        conf_pol = StaticConfidenceStepExit(tau=0.8, patience=1, rho_min=0.0)
        conf_pol.reset(1, 5)
        self.assertTrue(bool(conf_pol.should_stop(a, 0, 5)[0].item()))

    def test_combo_requires_both(self):
        a = torch.tensor([[2.0, 0.265, -10.0]])   # conf 0.85 / margin 0.70
        b = torch.tensor([[5.0, 0.0, -10.0]])     # both high
        pol = ComboStepExit(tau_conf=0.8, tau_margin=0.8, patience=1, rho_min=0.0)
        pol.reset(1, 5)
        self.assertFalse(bool(pol.should_stop(a, 0, 5)[0].item()))
        pol.reset(1, 5)
        self.assertTrue(bool(pol.should_stop(b, 0, 5)[0].item()))

    def test_annealed_threshold_is_monotone(self):
        pol = AnnealedConfidenceStepExit(tau_hi=0.999, tau_lo=0.95, gamma=1.0)
        hi = pol._threshold(1, 100)
        mid = pol._threshold(50, 100)
        lo = pol._threshold(100, 100)
        self.assertGreater(hi, mid)
        self.assertGreater(mid, lo)
        self.assertAlmostEqual(lo, 0.95, places=6)

    def test_stable_pred_delays_exit(self):
        pol = StaticConfidenceStepExit(tau=0.0, patience=3, rho_min=0.0,
                                       require_stable_pred=True)
        pol.reset(1, 10)
        preds = [0, 0, 1, 1, 1, 1]
        logits = []
        for c in preds:
            row = [-10.0, -10.0, -10.0]
            row[c] = 10.0
            logits.append(torch.tensor([row]))
        first_stop = None
        for t, lg in enumerate(logits):
            stop, _ = pol.should_stop(lg, step=t, total_steps=10)
            if bool(stop.item()):
                first_stop = t + 1
                break
        # 预测在 t=3 变化并重置窗口；t=4,5,6 连续一致 -> 最早 t=6 退出
        self.assertEqual(first_stop, 6)

    def test_forward_returns_final_logits(self):
        """早退后返回的必须是 `_final_logits`，不是循环最后一轮的 logits。"""
        from models.networks.s4d_classification import Model

        pol = StaticConfidenceStepExit(tau=0.0, patience=1, rho_min=0.0)
        model = Model(
            d_input=1, d_output=3, d_model=8, n_layers=1, dropout=0.0,
            kernel_type="recurrent", streaming=True,
            early_stop_strategy=pol, debug=True,
        ).eval()
        model.prepare_for_inference()
        x = torch.zeros(2, 6, 1)
        with torch.no_grad():
            out, info = model(x)
        self.assertIs(out, model._final_logits)
        self.assertTrue(bool((info["stop_step"] == 0).all()))

    def test_prefix_logits_match_streaming(self):
        """快速轨迹路径（prefix logits）必须与逐步 forward_step 一致。"""
        from models.networks.s4d_classification import Model

        torch.manual_seed(1)
        model = Model(
            d_input=1, d_output=3, d_model=8, n_layers=1, dropout=0.0,
            kernel_type="recurrent", streaming=True,
            early_stop_strategy=build_exit_policy("none"), debug=False,
        ).eval()
        model.prepare_for_inference()
        x = torch.randn(2, 12, 1)

        with torch.no_grad():
            prefix = model.forward_prefix_logits(x)
            out, _ = model(x)
        self.assertTrue(torch.allclose(prefix[:, -1], out, atol=1e-5))

        model.reset_state(2, torch.device("cpu"), total_steps=12)
        with torch.no_grad():
            for t in range(6):
                step_logits, _, _ = model.forward_step(x[:, t])
                self.assertTrue(
                    torch.allclose(step_logits, prefix[:, t], atol=1e-5),
                    msg=f"step {t} mismatch",
                )

    def test_step_logits_match_streaming(self):
        """精确轨迹路径（forward_step_logits）必须与真实 streaming 输出一致。"""
        from models.networks.s4d_classification import Model

        torch.manual_seed(2)
        model = Model(
            d_input=1, d_output=3, d_model=8, n_layers=1, dropout=0.0,
            kernel_type="recurrent", streaming=True,
            early_stop_strategy=build_exit_policy("none"), debug=False,
        ).eval()
        model.prepare_for_inference()
        x = torch.randn(2, 10, 1)
        with torch.no_grad():
            seq = model.forward_step_logits(x)
            out, _ = model(x)
        self.assertTrue(torch.allclose(seq[:, -1], out, atol=1e-6))

    def test_ragged_matches_dense(self):
        """ragged batching 与 dense 流式必须给出相同的退出步数与最终 logits。"""
        from models.networks.s4d_classification import Model

        class StepPolicy(ExitPolicy):
            def reset(self, batch_size, total_steps=None, device=None):
                self.stop_at = torch.tensor(
                    [1, 3, 5, 7][:batch_size], dtype=torch.long, device=device
                )

            def should_stop(self, logits, step, total_steps=None, return_info=True):
                stop = (step + 1) >= self.stop_at
                return stop, None

            def select_active(self, keep):
                self.stop_at = self.stop_at[keep]

        torch.manual_seed(4)
        model = Model(
            d_input=1, d_output=3, d_model=8, n_layers=1, dropout=0.0,
            kernel_type="recurrent", streaming=True,
            early_stop_strategy=StepPolicy(), debug=True,
        ).eval()
        model.prepare_for_inference()
        x = torch.randn(4, 8, 1)

        with torch.no_grad():
            out_dense, info_dense = model(x)
            out_rag, info_rag = model.forward_stream_ragged(x)
            out_rag4, info_rag4 = model.forward_stream_ragged(x, sync_every=4)

        self.assertTrue(torch.allclose(out_dense, out_rag, atol=1e-5))
        self.assertTrue(torch.equal(info_dense["stop_step"], info_rag["stop_step"]))
        self.assertTrue(torch.allclose(out_dense, out_rag4, atol=1e-5))
        self.assertTrue(torch.equal(info_dense["stop_step"], info_rag4["stop_step"]))

    def test_simulate_exit_matches_should_stop(self):
        torch.manual_seed(0)
        N, L, K = 12, 40, 4
        logits = torch.randn(N, L, K)
        conf, margin, pred = _scores_from_logits(logits)

        for make in (
            lambda: StaticConfidenceStepExit(tau=0.7, patience=2, rho_min=0.1),
            lambda: MarginStepExit(tau_margin=0.4, patience=2, rho_min=0.1),
            lambda: ComboStepExit(tau_conf=0.7, tau_margin=0.3, patience=2, rho_min=0.1),
            lambda: AnnealedConfidenceStepExit(tau_hi=0.9, tau_lo=0.5, gamma=1.0,
                                               patience=2, rho_min=0.1),
        ):
            exits_sim, _ = simulate_exit(make(), conf, margin, pred, L)

            pol = make()
            pol.reset(N, L)
            exits_ref = torch.full((N,), L, dtype=torch.long)
            done = torch.zeros(N, dtype=torch.bool)
            for t in range(L):
                stop, _ = pol.should_stop(logits[:, t], t, L)
                newly = stop & ~done
                exits_ref[newly] = t + 1
                done = done | stop
            self.assertTrue(torch.equal(exits_sim, exits_ref), msg=pol.describe())

    def test_fast_simulator_matches_slow(self):
        torch.manual_seed(3)
        N, L, K = 24, 60, 4
        logits = torch.randn(N, L, K)
        conf, margin, pred = _scores_from_logits(logits)

        policies = [
            StaticConfidenceStepExit(tau=0.7, patience=2, rho_min=0.1),
            MarginStepExit(tau_margin=0.4, patience=2, rho_min=0.1),
            ComboStepExit(tau_conf=0.7, tau_margin=0.3, patience=2, rho_min=0.1),
            AnnealedConfidenceStepExit(tau_hi=0.9, tau_lo=0.5, gamma=1.0,
                                       patience=2, rho_min=0.1),
            AnnealedConfidenceStepExit(tau_hi=0.9, tau_lo=0.5, gamma=2.0,
                                       patience=3, rho_min=0.15),
            StaticConfidenceStepExit(tau=0.0, patience=2, rho_min=0.0,
                                     require_stable_pred=True),
            ThreeStageExit(tau1=0.9, tau2=0.6, tau3=0.2,
                           n1=5, n2=3, n3=2, b1=0.3, b2=0.7, rho_min=0.1),
        ]
        for pol in policies:
            slow, _ = simulate_exit(pol, conf, margin, pred, L)
            fast, _ = simulate_exit_fast(pol, conf, margin, pred, L)
            self.assertTrue(torch.equal(slow, fast), msg=pol.describe())

    def test_legacy_recurrent_model_name_is_alias(self):
        from models.networks.s4d_classification import Model
        from models.networks.s4d_recurrent_classification import Model as LegacyModel

        cfg = dict(d_input=1, d_output=6, d_model=32, n_layers=1, dropout=0.0)

        merged = Model(**cfg, kernel_type="recurrent", streaming=True)
        legacy = LegacyModel(**cfg)

        self.assertTrue(legacy.streaming)
        self.assertEqual(legacy.backbone.kernel_type, "recurrent")
        self.assertEqual(set(merged.state_dict()), set(legacy.state_dict()))

    def test_unknown_policy_raises(self):
        with self.assertRaises(ValueError):
            build_exit_policy("does-not-exist")


if __name__ == "__main__":
    unittest.main(verbosity=2)
