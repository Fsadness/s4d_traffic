"""共享 chunk 策略引擎与逐 step 策略语义一致性测试。"""

import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from policies.chunk_exit import gate_len_for, init_state, plan_chunk  # noqa: E402
from policies.conf_step_exit import (  # noqa: E402
    AnnealedConfidenceStepExit, ComboStepExit, MarginStepExit,
    StaticConfidenceStepExit, ThreeStageExit, simulate_exit_fast,
)


def host_policy(family, params):
    common = dict(
        patience=int(params.get("patience", params.get("n", 3))),
        rho_min=float(params.get("rho_min", 0.1)),
        rho_max=float(params.get("rho_max", 1.0)),
        require_stable_pred=bool(params.get(
            "require_stable_pred", params.get("stable", False))),
    )
    if family == "conf-static":
        return StaticConfidenceStepExit(tau=params["tau"], **common)
    if family == "margin-static":
        return MarginStepExit(tau_margin=params["tau_margin"], **common)
    if family == "combo-static":
        return ComboStepExit(tau_conf=params["tau_conf"],
                             tau_margin=params["tau_margin"], **common)
    if family == "conf-annealed":
        return AnnealedConfidenceStepExit(
            tau_hi=params["tau_hi"], tau_lo=params["tau_lo"],
            gamma=params.get("gamma", 1.0), **common)
    if family == "conf-3stage":
        return ThreeStageExit(
            tau1=params["tau1"], tau2=params["tau2"], tau3=params["tau3"],
            n1=params["n1"], n2=params["n2"], n3=params["n3"],
            b1=params.get("b1", 0.35), b2=params.get("b2", 0.70),
            rho_min=float(params.get("rho_min", 0.1)),
            rho_max=float(params.get("rho_max", 1.0)))
    raise ValueError(family)


class ChunkPolicyTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.B, self.L, self.C = 32, 177, 7
        self.logits = torch.randn(self.B, self.L, self.C)
        probs = torch.softmax(self.logits.float(), dim=-1)
        self.conf, self.pred = probs.max(dim=-1)
        top2 = probs.topk(2, dim=-1).values
        self.margin = top2[..., 0] - top2[..., 1]

    def _run_engine(self, family, params, chunk):
        get = []
        for b in range(self.B):
            state = init_state(1, self.logits.device)
            t0, stop = 0, -1
            while t0 < self.L:
                T = min(chunk, self.L - t0)
                out = plan_chunk(self.logits[b:b + 1, t0:t0 + T], t0,
                                 self.L, family, params, state)
                if bool(out["any_stop"][0]):
                    stop = t0 + int(out["j_stop"][0].item()) + 1
                    break
                state = {"count": out["count"],
                         "prev_pred": out["prev_pred"]}
                t0 += T
            get.append(stop if stop >= 0 else self.L)
        return torch.tensor(get)

    def test_five_families_match_host(self):
        cases = [
            ("conf-static", {"tau": 0.99, "n": 2, "rho_min": 0.2}),
            ("conf-static", {"tau": 0.99, "n": 2, "rho_min": 0.2,
                             "stable": True}),
            ("margin-static", {"tau_margin": 0.7, "n": 2, "rho_min": 0.2}),
            ("combo-static", {"tau_conf": 0.98, "tau_margin": 0.7, "n": 3,
                              "rho_min": 0.2, "stable": True}),
            ("conf-annealed", {"tau_hi": 0.999, "tau_lo": 0.95,
                               "gamma": 1.0, "n": 2, "rho_min": 0.2}),
            ("conf-3stage", {"tau1": 0.999, "tau2": 0.99, "tau3": 0.95,
                             "n1": 5, "n2": 3, "n3": 2, "b1": 0.35,
                             "b2": 0.70, "rho_min": 0.2}),
        ]
        for family, params in cases:
            pol = host_policy(family, params)
            ex, _ = simulate_exit_fast(pol, self.conf, self.margin,
                                       self.pred, self.L)
            for chunk in (32, 7):
                got = self._run_engine(family, params, chunk)
                self.assertTrue(torch.equal(got.long(), ex.long()),
                                msg=f"{family} chunk={chunk}")

    def test_gate_len(self):
        self.assertEqual(gate_len_for("none", {}, 320), 0)
        self.assertEqual(gate_len_for("conf-static",
                                      {"rho_min": 0.3}, 320), 95)
        self.assertEqual(gate_len_for("conf-3stage",
                                      {"rho_min": 0.2}, 146), 29)


if __name__ == "__main__":
    unittest.main(verbosity=2)
