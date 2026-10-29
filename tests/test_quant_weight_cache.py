"""护栏测试：量化权重的推理缓存（PTQ/eval）与失效逻辑。

覆盖：
- 推理连续多次 forward，权重量化只执行一次；
- 缓存不改变数值结果；
- train() / set_quantization() / load_state_dict() 会清空缓存；
- 训练模式不做缓存，梯度正常。
"""

import os
import sys
import unittest
from collections import Counter

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from quant import QuantConfig  # noqa: E402
from quant.fake_quant import UniformQuantizer  # noqa: E402
from quant.model import QuantS4DClassification  # noqa: E402
from quant.modules import invalidate_weight_cache  # noqa: E402


def build_model():
    cfg = QuantConfig(
        bits_a=8, bits_b=4, bits_c=4, bits_d=4,
        bits_state=8, bits_act=6, bits_other=4,
        quantize_state=True, quantize_activations=True, quantize_weights=True,
    )
    model = QuantS4DClassification(
        d_input=1, d_output=6, d_model=32, n_layers=1, d_state=16,
        dropout=0.0, cfg=cfg, param_mode="continuous",
    )
    model.mark_calibrated()
    model.eval()
    return model


class WeightCacheTest(unittest.TestCase):
    def test_weight_quantization_runs_once(self):
        model = build_model()
        x = torch.randn(2, 16, 1)

        calls = Counter()
        original = UniformQuantizer.forward

        def counted(self, tensor):
            calls[self.name] += 1
            return original(self, tensor)

        UniformQuantizer.forward = counted
        try:
            with torch.no_grad():
                y1 = model(x)
                y2 = model(x)
                y3 = model(x)
        finally:
            UniformQuantizer.forward = original

        # 权重类量化器：3 次 forward 只应各执行 1 次
        self.assertEqual(calls["linear.weight"], 2)   # encoder + decoder
        self.assertEqual(calls["conv1d.weight"], 1)   # 单层
        self.assertEqual(calls["layernorm.weight"], 1)

        self.assertIsNotNone(model.backbone.encoder._cached_weight)
        self.assertIsNotNone(model.backbone.s4_layers[0].kernel._cached_A_bar)
        self.assertTrue(torch.equal(y1, y2) and torch.equal(y2, y3))

    def test_cache_does_not_change_output(self):
        model = build_model()
        x = torch.randn(2, 16, 1)

        with torch.no_grad():
            cached = model(x)
        invalidate_weight_cache(model)
        with torch.no_grad():
            fresh = model(x)

        self.assertTrue(torch.equal(cached, fresh))

    def test_train_and_toggle_clear_cache(self):
        model = build_model()
        x = torch.randn(2, 16, 1)

        with torch.no_grad():
            model(x)
        self.assertIsNotNone(model.backbone.encoder._cached_weight)

        model.train()
        self.assertIsNone(model.backbone.encoder._cached_weight)

        model.eval()
        with torch.no_grad():
            model(x)
        self.assertIsNotNone(model.backbone.encoder._cached_weight)

        model.set_quantization(False)
        self.assertIsNone(model.backbone.encoder._cached_weight)

    def test_training_mode_does_not_cache(self):
        model = build_model()
        model.train()
        x = torch.randn(2, 8, 1)

        out = model(x)
        out.sum().backward()

        self.assertIsNone(model.backbone.encoder._cached_weight)
        self.assertIsNotNone(model.decoder.weight.grad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
