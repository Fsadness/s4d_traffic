"""护栏测试：QAT 真续训。

覆盖：
- checkpoint 的 `training_state` 往返（Adam 动量 / epoch / history / RNG）；
- 1+1 段续训与 2 段连续训练的最终参数逐位一致（dropout=0，确定性）；
- `train_qat` 的全局 epoch 编号（`start_epoch` 偏移，checkpoint 文件名不再互相覆盖）；
- 旧 checkpoint（无 `training_state`）仍可加载，并回退为仅热启动。
"""

import os
import sys
import tempfile
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from quant import QuantConfig  # noqa: E402
from quant.model import (  # noqa: E402
    QuantS4DClassification,
    load_quant_checkpoint,
    save_quant_checkpoint,
)
from quant.qat import (  # noqa: E402
    build_qat_optimizer,
    capture_rng_state,
    restore_optimizer_state,
    restore_rng_state,
    train_qat,
)


def build_model(d_input=1, d_output=6):
    cfg = QuantConfig(
        bits_a=8, bits_b=4, bits_c=4, bits_d=4,
        bits_state=8, bits_act=6, bits_other=4,
        quantize_state=True, quantize_activations=True, quantize_weights=True,
    )
    model = QuantS4DClassification(
        d_input=d_input, d_output=d_output, d_model=16, n_layers=1, d_state=8,
        dropout=0.0, cfg=cfg, param_mode="continuous",
    )
    model.mark_calibrated()
    return model


def make_data(epochs=1, length=8, d_input=1, batch=4, seed=7):
    gen = torch.Generator().manual_seed(seed)
    batches = []
    for _ in range(epochs):
        batches.append((
            torch.randn(batch, length, d_input, generator=gen),
            torch.randint(0, 6, (batch,), generator=gen),
        ))
    return batches


class QatResumeTest(unittest.TestCase):
    def test_resume_reproduces_continuous_training(self):
        """1 轮 + 断点续 1 轮 必须与连续 2 轮完全等价（Adam 动量与参数都对得上）。"""
        data = make_data(epochs=1)

        torch.manual_seed(0)
        ref = build_model()
        torch.manual_seed(0)
        seg = build_model()

        ref_opt = build_qat_optimizer(ref, lr=1e-3)
        train_qat(ref, data, device="cpu", epochs=2, lr=1e-3,
                  optimizer=ref_opt, log_fn=lambda *_: None)

        seg_opt = build_qat_optimizer(seg, lr=1e-3)
        train_qat(seg, data, device="cpu", epochs=1, lr=1e-3,
                  optimizer=seg_opt, log_fn=lambda *_: None)

        path = os.path.join(tempfile.mkdtemp(), "quant_epoch1.pth")
        save_quant_checkpoint(
            seg, path, meta={"epoch": 1},
            training_state={
                "optimizer": seg_opt.state_dict(),
                "epoch": 1,
                "history": [{"epoch": 0}],
                "rng": capture_rng_state(),
            },
        )

        seg2, state = load_quant_checkpoint(path, with_training_state=True)
        self.assertEqual(state["epoch"], 1)
        self.assertIn("optimizer", state)
        self.assertTrue(state["optimizer"]["state"], "Adam 动量没有被保存")

        seg2_opt = build_qat_optimizer(seg2, lr=1e-3)
        self.assertTrue(restore_optimizer_state(seg2_opt, state["optimizer"]))

        train_qat(
            seg2, data, device="cpu", epochs=1, lr=1e-3,
            optimizer=seg2_opt,
            optimizer_state=state["optimizer"],
            rng_state=state["rng"],
            start_epoch=1,
            log_fn=lambda *_: None,
        )

        for (name_ref, p_ref), (name_seg, p_seg) in zip(
            ref.named_parameters(), seg2.named_parameters()
        ):
            self.assertEqual(name_ref, name_seg)
            self.assertTrue(
                torch.allclose(p_ref, p_seg, atol=1e-7),
                f"{name_ref} 续训与连续训练不一致，最大误差 "
                f"{(p_ref - p_seg).abs().max().item():.3e}",
            )

    def test_start_epoch_offsets_history_and_callback(self):
        model = build_model()
        seen = []
        history = train_qat(
            model, make_data(epochs=1), device="cpu", epochs=2, start_epoch=3,
            lr=1e-3, log_fn=lambda *_: None,
            epoch_callback=lambda m, epoch, record: seen.append(epoch),
        )
        self.assertEqual(seen, [3, 4])
        self.assertEqual([record["epoch"] for record in history], [3, 4])

    def test_training_state_captures_epoch_and_history(self):
        model = build_model()
        opt = build_qat_optimizer(model, lr=1e-3)
        records = []
        train_qat(
            model, make_data(epochs=1), device="cpu", epochs=1, lr=1e-3,
            optimizer=opt, log_fn=lambda *_: None,
            epoch_callback=lambda m, epoch, record: records.append(record),
        )
        path = os.path.join(tempfile.mkdtemp(), "quant_epoch1.pth")
        save_quant_checkpoint(
            model, path, meta={"epoch": 1},
            training_state={
                "optimizer": opt.state_dict(),
                "epoch": 1,
                "history": records,
                "rng": capture_rng_state(),
            },
        )
        _, state = load_quant_checkpoint(path, with_training_state=True)
        self.assertEqual(state["epoch"], 1)
        self.assertEqual(len(state["history"]), 1)
        self.assertIn("train_loss", state["history"][0])
        self.assertEqual(state["meta"]["epoch"], 1)

    def test_rng_restore_keeps_dataloader_shuffle_order(self):
        """RNG 恢复后，续训首个 epoch 的 shuffle 顺序与连续训练一致。"""
        from torch.utils.data import DataLoader, TensorDataset

        dataset = TensorDataset(torch.arange(32).float().unsqueeze(1))

        def order(loader):
            batch_order = []
            for (x,) in loader:
                batch_order.extend(int(i) for i in x.flatten())
            return batch_order

        torch.manual_seed(1234)
        continuous = DataLoader(dataset, batch_size=4, shuffle=True)
        order(continuous)
        expected = order(continuous)

        torch.manual_seed(1234)
        segmented = DataLoader(dataset, batch_size=4, shuffle=True)
        order(segmented)
        state = capture_rng_state()
        torch.manual_seed(999)      # 模拟重启后的 RNG 漂移
        torch.randn(3)
        self.assertTrue(restore_rng_state(state))
        self.assertEqual(order(segmented), expected)

    def test_legacy_checkpoint_without_training_state(self):
        """旧版本 checkpoint（无 training_state）仍能加载，且默认调用返回模型本身。"""
        model = build_model()
        path = os.path.join(tempfile.mkdtemp(), "legacy.pth")
        save_quant_checkpoint(model, path, meta={"epoch": 1})

        loaded, state = load_quant_checkpoint(path, with_training_state=True)
        self.assertIsNone(state.get("optimizer"))
        self.assertEqual(state["meta"]["epoch"], 1)
        self.assertFalse(
            restore_optimizer_state(build_qat_optimizer(loaded), state.get("optimizer"))
        )
        self.assertTrue(hasattr(load_quant_checkpoint(path), "backbone"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
