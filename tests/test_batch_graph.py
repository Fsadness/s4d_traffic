"""Batch CUDA Graph（no early exit）：CPU/CUDA parity smoke test。"""

import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fast_exit.batch_graph import BatchGraphModel  # noqa: E402
from fast_exit.batch_bench import bench_batch_graph  # noqa: E402
from models.networks.s4d_classification import Model  # noqa: E402


class BatchGraphTest(unittest.TestCase):
    def _model(self):
        return Model(d_input=4, d_output=3, d_model=8, n_layers=1,
                     dropout=0.0, kernel_type="conv", streaming=False,
                     debug=False).eval()

    def test_pytorch_backend_parity(self):
        model = self._model()
        x = torch.randn(2, 16, 4)
        bg = BatchGraphModel(model, batch_size=2, seq_len=16, d_input=4,
                             device="cpu", backend="pytorch")
        with torch.no_grad():
            ref = model(x)
            got = bg.predict(x)
        self.assertEqual(tuple(got.shape), (2, 3))
        self.assertLess(float((ref - got).abs().max()), 1e-6)

    def test_rejects_wrong_bucket(self):
        bg = BatchGraphModel(self._model(), batch_size=2, seq_len=16, d_input=4,
                             device="cpu", backend="pytorch")
        with self.assertRaises(ValueError):
            bg.predict(torch.randn(1, 16, 4))

    def test_bench_smoke(self):
        model = self._model()
        batches = [torch.randn(2, 16, 4) for _ in range(2)]
        row = bench_batch_graph(model, batches, batch_size=2, backend="pytorch",
                                repeats=1, warmup=0, device="cpu")
        self.assertEqual(row["batch_size"], 2)
        self.assertGreater(row["graph_ms_per_batch"], 0.0)
        self.assertLess(row["max_abs_diff"], 1e-6)
        self.assertTrue(row["pred_match"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_graph_parity(self):
        model = self._model().cuda()
        x = torch.randn(4, 16, 4, device="cuda")
        bg = BatchGraphModel(model, batch_size=4, seq_len=16, d_input=4,
                             device="cuda", backend="cuda_graph")
        self.assertIn(bg.backend, ("cuda_graph", "pytorch"))
        with torch.no_grad():
            ref = model(x)
            got = bg.predict(x)
        self.assertLess(float((ref - got).abs().max()), 1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
