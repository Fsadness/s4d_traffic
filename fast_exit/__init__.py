"""fast_exit：batch=1 折叠模型 + CUDA Graph。"""

from fast_exit.convert import convert_fast_model
from fast_exit.batch_bench import bench_batch_graph
from fast_exit.batch_graph import BatchGraphModel
from fast_exit.bucket import FastBucketExitModel
from fast_exit.model import FastS4DExitModel, load_fast_exit_model
from fast_exit.parity import parity_random, parity_split
from fast_exit.bench import bench_fast
from fast_exit.quant_bench import bench_quant_fast
from fast_exit.quant_convert import convert_quant_fast_model, load_quant_fast_model
from fast_exit.quant_parity import (
    parity_random as quant_parity_random,
    parity_split as quant_parity_split,
)

__all__ = [
    "convert_fast_model",
    "FastS4DExitModel",
    "load_fast_exit_model",
    "parity_random",
    "parity_split",
    "bench_fast",
    "BatchGraphModel",
    "FastBucketExitModel",
    "bench_batch_graph",
    "convert_quant_fast_model",
    "load_quant_fast_model",
    "quant_parity_random",
    "quant_parity_split",
    "bench_quant_fast",
]
