"""fast_exit：batch=1 折叠模型 + CUDA Graph。"""

from fast_exit.convert import convert_fast_model
from fast_exit.model import FastS4DExitModel, load_fast_exit_model
from fast_exit.parity import parity_random, parity_split
from fast_exit.bench import bench_fast

__all__ = [
    "convert_fast_model",
    "FastS4DExitModel",
    "load_fast_exit_model",
    "parity_random",
    "parity_split",
    "bench_fast",
]
