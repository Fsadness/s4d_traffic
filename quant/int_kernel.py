"""Phase B B0/B1：S4D 单层递推 CUDA kernel 的 ctypes 封装。

B0 = fp32 persistent（nofake/fake），B1 = int8 persistent；同一骨架。
编译：bash quant/build_int_kernel.sh（或直接 nvcc，见脚本）。
"""

import ctypes
import os

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_SO = os.environ.get("S4D_INT_KERNEL_SO", os.path.join(_HERE, "_int_kernel.so"))
_LIB = None


def _lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    if not os.path.isfile(_SO):
        raise RuntimeError(
            f"未找到 {_SO}；请先编译：bash quant/build_int_kernel.sh"
        )
    lib = ctypes.CDLL(_SO)
    P = ctypes.c_void_p
    I = ctypes.c_int
    F = ctypes.c_float
    lib.s4d_launch_fp32.argtypes = [
        I, I, I, I, I,
        P, P, P, P, P, P, P, P, P, P, P, P, F, P,
    ]
    lib.s4d_launch_fp32.restype = I
    lib.s4d_launch_int8.argtypes = [
        I, I, I, I, I,
        P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P,
    ]
    lib.s4d_launch_int8.restype = I
    _LIB = lib
    return lib


def _ptr(t):
    return ctypes.c_void_p(t.data_ptr())


def _f32(x):
    return x.detach().contiguous().float()


def _i8(x):
    return x.detach().contiguous().to(torch.int8)


def _i32(x):
    return x.detach().contiguous().to(torch.int32)


def _stream(stream):
    if stream is None:
        stream = torch.cuda.current_stream().cuda_stream
    return ctypes.c_void_p(int(stream))


def fp32_layer(u, ar, ai, br, bi, cr, ci, fake=False,
               sx=None, zx=None, qmin=None, qmax=None, clip=50.0,
               stream=None):
    """一层 fp32 递推；u: (B,H,L)；权重 (H,NH)；返回 y: (B,H,L)。"""
    u = _f32(u)
    B, H, L = u.shape
    NH = ar.shape[1]
    out = torch.empty(B, H, L, dtype=torch.float32, device=u.device)
    if fake:
        sx = _f32(sx).reshape(-1)
        zx = _i32(zx).reshape(-1)
        qmin = _i32(qmin).reshape(-1)
        qmax = _i32(qmax).reshape(-1)
    else:
        sx = torch.ones(H, dtype=torch.float32, device=u.device)
        zx = torch.zeros(H, dtype=torch.int32, device=u.device)
        qmin = torch.zeros(H, dtype=torch.int32, device=u.device)
        qmax = torch.zeros(H, dtype=torch.int32, device=u.device)
    err = _lib().s4d_launch_fp32(
        B, H, NH, L, 1 if fake else 0,
        _ptr(u), _ptr(_f32(ar)), _ptr(_f32(ai)), _ptr(_f32(br)),
        _ptr(_f32(bi)), _ptr(_f32(cr)), _ptr(_f32(ci)),
        _ptr(sx), _ptr(zx), _ptr(qmin), _ptr(qmax),
        _ptr(out), float(clip), _stream(stream),
    )
    if err:
        raise RuntimeError(f"cuda error {err}")
    return out


def int8_layer(u_code, ar, ai, br, bi, cr, ci,
               za, zb, zc, zh, zu, MA, MB, qmin, qmax, sy, F,
               stream=None):
    """一层 int8 递推；u_code: (B,H,L) int8；返回 y: (B,H,L) float。"""
    u_code = _i8(u_code)
    B, H, L = u_code.shape
    NH = ar.shape[1]
    out = torch.empty(B, H, L, dtype=torch.float32, device=u_code.device)

    def _i(x):
        return _i32(x).reshape(-1)

    def _f(x):
        return _f32(x).reshape(-1)

    err = _lib().s4d_launch_int8(
        B, H, NH, L, int(F),
        _ptr(u_code),
        _ptr(_i8(ar)), _ptr(_i8(ai)), _ptr(_i8(br)),
        _ptr(_i8(bi)), _ptr(_i8(cr)), _ptr(_i8(ci)),
        _ptr(_i(za)), _ptr(_i(zb)), _ptr(_i(zc)),
        _ptr(_i(zh)), _ptr(_i(zu)),
        _ptr(_i(MA)), _ptr(_i(MB)),
        _ptr(_i(qmin)), _ptr(_i(qmax)),
        _ptr(_f(sy)), _ptr(out), _stream(stream),
    )
    if err:
        raise RuntimeError(f"cuda error {err}")
    return out
