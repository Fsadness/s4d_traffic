"""Phase B B0/B1：S4D 单层递推 CUDA kernel 的 ctypes 封装。

B0 = quant-fp32-state（nofake）/ quant-fake（fake），B1 = quant-true；同一骨架。
内部 kernel 仍以 fp32/int8 命名；文档统一路径名见 README。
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
    lib.s4d_launch_int8_opt.argtypes = [
        I, I, I, I, I,
        P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P,
    ]
    lib.s4d_launch_int8_opt.restype = I
    lib.s4d_launch_fp32_chunk.argtypes = [
        I, I, I, I, I,
        P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P,
        F, P,
    ]
    lib.s4d_launch_fp32_chunk.restype = I
    lib.s4d_launch_int8_opt_chunk.argtypes = [
        I, I, I, I, I,
        P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P,
    ]
    lib.s4d_launch_int8_opt_chunk.restype = I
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
    # 保持转换后临时张量的引用，避免 ctypes 传参期间被释放
    ar_t, ai_t = _f32(ar), _f32(ai)
    br_t, bi_t = _f32(br), _f32(bi)
    cr_t, ci_t = _f32(cr), _f32(ci)
    err = _lib().s4d_launch_fp32(
        B, H, NH, L, 1 if fake else 0,
        _ptr(u), _ptr(ar_t), _ptr(ai_t), _ptr(br_t),
        _ptr(bi_t), _ptr(cr_t), _ptr(ci_t),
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

    # 保持所有转换后张量存活到 launch 返回
    u_t = _i8(u_code)
    ar_t, ai_t = _i8(ar), _i8(ai)
    br_t, bi_t = _i8(br), _i8(bi)
    cr_t, ci_t = _i8(cr), _i8(ci)
    za_t, zb_t, zc_t = _i(za), _i(zb), _i(zc)
    zh_t, zu_t = _i(zh), _i(zu)
    ma_t, mb_t = _i(MA), _i(MB)
    qmn_t, qmx_t = _i(qmin), _i(qmax)
    sy_t = _f(sy)
    err = _lib().s4d_launch_int8(
        B, H, NH, L, int(F),
        _ptr(u_t),
        _ptr(ar_t), _ptr(ai_t), _ptr(br_t),
        _ptr(bi_t), _ptr(cr_t), _ptr(ci_t),
        _ptr(za_t), _ptr(zb_t), _ptr(zc_t),
        _ptr(zh_t), _ptr(zu_t),
        _ptr(ma_t), _ptr(mb_t),
        _ptr(qmn_t), _ptr(qmx_t),
        _ptr(sy_t), _ptr(out), _stream(stream),
    )
    if err:
        raise RuntimeError(f"cuda error {err}")
    return out


def int8_layer_opt(u_code, aer, aei, ber, bei, bbr, bbi, ccr, cci,
                   zh, qmin, qmax, sy, F, clip=None, stream=None):
    """优化版 int8 递推：有效权重/零点已折叠（见 int_kernel.cu）。"""
    u_code = _i8(u_code)
    B, H, L = u_code.shape
    NH = aer.shape[1]
    out = torch.empty(B, H, L, dtype=torch.float32, device=u_code.device)
    keep = []

    def i32(x):
        t = _i32(x).reshape(-1)
        keep.append(t)
        return t

    def p32(x):
        t = _i32(x).reshape(-1)
        keep.append(t)
        return _ptr(t)

    u_t = _i8(u_code)
    keep.append(u_t)
    zh_t, qmn_t, qmx_t = i32(zh), i32(qmin), i32(qmax)
    if clip is None:
        clip_t = torch.zeros(H, dtype=torch.int32, device=u_code.device)
        keep.append(clip_t)
    else:
        clip_t = i32(clip)
    sy_t = _f32(sy).reshape(-1); keep.append(sy_t)
    err = _lib().s4d_launch_int8_opt(
        B, H, NH, L, int(F),
        _ptr(u_t),
        p32(aer), p32(aei), p32(ber), p32(bei),
        p32(bbr), p32(bbi), p32(ccr), p32(cci),
        _ptr(zh_t), _ptr(qmn_t), _ptr(qmx_t),
        _ptr(clip_t),
        _ptr(sy_t), _ptr(out), _stream(stream),
    )
    if err:
        raise RuntimeError(f"cuda error {err}")
    return out


def fp32_layer_chunk(u, ar, ai, br, bi, cr, ci, fake=False,
                     sx=None, zx=None, qmin=None, qmax=None, clip=50.0,
                     state_in=None, state_out=None, stream=None):
    """一层 fp32 chunk 递推；返回 (y [B,H,T], state_out=(r,i) float [B,H,NH])。"""
    u = _f32(u)
    B, H, T = u.shape
    NH = ar.shape[1]
    out = torch.empty(B, H, T, dtype=torch.float32, device=u.device)
    keep = [_f32(ar), _f32(ai), _f32(br), _f32(bi), _f32(cr), _f32(ci)]
    if fake:
        keep += [_f32(sx).reshape(-1), _i32(zx).reshape(-1),
                 _i32(qmin).reshape(-1), _i32(qmax).reshape(-1)]
        sx_t, zx_t, qmn_t, qmx_t = keep[-4:]
    else:
        sx_t = torch.ones(H, dtype=torch.float32, device=u.device); keep.append(sx_t)
        zx_t = torch.zeros(H, dtype=torch.int32, device=u.device); keep.append(zx_t)
        qmn_t = torch.zeros(H, dtype=torch.int32, device=u.device); keep.append(qmn_t)
        qmx_t = torch.zeros(H, dtype=torch.int32, device=u.device); keep.append(qmx_t)
    if state_out is None:
        so_r = torch.zeros(B, H, NH, dtype=torch.float32, device=u.device)
        so_i = torch.zeros_like(so_r)
    else:
        so_r, so_i = state_out[0].contiguous().float(), state_out[1].contiguous().float()
        keep += [so_r, so_i]
    keep += [so_r, so_i]
    if state_in is None:
        si_r = si_i = None
        p_si_r = p_si_i = ctypes.c_void_p(0)
    else:
        si_r, si_i = state_in
        si_r = si_r.contiguous().float(); si_i = si_i.contiguous().float()
        keep += [si_r, si_i]
        p_si_r, p_si_i = _ptr(si_r), _ptr(si_i)
    err = _lib().s4d_launch_fp32_chunk(
        B, H, NH, T, 1 if fake else 0, _ptr(u),
        _ptr(keep[0]), _ptr(keep[1]), _ptr(keep[2]),
        _ptr(keep[3]), _ptr(keep[4]), _ptr(keep[5]),
        _ptr(sx_t), _ptr(zx_t), _ptr(qmn_t), _ptr(qmx_t),
        _ptr(out), p_si_r, p_si_i, _ptr(so_r), _ptr(so_i),
        float(clip), _stream(stream),
    )
    if err:
        raise RuntimeError(f"cuda error {err}")
    return out, (so_r, so_i)


def int8_layer_opt_chunk(u_code, aer, aei, ber, bei, bbr, bbi, ccr, cci,
                         zh, qmin, qmax, sy, F, clip=None,
                         state_in=None, state_out=None, stream=None):
    """一层 int8 chunk 递推；state 为 centered int16 (r,i) [B,H,NH]。"""
    u_t = _i8(u_code)
    B, H, T = u_t.shape
    NH = aer.shape[1]
    out = torch.empty(B, H, T, dtype=torch.float32, device=u_t.device)
    keep = [u_t]

    def p32(x):
        t = _i32(x).reshape(-1); keep.append(t); return _ptr(t)

    zh_t, qmn_t, qmx_t = _i32(zh).reshape(-1), _i32(qmin).reshape(-1), _i32(qmax).reshape(-1)
    keep += [zh_t, qmn_t, qmx_t]
    clip_t = torch.zeros(H, dtype=torch.int32, device=u_t.device) if clip is None else _i32(clip).reshape(-1)
    keep.append(clip_t)
    sy_t = _f32(sy).reshape(-1); keep.append(sy_t)
    if state_out is None:
        so_r = torch.zeros(B, H, NH, dtype=torch.int16, device=u_t.device)
        so_i = torch.zeros_like(so_r)
    else:
        so_r, so_i = state_out[0].contiguous().to(torch.int16), state_out[1].contiguous().to(torch.int16)
        keep += [so_r, so_i]
    keep += [so_r, so_i]
    if state_in is None:
        p_si_r = p_si_i = ctypes.c_void_p(0)
    else:
        si_r, si_i = state_in
        si_r = si_r.contiguous().to(torch.int16); si_i = si_i.contiguous().to(torch.int16)
        keep += [si_r, si_i]
        p_si_r, p_si_i = _ptr(si_r), _ptr(si_i)
    err = _lib().s4d_launch_int8_opt_chunk(
        B, H, NH, T, int(F), _ptr(u_t),
        p32(aer), p32(aei), p32(ber), p32(bei),
        p32(bbr), p32(bbi), p32(ccr), p32(cci),
        _ptr(zh_t), _ptr(qmn_t), _ptr(qmx_t), _ptr(clip_t), _ptr(sy_t),
        _ptr(out), p_si_r, p_si_i, _ptr(so_r), _ptr(so_i), _stream(stream),
    )
    if err:
        raise RuntimeError(f"cuda error {err}")
    return out, (so_r, so_i)
