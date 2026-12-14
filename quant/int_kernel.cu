// int_kernel.cu — Phase B B0/B1: S4D 单层递推的持久化/融合 kernel
//
// 同一骨架（warp-per-(batch, head)，lane-per-state；状态寄存器常驻；
// C 读出用 warp shuffle）实现三种数据通路：
//   FP_NOFAKE : fp32 状态/权重，clip ±50，不做状态伪量化
//   FP_FAKE   : fp32 状态/权重 + 每步 fake-quant 状态（round/clamp/dequant）
//   INT8      : int8 码状态/权重 + int32 累加 + QF requant + 饱和
//
// 一个 kernel 处理一层、全序列 L；层间的 D/激活/Conv1x1/GLU/LN 仍由 PyTorch
// 执行（B0/B1 是 kernel 级对比；整网接入属于 B2）。
// 编译：nvcc -O3 -shared -Xcompiler -fPIC -arch=sm_86 quant/int_kernel.cu -o quant/_int_kernel.so

#include <cuda_runtime.h>
#include <cstdint>

#define CUDA_OK 0

__device__ __forceinline__ float clipf(float x, float c) {
  return fminf(fmaxf(x, -c), c);
}

// ---------------------------------------------------------------------------
// FP32 kernel（nofake / fake）
// ---------------------------------------------------------------------------
template <int FAKE>
__global__ void layer_fp_kernel(
    const float* __restrict__ u,          // (B,H,L)
    const float* __restrict__ ar, const float* __restrict__ ai,
    const float* __restrict__ br, const float* __restrict__ bi,
    const float* __restrict__ cr, const float* __restrict__ ci,
    const float* __restrict__ sx,         // per-head state scale (fake only)
    const int* __restrict__ zx,           // per-head state zero point
    const int* __restrict__ qmin, const int* __restrict__ qmax,
    float* __restrict__ out,              // (B,H,L)
    int B, int H, int NH, int L, float clip) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (warp >= B * H) return;
  int b = warp / H;
  int h = warp % H;
  int n = lane;
  bool valid = (n < NH);

  float arf = 0.f, aif = 0.f, brf = 0.f, bif = 0.f, crf = 0.f, cif = 0.f;
  if (valid) {
    int idx = h * NH + n;
    arf = ar[idx]; aif = ai[idx];
    brf = br[idx]; bif = bi[idx];
    crf = cr[idx]; cif = ci[idx];
  }
  float sxh = FAKE ? sx[h] : 1.f;
  int zxh = FAKE ? zx[h] : 0;
  int qmn = FAKE ? qmin[h] : 0;
  int qmx = FAKE ? qmax[h] : 0;
  float inv_sx = FAKE ? 1.f / sxh : 0.f;

  float xr = 0.f, xi = 0.f;
  const long base = (long)(b * H + h) * L;
  for (int t = 0; t < L; ++t) {
    float uf = u[base + t];
    float tr = arf * xr - aif * xi + brf * uf;
    float ti = arf * xi + aif * xr + bif * uf;
    tr = clipf(tr, clip);
    ti = clipf(ti, clip);
    if (FAKE) {
      int qr = (int)rintf(tr * inv_sx) + zxh;
      int qi = (int)rintf(ti * inv_sx) + zxh;
      qr = max(qmn, min(qmx, qr));
      qi = max(qmn, min(qmx, qi));
      xr = (float)(qr - zxh) * sxh;
      xi = (float)(qi - zxh) * sxh;
    } else {
      xr = tr;
      xi = ti;
    }
    float yv = valid ? (crf * xr - cif * xi) : 0.f;
    for (int off = 16; off > 0; off >>= 1)
      yv += __shfl_down_sync(0xffffffffu, yv, off);
    if (lane == 0) out[base + t] = 2.f * yv;
  }
}

// ---------------------------------------------------------------------------
// INT8 kernel（与 FP 同骨架）
// ---------------------------------------------------------------------------
__global__ void layer_int8_kernel(
    const int8_t* __restrict__ ucode,     // (B,H,L) raw codes
    const int8_t* __restrict__ ar, const int8_t* __restrict__ ai,
    const int8_t* __restrict__ br, const int8_t* __restrict__ bi,
    const int8_t* __restrict__ cr, const int8_t* __restrict__ ci,
    const int* __restrict__ za, const int* __restrict__ zb, const int* __restrict__ zc,
    const int* __restrict__ zh, const int* __restrict__ zu,
    const int* __restrict__ MA, const int* __restrict__ MB,
    const int* __restrict__ qmin, const int* __restrict__ qmax,
    const float* __restrict__ sy,         // per-head 2*s_c*s_h
    float* __restrict__ out,              // (B,H,L)
    int B, int H, int NH, int L, int F) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (warp >= B * H) return;
  int b = warp / H;
  int h = warp % H;
  int n = lane;
  bool valid = (n < NH);

  int ar_c = 0, ai_c = 0, br_c = 0, bi_c = 0, cr_c = 0, ci_c = 0;
  if (valid) {
    int idx = h * NH + n;
    ar_c = (int)ar[idx] - za[h];
    ai_c = (int)ai[idx] - za[h];
    br_c = (int)br[idx] - zb[h];
    bi_c = (int)bi[idx] - zb[h];
    cr_c = (int)cr[idx] - zc[h];
    ci_c = (int)ci[idx] - zc[h];
  }
  const int zhh = zh[h];
  const int zuh = zu[h];
  const int mah = MA[h];
  const int mbh = MB[h];
  const int qmn = qmin[h];
  const int qmx = qmax[h];
  const int half = 1 << (F - 1);

  int hr = 0, hi = 0;                     // centered state codes
  const long base = (long)(b * H + h) * L;
  for (int t = 0; t < L; ++t) {
    int uc = (int)ucode[base + t] - zuh;
    int xar = ar_c * hr - ai_c * hi;
    int xai = ar_c * hi + ai_c * hr;
    int xbr = br_c * uc;
    int xbi = bi_c * uc;
    int numr = mah * xar + mbh * xbr;
    int numi = mah * xai + mbh * xbi;
    int qr = (numr + half) >> F;
    int qi = (numi + half) >> F;
    qr = max(qmn, min(qmx, qr + zhh));
    qi = max(qmn, min(qmx, qi + zhh));
    hr = qr - zhh;
    hi = qi - zhh;
    int yv = valid ? (cr_c * hr - ci_c * hi) : 0;
    for (int off = 16; off > 0; off >>= 1)
      yv += __shfl_down_sync(0xffffffffu, yv, off);
    if (lane == 0) out[base + t] = (float)yv * sy[h];
  }
}

// 优化版：把 per-head 乘子/零点折叠进权重（ae=MA*(a-za), be=MB*(b-zb),
// bb=-be*zu, cc=c-zc），循环内只需 3 次 IMAD 做状态更新 + 2 次做读出。
__global__ void layer_int8_opt_kernel(
    const int8_t* __restrict__ ucode,     // (B,H,L) raw codes
    const int* __restrict__ aer, const int* __restrict__ aei,
    const int* __restrict__ ber, const int* __restrict__ bei,
    const int* __restrict__ bbr, const int* __restrict__ bbi,
    const int* __restrict__ ccr, const int* __restrict__ cci,
    const int* __restrict__ zh, const int* __restrict__ qmin,
    const int* __restrict__ qmax, const int* __restrict__ clip,
    const float* __restrict__ sy,
    float* __restrict__ out,
    int B, int H, int NH, int L, int F) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (warp >= B * H) return;
  int b = warp / H;
  int h = warp % H;
  int n = lane;
  bool valid = (n < NH);
  int ar_e = 0, ai_e = 0, br_e = 0, bi_e = 0;
  int bb_r = 0, bb_i = 0, c_r = 0, c_i = 0;
  if (valid) {
    int idx = h * NH + n;
    ar_e = aer[idx]; ai_e = aei[idx];
    br_e = ber[idx]; bi_e = bei[idx];
    bb_r = bbr[idx]; bb_i = bbi[idx];
    c_r = ccr[idx]; c_i = cci[idx];
  }
  const int zhh = zh[h];
  const int qmn = qmin[h];
  const int qmx = qmax[h];
  const int clh = clip[h];
  const int half = 1 << (F - 1);
  int hr = 0, hi = 0;
  const long base = (long)(b * H + h) * L;
  for (int t = 0; t < L; ++t) {
    int uc = (int)ucode[base + t];
    int numr = ar_e * hr - ai_e * hi + br_e * uc + bb_r;
    int numi = ar_e * hi + ai_e * hr + bi_e * uc + bb_i;
    if (clh > 0) {
      numr = max(-clh, min(clh, numr));
      numi = max(-clh, min(clh, numi));
    }
    int qr = (numr + half) >> F;
    int qi = (numi + half) >> F;
    qr = max(qmn, min(qmx, qr + zhh));
    qi = max(qmn, min(qmx, qi + zhh));
    hr = qr - zhh;
    hi = qi - zhh;
    int yv = valid ? (c_r * hr - c_i * hi) : 0;
    for (int off = 16; off > 0; off >>= 1)
      yv += __shfl_down_sync(0xffffffffu, yv, off);
    if (lane == 0) out[base + t] = (float)yv * sy[h];
  }
}

// ---------------------------------------------------------------------------
// C ABI launchers（供 ctypes 调用；stream 传 cudaStream_t 指针）
// ---------------------------------------------------------------------------
extern "C" int s4d_launch_fp32(
    int B, int H, int NH, int L, int fake,
    const float* u,
    const float* ar, const float* ai,
    const float* br, const float* bi,
    const float* cr, const float* ci,
    const float* sx, const int* zx,
    const int* qmin, const int* qmax,
    float* out, float clip, void* stream) {
  if (NH > 32) return 1;
  int warps = B * H;
  int threads = 128;
  int blocks = (warps * 32 + threads - 1) / threads;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  if (fake)
    layer_fp_kernel<1><<<blocks, threads, 0, st>>>(
        u, ar, ai, br, bi, cr, ci, sx, zx, qmin, qmax, out, B, H, NH, L, clip);
  else
    layer_fp_kernel<0><<<blocks, threads, 0, st>>>(
        u, ar, ai, br, bi, cr, ci, sx, zx, qmin, qmax, out, B, H, NH, L, clip);
  return (int)cudaGetLastError();
}

extern "C" int s4d_launch_int8(
    int B, int H, int NH, int L, int F,
    const int8_t* ucode,
    const int8_t* ar, const int8_t* ai,
    const int8_t* br, const int8_t* bi,
    const int8_t* cr, const int8_t* ci,
    const int* za, const int* zb, const int* zc,
    const int* zh, const int* zu,
    const int* MA, const int* MB,
    const int* qmin, const int* qmax,
    const float* sy, float* out, void* stream) {
  if (NH > 32) return 1;
  int warps = B * H;
  int threads = 128;
  int blocks = (warps * 32 + threads - 1) / threads;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  layer_int8_kernel<<<blocks, threads, 0, st>>>(
      ucode, ar, ai, br, bi, cr, ci, za, zb, zc, zh, zu, MA, MB,
      qmin, qmax, sy, out, B, H, NH, L, F);
  return (int)cudaGetLastError();
}

extern "C" int s4d_launch_int8_opt(
    int B, int H, int NH, int L, int F,
    const int8_t* ucode,
    const int* aer, const int* aei,
    const int* ber, const int* bei,
    const int* bbr, const int* bbi,
    const int* ccr, const int* cci,
    const int* zh, const int* qmin, const int* qmax,
    const int* clip, const float* sy, float* out, void* stream) {
  if (NH > 32) return 1;
  int warps = B * H;
  int threads = 128;
  int blocks = (warps * 32 + threads - 1) / threads;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  layer_int8_opt_kernel<<<blocks, threads, 0, st>>>(
      ucode, aer, aei, ber, bei, bbr, bbi, ccr, cci,
      zh, qmin, qmax, clip, sy, out, B, H, NH, L, F);
  return (int)cudaGetLastError();
}

// ===========================================================================
// B3：chunked kernel（状态输入/输出；支持按 chunk 早退）
// ===========================================================================
template <int FAKE>
__global__ void layer_fp_chunk_kernel(
    const float* __restrict__ u,          // (B,H,T)
    const float* __restrict__ ar, const float* __restrict__ ai,
    const float* __restrict__ br, const float* __restrict__ bi,
    const float* __restrict__ cr, const float* __restrict__ ci,
    const float* __restrict__ sx,
    const int* __restrict__ zx,
    const int* __restrict__ qmin, const int* __restrict__ qmax,
    float* __restrict__ out,              // (B,H,T)
    const float* __restrict__ st_in_r, const float* __restrict__ st_in_i,
    float* __restrict__ st_out_r, float* __restrict__ st_out_i,
    int B, int H, int NH, int T, float clip) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (warp >= B * H) return;
  int b = warp / H;
  int h = warp % H;
  int n = lane;
  bool valid = (n < NH);
  int idx = h * NH + n;
  float arf = 0.f, aif = 0.f, brf = 0.f, bif = 0.f, crf = 0.f, cif = 0.f;
  if (valid) {
    arf = ar[idx]; aif = ai[idx];
    brf = br[idx]; bif = bi[idx];
    crf = cr[idx]; cif = ci[idx];
  }
  float sxh = FAKE ? sx[h] : 1.f;
  int zxh = FAKE ? zx[h] : 0;
  int qmn = FAKE ? qmin[h] : 0;
  int qmx = FAKE ? qmax[h] : 0;
  float inv_sx = FAKE ? 1.f / sxh : 0.f;
  const long sidx = (long)(b * H + h) * NH + n;
  float xr = st_in_r ? st_in_r[sidx] : 0.f;
  float xi = st_in_i ? st_in_i[sidx] : 0.f;
  const long base = (long)(b * H + h) * T;
  for (int t = 0; t < T; ++t) {
    float uf = u[base + t];
    float tr = arf * xr - aif * xi + brf * uf;
    float ti = arf * xi + aif * xr + bif * uf;
    tr = clipf(tr, clip);
    ti = clipf(ti, clip);
    if (FAKE) {
      int qr = (int)rintf(tr * inv_sx) + zxh;
      int qi = (int)rintf(ti * inv_sx) + zxh;
      qr = max(qmn, min(qmx, qr));
      qi = max(qmn, min(qmx, qi));
      xr = (float)(qr - zxh) * sxh;
      xi = (float)(qi - zxh) * sxh;
    } else {
      xr = tr;
      xi = ti;
    }
    float yv = valid ? (crf * xr - cif * xi) : 0.f;
    for (int off = 16; off > 0; off >>= 1)
      yv += __shfl_down_sync(0xffffffffu, yv, off);
    if (lane == 0) out[base + t] = 2.f * yv;
  }
  if (st_out_r && valid) {
    st_out_r[sidx] = xr;
    st_out_i[sidx] = xi;
  }
}

__global__ void layer_int8_opt_chunk_kernel(
    const int8_t* __restrict__ ucode,     // (B,H,T) raw codes
    const int* __restrict__ aer, const int* __restrict__ aei,
    const int* __restrict__ ber, const int* __restrict__ bei,
    const int* __restrict__ bbr, const int* __restrict__ bbi,
    const int* __restrict__ ccr, const int* __restrict__ cci,
    const int* __restrict__ zh, const int* __restrict__ qmin,
    const int* __restrict__ qmax, const int* __restrict__ clip,
    const float* __restrict__ sy,
    float* __restrict__ out,              // (B,H,T)
    const short* __restrict__ st_in_r, const short* __restrict__ st_in_i,
    short* __restrict__ st_out_r, short* __restrict__ st_out_i,
    int B, int H, int NH, int T, int F) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (warp >= B * H) return;
  int b = warp / H;
  int h = warp % H;
  int n = lane;
  bool valid = (n < NH);
  int ar_e = 0, ai_e = 0, br_e = 0, bi_e = 0;
  int bb_r = 0, bb_i = 0, c_r = 0, c_i = 0;
  if (valid) {
    int idx = h * NH + n;
    ar_e = aer[idx]; ai_e = aei[idx];
    br_e = ber[idx]; bi_e = bei[idx];
    bb_r = bbr[idx]; bb_i = bbi[idx];
    c_r = ccr[idx]; c_i = cci[idx];
  }
  const int zhh = zh[h];
  const int qmn = qmin[h];
  const int qmx = qmax[h];
  const int clh = clip[h];
  const int half = 1 << (F - 1);
  const long sidx = (long)(b * H + h) * NH + n;
  int hr = st_in_r ? (int)st_in_r[sidx] : 0;
  int hi = st_in_i ? (int)st_in_i[sidx] : 0;
  const long base = (long)(b * H + h) * T;
  for (int t = 0; t < T; ++t) {
    int uc = (int)ucode[base + t];
    int numr = ar_e * hr - ai_e * hi + br_e * uc + bb_r;
    int numi = ar_e * hi + ai_e * hr + bi_e * uc + bb_i;
    if (clh > 0) {
      numr = max(-clh, min(clh, numr));
      numi = max(-clh, min(clh, numi));
    }
    int qr = (numr + half) >> F;
    int qi = (numi + half) >> F;
    qr = max(qmn, min(qmx, qr + zhh));
    qi = max(qmn, min(qmx, qi + zhh));
    hr = qr - zhh;
    hi = qi - zhh;
    int yv = valid ? (c_r * hr - c_i * hi) : 0;
    for (int off = 16; off > 0; off >>= 1)
      yv += __shfl_down_sync(0xffffffffu, yv, off);
    if (lane == 0) out[base + t] = (float)yv * sy[h];
  }
  if (st_out_r && valid) {
    st_out_r[sidx] = (short)hr;
    st_out_i[sidx] = (short)hi;
  }
}

extern "C" int s4d_launch_fp32_chunk(
    int B, int H, int NH, int T, int fake,
    const float* u,
    const float* ar, const float* ai,
    const float* br, const float* bi,
    const float* cr, const float* ci,
    const float* sx, const int* zx,
    const int* qmin, const int* qmax,
    float* out,
    const float* st_in_r, const float* st_in_i,
    float* st_out_r, float* st_out_i,
    float clip, void* stream) {
  if (NH > 32) return 1;
  int warps = B * H;
  int threads = 128;
  int blocks = (warps * 32 + threads - 1) / threads;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  if (fake)
    layer_fp_chunk_kernel<1><<<blocks, threads, 0, st>>>(
        u, ar, ai, br, bi, cr, ci, sx, zx, qmin, qmax, out,
        st_in_r, st_in_i, st_out_r, st_out_i, B, H, NH, T, clip);
  else
    layer_fp_chunk_kernel<0><<<blocks, threads, 0, st>>>(
        u, ar, ai, br, bi, cr, ci, sx, zx, qmin, qmax, out,
        st_in_r, st_in_i, st_out_r, st_out_i, B, H, NH, T, clip);
  return (int)cudaGetLastError();
}

extern "C" int s4d_launch_int8_opt_chunk(
    int B, int H, int NH, int T, int F,
    const int8_t* ucode,
    const int* aer, const int* aei,
    const int* ber, const int* bei,
    const int* bbr, const int* bbi,
    const int* ccr, const int* cci,
    const int* zh, const int* qmin, const int* qmax,
    const int* clip, const float* sy,
    float* out,
    const short* st_in_r, const short* st_in_i,
    short* st_out_r, short* st_out_i,
    void* stream) {
  if (NH > 32) return 1;
  int warps = B * H;
  int threads = 128;
  int blocks = (warps * 32 + threads - 1) / threads;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  layer_int8_opt_chunk_kernel<<<blocks, threads, 0, st>>>(
      ucode, aer, aei, ber, bei, bbr, bbi, ccr, cci, zh, qmin, qmax,
      clip, sy, out, st_in_r, st_in_i, st_out_r, st_out_i, B, H, NH, T, F);
  return (int)cudaGetLastError();
}
