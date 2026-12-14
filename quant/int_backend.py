"""B2：把 B0/B1 kernel 接入整模型 forward（层尾仍 PyTorch）。

用法：
    from quant.int_backend import CudaRecurrenceBackend
    backend = CudaRecurrenceBackend(model, mode="int8", clip=None)  # clip=None -> cfg.state_clip
    logits = backend.forward_logits(x)   # 与 model(x) 对齐的整段 logits
"""

import math

import torch

from early_exit.config import policy_from_params
from quant.int_kernel import (
    fp32_layer, fp32_layer_chunk, int8_layer_opt, int8_layer_opt_chunk,
)

# 量化路径的统一命名（文档/时延表）；内部 mode 保持短名。
QUANT_PATH_NAMES = {
    "int8": "quant-true",
    "fp32_fake": "quant-fake",
    "fp32_state": "quant-fp32-state",
}
LEGACY_MODE_ALIASES = {"fp32": "fp32_state"}


def mode_path_name(mode):
    """内部 mode -> 统一路径名（兼容旧的 fp32 别名）。"""
    canonical = LEGACY_MODE_ALIASES.get(mode, mode)
    return QUANT_PATH_NAMES.get(canonical, canonical)


def layer_params(kernel, F):
    """导出一层的 FP dequant 权重 + int8 折叠权重（与 int_kernel_eval 同口径）。"""
    A, B, C = kernel._discrete_params()
    A_q, B_q, C_q = kernel.quantized_params()

    def _f(x):
        return x.detach().float().reshape(-1)

    def _i(x):
        return x.detach().to(torch.int64).reshape(-1)

    ar, ai = kernel.q_a.codes_complex(A)
    br, bi = kernel.q_b.codes_complex(B)
    cr, ci = kernel.q_c.codes_complex(C)
    s_a, z_a = _f(kernel.q_a.scale), _i(kernel.q_a.zero_point)
    s_b, z_b = _f(kernel.q_b.scale), _i(kernel.q_b.zero_point)
    s_c, z_c = _f(kernel.q_c.scale), _i(kernel.q_c.zero_point)
    s_h, z_h = _f(kernel.q_state.scale), _i(kernel.q_state.zero_point)
    s_u, z_u = _f(kernel.input_quantizer.scale), _i(kernel.input_quantizer.zero_point)
    twoF = 1 << F
    ma = torch.round(s_a * twoF).to(torch.int64)
    mb = torch.round(s_b * s_u / s_h * twoF).to(torch.int64)
    sy = 2.0 * s_c * s_h

    ar_c = ar.to(torch.int64) - z_a[:, None]
    ai_c = ai.to(torch.int64) - z_a[:, None]
    br_c = br.to(torch.int64) - z_b[:, None]
    bi_c = bi.to(torch.int64) - z_b[:, None]
    cr_c = cr.to(torch.int64) - z_c[:, None]
    ci_c = ci.to(torch.int64) - z_c[:, None]
    return {
        "arf": A_q.real.contiguous(), "aif": A_q.imag.contiguous(),
        "brf": B_q.real.contiguous(), "bif": B_q.imag.contiguous(),
        "crf": C_q.real.contiguous(), "cif": C_q.imag.contiguous(),
        "ar": ar.contiguous(), "ai": ai.contiguous(),
        "br": br.contiguous(), "bi": bi.contiguous(),
        "cr": cr.contiguous(), "ci": ci.contiguous(),
        "za": z_a, "zb": z_b, "zc": z_c, "zh": z_h, "zu": z_u,
        "MA": ma, "MB": mb,
        "qmin": torch.full_like(ma, kernel.q_state.qmin),
        "qmax": torch.full_like(ma, kernel.q_state.qmax),
        "sy": sy, "sx": s_h, "zx": z_h,
        "aer": (ma[:, None] * ar_c).to(torch.int32),
        "aei": (ma[:, None] * ai_c).to(torch.int32),
        "ber": (mb[:, None] * br_c).to(torch.int32),
        "bei": (mb[:, None] * bi_c).to(torch.int32),
        "bbr": (-(mb[:, None] * br_c) * z_u[:, None]).to(torch.int32),
        "bbi": (-(mb[:, None] * bi_c) * z_u[:, None]).to(torch.int32),
        "ccr": cr_c.to(torch.int32),
        "cci": ci_c.to(torch.int32),
    }


def safe_fixed_bits(kernel, p):
    """int32 不溢出的最大 F（cap 22）；与 int_kernel_eval 同口径。"""
    qmin, qmax = kernel.q_state.qmin, kernel.q_state.qmax
    zh = p["zh"]
    hcmax = int(torch.maximum((qmin - zh).abs(), (qmax - zh).abs()).max())
    acmax = max(abs(int((p["ar"] - p["za"][:, None]).abs().max())),
                abs(int((p["ai"] - p["za"][:, None]).abs().max())))
    bcmax = max(abs(int((p["br"] - p["zb"][:, None]).abs().max())),
                abs(int((p["bi"] - p["zb"][:, None]).abs().max())))
    ucmax = int(torch.maximum(
        (kernel.input_quantizer.qmin - p["zu"]).abs(),
        (kernel.input_quantizer.qmax - p["zu"]).abs(),
    ).max())
    s_a = p["MA"].float() / (1 << 22)
    s_bu = p["MB"].float() / (1 << 22)
    base = ((s_a * acmax * hcmax) + (s_bu * bcmax * ucmax)).max().item()
    if base <= 0:
        return 22
    f = int(math.floor(math.log2((2 ** 31 - 1) / base)))
    return max(8, min(22, f))


def int8_clip_code(s_h, F, clip):
    """把 clip(±c) 转成 int8 kernel 的 accumulator 阈值（0=不启用）。

    若阈值超出 int32（或 c<=0）则返回 0：此时 int32 累加器不可能达到该阈值，
    等价于不裁剪（状态本身由 qmin/qmax 饱和）。
    """
    s_h = s_h.detach().float()
    if clip is None or float(clip) <= 0:
        return torch.zeros_like(s_h, dtype=torch.int32)
    raw = torch.round(torch.tensor(float(clip), device=s_h.device) / s_h * (1 << F)).to(torch.int64)
    code = torch.where(raw >= (2 ** 31 - 1), torch.zeros_like(raw), raw)
    return code.clamp(min=0).to(torch.int32)


class CudaRecurrenceBackend:
    """整模型 forward 的 B0/B1 递推后端（层尾/池化/decoder 仍 PyTorch）。"""

    MODES = ("int8", "fp32_fake", "fp32_state")
    LEGACY_MODES = LEGACY_MODE_ALIASES

    def __init__(self, model, mode="int8", clip=None, fixed_point_bits=None):
        mode = self.LEGACY_MODES.get(mode, mode)
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        self.model = model
        self.mode = mode
        self.path_name = QUANT_PATH_NAMES[mode]
        self.kernels = [layer.kernel for layer in model.backbone.s4_layers]
        tmp = [layer_params(k, 22) for k in self.kernels]
        if fixed_point_bits:
            self.F = int(fixed_point_bits)
        else:
            self.F = min(safe_fixed_bits(k, p) for k, p in zip(self.kernels, tmp))
        self.params = [layer_params(k, self.F) for k in self.kernels]
        self.clip = float(model.cfg.state_clip if clip is None else clip)
        self.clip_codes = [int8_clip_code(p["sx"], self.F, self.clip) for p in self.params]
        self.clip_active = sum(int((c > 0).sum()) for c in self.clip_codes)

    @torch.no_grad()
    def run_layer(self, i, z):
        p = self.params[i]
        if self.mode == "int8":
            uc = self.kernels[i].input_quantizer.codes(z).to(torch.int8)
            return int8_layer_opt(
                uc, p["aer"], p["aei"], p["ber"], p["bei"],
                p["bbr"], p["bbi"], p["ccr"], p["cci"],
                p["zh"], p["qmin"], p["qmax"], p["sy"], self.F,
                clip=self.clip_codes[i],
            )
        return fp32_layer(
            z, p["arf"], p["aif"], p["brf"], p["bif"], p["crf"], p["cif"],
            fake=(self.mode == "fp32_fake"),
            sx=p["sx"], zx=p["zx"], qmin=p["qmin"], qmax=p["qmax"],
            clip=self.clip,
        )

    @torch.no_grad()
    def forward_logits(self, x):
        return self.model.forward_with_recurrence(x, self.run_layer)

    def describe(self):
        return {
            "mode": self.mode,
            "path_name": self.path_name,
            "fixed_point_bits": self.F,
            "clip": self.clip,
            "clip_active_heads": self.clip_active,
        }


class ChunkedRecurrenceBackend(CudaRecurrenceBackend):
    """B3：chunked kernel + 逐 token 策略的早退（active batch 压缩）。

    每次 kernel 处理 chunk_size 个 token，状态通过 int16/float buffer 传递；
    chunk 末对已退出样本做 active batch 压缩；停止步按 token 记录（计算按 chunk
    取整，因此真实墙钟以 chunk 为单位）。
    """

    def __init__(self, model, mode="int8", clip=None, chunk_size=16,
                 fixed_point_bits=None):
        super().__init__(model, mode=mode, clip=clip,
                         fixed_point_bits=fixed_point_bits)
        self.chunk_size = int(chunk_size)

    def _chunk_forward(self, xa_chunk, states, state_out=None):
        """xa_chunk: (Ba,T,d_input)；返回 feats (Ba,H,T) 并更新 states。"""
        bb = self.model.backbone
        x = bb.encoder(xa_chunk).transpose(-1, -2)   # (Ba,H,T)
        if self.model.cfg.quantize_activations and bb._active(bb.q_in):
            x = bb.q_in(x)
        for i, (layer, norm, dropout, q_block) in enumerate(zip(
            bb.s4_layers, bb.norms, bb.dropouts, bb.q_blocks
        )):
            z = x
            if bb.prenorm:
                z = norm(z.transpose(-1, -2)).transpose(-1, -2)
            p = self.params[i]
            st = states[i]
            so = None if state_out is None else state_out[i]
            if self.mode == "int8":
                uc = layer.kernel.input_quantizer.codes(z).to(torch.int8)
                y, st_out = int8_layer_opt_chunk(
                    uc, p["aer"], p["aei"], p["ber"], p["bei"],
                    p["bbr"], p["bbi"], p["ccr"], p["cci"],
                    p["zh"], p["qmin"], p["qmax"], p["sy"], self.F,
                    clip=self.clip_codes[i], state_in=st, state_out=so,
                )
            else:
                y, st_out = fp32_layer_chunk(
                    z, p["arf"], p["aif"], p["brf"], p["bif"],
                    p["crf"], p["cif"], fake=(self.mode == "fp32_fake"),
                    sx=p["sx"], zx=p["zx"], qmin=p["qmin"], qmax=p["qmax"],
                    clip=self.clip, state_in=st, state_out=so,
                )
            states[i] = st_out
            z = layer.forward_with_y(z, y)
            x = z + x
            if not bb.prenorm:
                x = norm(x.transpose(-1, -2)).transpose(-1, -2)
            if self.model.cfg.quantize_activations and bb._active(q_block):
                x = q_block(x)
        return x, states

    @torch.no_grad()
    def forward_early(self, x, family="none", params=None, chunk_size=None):
        """返回 dict：final_logits / stop_step / steps / computed_steps。"""
        B, L, _ = x.shape
        dev = x.device
        chunk = int(chunk_size or self.chunk_size)
        policy = None
        if family not in (None, "none"):
            policy = policy_from_params(family, params or {})
            if hasattr(policy, "reset"):
                policy.reset(B, L, dev)
        active = torch.arange(B, device=dev)
        states = [None] * len(self.kernels)
        final = torch.zeros(B, self.model.d_output, device=dev)
        stop_step = torch.full((B,), -1, dtype=torch.long, device=dev)
        pool = None
        prev_stop = None

        for t0 in range(0, L, chunk):
            T = min(chunk, L - t0)
            Ba = int(active.numel())
            xa = x[active][:, t0:t0 + T]
            feats, states = self._chunk_forward(xa, states)
            if pool is None:
                pool = torch.zeros(Ba, self.model.d_model, device=dev)
                prev_stop = torch.zeros(Ba, dtype=torch.bool, device=dev)
            for j in range(T):
                step = t0 + j
                pool = pool + feats[:, :, j]
                num = pool / float(step + 1)
                if self.model.cfg.quantize_activations and self.model._active(self.model.q_head):
                    num = self.model.q_head(num)
                logits = self.model.decoder(num)
                if policy is not None:
                    stop, _ = policy.should_stop(
                        logits, step, L, return_info=False)
                    newly = stop & ~prev_stop
                    prev_stop = prev_stop | stop
                else:
                    newly = torch.zeros(Ba, dtype=torch.bool, device=dev)
                idx = active[newly]
                final[idx] = logits[newly]
                stop_step[idx] = step
                if step == L - 1:
                    un = ~prev_stop
                    idxu = active[un]
                    final[idxu] = logits[un]
                    stop_step[idxu] = step
            keep = ~prev_stop
            if not bool(keep.all()):
                active = active[keep]
                states = [(s[0][keep], s[1][keep]) for s in states]
                pool = pool[keep]
                prev_stop = prev_stop[keep]
                if policy is not None and hasattr(policy, "select_active"):
                    policy.select_active(keep)
            if active.numel() == 0:
                break
        steps = stop_step + 1
        computed = torch.clamp(
            ((steps + chunk - 1) // chunk) * chunk, max=L
        )
        return {
            "final_logits": final,
            "stop_step": stop_step,
            "steps": steps,
            "computed_steps": computed,
        }


class CudaGraphBackend:
    """B3：B2 全模型 forward 的固定 (B,L) CUDA Graph 包装。"""

    def __init__(self, backend, batch_size, seq_len, d_input, device=None,
                 backend_kind="auto"):
        self.backend = backend
        self.device = torch.device(device or next(backend.model.parameters()).device)
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.d_input = int(d_input)
        self.backend_kind = backend_kind
        self.graph_error = None
        self._graph = None
        self._out = None
        self._x_buf = torch.zeros(self.batch_size, self.seq_len, self.d_input,
                                  device=self.device)
        if backend_kind != "pytorch":
            self._capture()

    def _capture(self):
        try:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.no_grad(), torch.cuda.stream(side):
                for _ in range(3):
                    self.backend.forward_logits(self._x_buf)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(g):
                out = self.backend.forward_logits(self._x_buf)
            self._graph = g
            self._out = out
            self._graph.replay()
            torch.cuda.synchronize()
            self._x_buf.zero_()
            self.backend_kind = "cuda_graph"
        except Exception as exc:  # pragma: no cover
            self.graph_error = repr(exc)
            self._graph = None
            self._out = None
            self.backend_kind = "pytorch"

    @torch.no_grad()
    def predict(self, x):
        x = torch.as_tensor(x, device=self.device, dtype=torch.float32)
        if x.shape != (self.batch_size, self.seq_len, self.d_input):
            raise ValueError(
                f"graph bucket is {(self.batch_size, self.seq_len, self.d_input)}, "
                f"got {tuple(x.shape)}"
            )
        if self._graph is not None:
            self._x_buf.copy_(x)
            self._graph.replay()
            return self._out.clone()
        return self.backend.forward_logits(x).clone()

    def describe(self):
        return {
            "backend": self.backend_kind,
            "graph_error": self.graph_error,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
        }


class ChunkGraphEarlyExit:
    """B4：chunked early-exit 的 bucket CUDA Graph 版本。

    每个 bucket 捕获一次 "chunk forward + pool/head/decoder logits_all" 图；
    策略仍在 Python 逐 token 处理 logits_all（不逐 token 调 decoder）；
    已退出样本在 chunk 边界压缩，并按 active 数选择最小可用 bucket（padding）。
    """

    def __init__(self, backend, buckets=(1, 2, 4, 8, 16, 32), warmup=2,
                 gate_len=0):
        self.backend = backend
        self.model = backend.model
        self.chunk = int(backend.chunk_size)
        self.gate_len = int(gate_len)
        self.buckets = sorted(int(b) for b in buckets)
        self.device = next(self.model.parameters()).device
        self.H = int(self.model.d_model)
        self.NH = int(self.backend.kernels[0].N_half)
        self.d_in = int(self.model.backbone.encoder.in_features)
        self.d_out = int(self.model.d_output)
        self.t0_buf = torch.zeros(1, dtype=torch.float32, device=self.device)
        self.arange_by_T = {}
        self.recs = {}
        for B in self.buckets:
            Tset = {self.chunk}
            if self.gate_len > 0:
                Tset.add(self.gate_len)
            for T in sorted(Tset):
                self.recs[(B, T)] = self._capture(B, T, warmup)

    def _state_shape(self):
        return (self.H, self.NH)

    def _alloc(self, B, T):
        dtype = torch.int16 if self.backend.mode == "int8" else torch.float32
        x_buf = torch.zeros(B, T, self.d_in, device=self.device)
        states = [(torch.zeros(B, self.H, self.NH, dtype=dtype, device=self.device),
                   torch.zeros(B, self.H, self.NH, dtype=dtype, device=self.device))
                  for _ in self.backend.kernels]
        pool_buf = torch.zeros(B, self.H, device=self.device)
        return x_buf, states, pool_buf

    def _chunk_logits(self, x_buf, states, pool_buf, T):
        feats, _ = self.backend._chunk_forward(x_buf, states, state_out=states)
        pool_all = pool_buf.unsqueeze(-1) + feats.cumsum(dim=-1)
        if T not in self.arange_by_T:
            self.arange_by_T[T] = torch.arange(
                1, T + 1, dtype=torch.float32, device=self.device)
        denom = (self.t0_buf + self.arange_by_T[T]).view(1, 1, T)
        pooled = pool_all / denom
        if (self.model.cfg.quantize_activations
                and self.model._active(self.model.q_head)):
            pooled = self.model.q_head(pooled)
        logits_all = self.model.decoder(pooled.transpose(-1, -2))
        pool_buf.copy_(pool_all[..., -1])
        return logits_all

    def _capture(self, B, T, warmup):
        rec = {"graph": None, "error": None, "out": None, "B": B}
        try:
            x_buf, states, pool_buf = self._alloc(B, T)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.no_grad(), torch.cuda.stream(side):
                for _ in range(int(warmup)):
                    self._chunk_logits(x_buf, states, pool_buf, T)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            for s in states:
                s[0].zero_(); s[1].zero_()
            pool_buf.zero_()
            g = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(g):
                out = self._chunk_logits(x_buf, states, pool_buf, T)
            rec.update(graph=g, out=out, x_buf=x_buf, states=states,
                       pool_buf=pool_buf)
            g.replay()
            torch.cuda.synchronize()
            for s in states:
                s[0].zero_(); s[1].zero_()
            pool_buf.zero_()
        except Exception as exc:  # pragma: no cover
            rec["error"] = repr(exc)
        return rec

    @torch.no_grad()
    def forward_early(self, x, family="none", params=None, chunk_size=None):
        B, L, _ = x.shape
        dev = x.device
        chunk = int(chunk_size or self.chunk)
        if chunk != self.chunk:
            raise ValueError("ChunkGraphEarlyExit 的 chunk 必须与捕获时一致")
        policy = None
        vec_conf = False
        tau = patience = t_min = t_max = None
        if family not in (None, "none"):
            policy = policy_from_params(family, params or {})
            if hasattr(policy, "reset"):
                policy.reset(B, L, dev)
            if (family == "conf-static"
                    and not getattr(policy, "require_stable_pred", False)):
                vec_conf = True
                tau = float(policy.tau)
                patience = int(policy.patience)
                t_min = max(1, int(math.ceil(float(policy.rho_min) * L)))
                t_max = max(t_min, int(math.ceil(float(policy.rho_max) * L)))
        active = torch.arange(B, device=dev)
        dtype = torch.int16 if self.backend.mode == "int8" else torch.float32
        states_act = [(torch.zeros(B, self.H, self.NH, dtype=dtype, device=dev),
                       torch.zeros(B, self.H, self.NH, dtype=dtype, device=dev))
                      for _ in self.backend.kernels]
        pool_act = torch.zeros(B, self.H, device=dev)
        final = torch.zeros(B, self.d_out, device=dev)
        stop_step = torch.full((B,), -1, dtype=torch.long, device=dev)
        prev_stop = torch.zeros(B, dtype=torch.bool, device=dev)
        count_vec = torch.zeros(B, dtype=torch.long, device=dev)

        # 预热门控前（0 .. gate_len-1）不允许退出：整段一次处理，不分 chunk
        t_start = 0
        if self.gate_len > 0:
            gl = min(self.gate_len, L)
            bucket = next(b for b in self.buckets if b >= B)
            rec = self.recs.get((bucket, gl))
            if rec is None or rec["graph"] is None:
                x_buf, states, pool_buf = self._alloc(B, gl)
                x_buf[:, :gl].copy_(x[:, :gl])
                self.t0_buf.fill_(0.0)
                self._chunk_logits(x_buf, states, pool_buf, gl)
                states_out, pool_out = states, pool_buf
            else:
                x_buf, states, pool_buf = rec["x_buf"], rec["states"], rec["pool_buf"]
                x_buf.zero_()
                x_buf[:B, :gl].copy_(x[:, :gl])
                for i in range(len(states)):
                    states[i][0].zero_(); states[i][1].zero_()
                pool_buf.zero_()
                self.t0_buf.fill_(0.0)
                rec["graph"].replay()
                states_out, pool_out = states, pool_buf
            for i in range(len(states_act)):
                states_act[i][0].copy_(states_out[i][0][:B])
                states_act[i][1].copy_(states_out[i][1][:B])
            pool_act = pool_out[:B].clone()
            t_start = gl

        for t0 in range(t_start, L, chunk):
            Ba = int(active.numel())
            if Ba == 0:
                break
            T = min(chunk, L - t0)
            bucket = next(b for b in self.buckets if b >= Ba)
            rec = self.recs[(bucket, chunk)]
            if rec["graph"] is None:
                # fallback：一次性分配（非图）
                x_buf, states, pool_buf = self._alloc(Ba, chunk)
                x_buf[:, :T].copy_(x[active][:, t0:t0 + T])
                for i in range(len(states)):
                    states[i][0][:].copy_(states_act[i][0])
                    states[i][1][:].copy_(states_act[i][1])
                pool_buf.copy_(pool_act)
                self.t0_buf.fill_(float(t0))
                logits_all = self._chunk_logits(x_buf, states, pool_buf, chunk)
                states_out = states
                pool_out = pool_buf
            else:
                x_buf, states, pool_buf = rec["x_buf"], rec["states"], rec["pool_buf"]
                x_buf.zero_()
                x_buf[:Ba, :T].copy_(x[active][:, t0:t0 + T])
                for i in range(len(states)):
                    states[i][0].zero_(); states[i][1].zero_()
                    states[i][0][:Ba].copy_(states_act[i][0])
                    states[i][1][:Ba].copy_(states_act[i][1])
                pool_buf.zero_()
                pool_buf[:Ba].copy_(pool_act)
                self.t0_buf.fill_(float(t0))
                rec["graph"].replay()
                logits_all = rec["out"][:Ba]
                states_out = states
                pool_out = pool_buf

            if vec_conf:
                logits_t = logits_all[:, :T]
                steps_t = torch.arange(t0 + 1, t0 + T + 1, device=dev)
                probs = torch.softmax(logits_t, dim=-1)
                conf = probs.max(dim=-1).values
                mature = (steps_t >= t_min).view(1, T)
                hit = (conf >= tau) & mature
                fail = (~hit).to(torch.int32)
                idxs = torch.arange(1, T + 1, device=dev).view(1, T)
                last_fail = torch.cummax(fail * idxs, dim=1).values
                run = idxs - last_fail + torch.where(
                    last_fail == 0, count_vec.view(-1, 1), 0)
                soft = mature & (run >= patience)
                hard = (steps_t >= t_max).view(1, T)
                stop = soft | hard
                any_stop = stop.any(dim=1)
                j_stop = stop.to(torch.int64).argmax(dim=1)
                rows = torch.arange(Ba, device=dev)[any_stop]
                if rows.numel() > 0:
                    final[active[rows]] = logits_t[rows, j_stop[rows]]
                    stop_step[active[rows]] = t0 + j_stop[rows]
                if t0 + T == L:
                    rowsu = torch.arange(Ba, device=dev)[~any_stop]
                    if rowsu.numel() > 0:
                        final[active[rowsu]] = logits_t[rowsu, T - 1]
                        stop_step[active[rowsu]] = L - 1
                keep = ~any_stop
                count_vec = run[:, -1]
                for i in range(len(states_act)):
                    states_act[i][0][:Ba].copy_(states_out[i][0][:Ba])
                    states_act[i][1][:Ba].copy_(states_out[i][1][:Ba])
                if not bool(keep.all()):
                    active = active[keep]
                    states_act = [(s[0][keep], s[1][keep]) for s in states_act]
                    pool_act = pool_out[:Ba][keep].clone()
                    count_vec = count_vec[keep]
                else:
                    pool_act = pool_out[:Ba].clone()
            else:
                for j in range(T):
                    step = t0 + j
                    logits = logits_all[:, j]
                    if policy is not None:
                        stop, _ = policy.should_stop(
                            logits, step, L, return_info=False)
                        newly = stop & ~prev_stop
                        prev_stop = prev_stop | stop
                    else:
                        newly = torch.zeros(Ba, dtype=torch.bool, device=dev)
                    idx = active[newly]
                    final[idx] = logits[newly]
                    stop_step[idx] = step
                    if step == L - 1:
                        un = ~prev_stop
                        idxu = active[un]
                        final[idxu] = logits[un]
                        stop_step[idxu] = step

                for i in range(len(states_act)):
                    states_act[i][0][:Ba].copy_(states_out[i][0][:Ba])
                    states_act[i][1][:Ba].copy_(states_out[i][1][:Ba])
                pool_act = pool_out[:Ba].clone()
                keep = ~prev_stop
                if not bool(keep.all()):
                    active = active[keep]
                    states_act = [(s[0][keep], s[1][keep]) for s in states_act]
                    pool_act = pool_act[keep]
                    prev_stop = prev_stop[keep]
                    if policy is not None and hasattr(policy, "select_active"):
                        policy.select_active(keep)
            if active.numel() == 0:
                break
        steps = stop_step + 1
        if self.gate_len > 0:
            after = torch.clamp(steps - self.gate_len, min=0)
            comp = self.gate_len + ((after + chunk - 1) // chunk) * chunk
            comp = torch.minimum(comp, torch.full_like(comp, L))
            computed = torch.where(steps <= self.gate_len, steps, comp)
        else:
            computed = torch.clamp(((steps + chunk - 1) // chunk) * chunk, max=L)
        return {
            "final_logits": final,
            "stop_step": stop_step,
            "steps": steps,
            "computed_steps": computed,
            "graph_errors": {f"{b}@{t}": r["error"]
                             for (b, t), r in self.recs.items() if r["error"]},
        }
