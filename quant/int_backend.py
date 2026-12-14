"""B2：把 B0/B1 kernel 接入整模型 forward（层尾仍 PyTorch）。

用法：
    from quant.int_backend import CudaRecurrenceBackend
    backend = CudaRecurrenceBackend(model, mode="int8", clip=None)  # clip=None -> cfg.state_clip
    logits = backend.forward_logits(x)   # 与 model(x) 对齐的整段 logits
"""

import math

import torch

from quant.int_kernel import fp32_layer, int8_layer_opt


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

    MODES = ("int8", "fp32_fake", "fp32")

    def __init__(self, model, mode="int8", clip=None, fixed_point_bits=None):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        self.model = model
        self.mode = mode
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
            "fixed_point_bits": self.F,
            "clip": self.clip,
            "clip_active_heads": self.clip_active,
        }
