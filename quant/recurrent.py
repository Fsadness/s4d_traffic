"""recurrent.py —— 递推模式 S4D 核（量化版）。

对应论文 II 节与 Algorithm 1：
    x[n] = Ā · x[n-1] + B̄ · u[n]
    y[n] = Re(2 · Σ C · x[n]) + D · u[n]
    每步对 x 做 [-50, 50] 裁剪（可再量化到 8-bit）
    y 经 qGELU → Conv1D(1x1) → GLU

与仓库 models/kernels/s4d_recurrent_kernel.py 的区别：
    1. 离散参数（Ā、B̄、C、D）在每次前向时先做伪量化；
    2. 状态 x 在递推中先裁剪再量化（论文：状态是量化最敏感的运行时量）；
    3. 激活用 qGELU，并在 qGELU / Conv1D / GLU 之后做激活量化；
    4. 支持三种 QAT 参数化（continuous / discrete / frozen）。

state_dict 键名与仓库保持一致（continuous 模式）：
    kernel.log_dt / log_A_real / A_imag / C
discrete / frozen 模式下改为：
    kernel.A_bar_real / A_bar_imag / B_bar_real / B_bar_imag / C_real / C_imag
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat

from .fake_quant import can_cache_weight, clip_state, make_quantizer


#############################
# 量化递推核
#############################
class QuantS4DRecurrentKernel(nn.Module):
    """S4D 递推核：连续时间参数 → ZOH 离散化 → 伪量化 → 逐步递推。

    参数化（param_mode）：
        continuous : 训练 log_dt / log_A_real / A_imag / C（与仓库 S4D 一致），
                     Ā = Q(exp(A·Δt))、B̄ = Q((exp(A·Δt)-1)/A)
        discrete   : 直接训练 Ā / B̄ / C 的实部与虚部
        frozen     : 同 discrete，但 Ā 冻结（论文在低比特下表现最好）
    """

    def __init__(
        self,
        d_model: int,
        N: int = 64,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        lr: float = None,
        cfg=None,
        param_mode: str = "continuous",
    ):
        super().__init__()
        self.H = d_model
        self.N = N
        self.N_half = N // 2
        self.cfg = cfg if cfg is not None else self._default_cfg()
        self.param_mode = param_mode

        # ---- 连续时间参数（先按仓库 S4D 的方式初始化，随后由 best.pth 覆盖）----
        self._init_continuous(dt_min, dt_max, lr)

        # ---- 量化器 ----
        # SSM 参数沿 H 维逐头量化（论文 per-head）；D 逐张量即可（每个头只有 1 个数）
        self.q_a = make_quantizer(self.cfg.bits_a, self.cfg, per_head=self.cfg.per_head, axis=0, name="A")
        self.q_b = make_quantizer(self.cfg.bits_b, self.cfg, per_head=self.cfg.per_head, axis=0, name="B")
        self.q_c = make_quantizer(self.cfg.bits_c, self.cfg, per_head=self.cfg.per_head, axis=0, name="C")
        self.q_d = make_quantizer(self.cfg.bits_d, self.cfg, per_head=False, axis=0, name="D")

        # 状态 x 形如 (B, H, N/2)，沿 H 轴（axis=1）逐头量化
        self.q_state = make_quantizer(
            self.cfg.bits_state, self.cfg, per_head=self.cfg.per_head, axis=1, name="state"
        )

        # 激活形如 (B, H, L)，同样沿 H 轴
        self.q_act_gelu = make_quantizer(
            self.cfg.bits_act, self.cfg, per_head=self.cfg.per_head, axis=1, name="act.gelu"
        )
        self.q_act_conv = make_quantizer(
            self.cfg.bits_act, self.cfg, per_head=self.cfg.per_head, axis=1, name="act.conv"
        )
        self.q_act_out = make_quantizer(
            self.cfg.bits_act, self.cfg, per_head=self.cfg.per_head, axis=1, name="act.out"
        )

        # ---- 按序列位置分段的额外量化器 ----
        # 未配置 segment_bits 时不创建任何模块，state_dict 键名与旧版完全一致。
        self._init_segment_quantizers()

        # ---- 推理缓存：Q(Ā/B̄/C/D) 只与权重和量化参数有关 ----
        for name in ("_cached_A_bar", "_cached_B_bar", "_cached_C", "_cached_D"):
            self.register_buffer(name, None, persistent=False)

        # ---- 流式推理状态（forward_step 使用；整段 forward 不依赖它）----
        self._state = None

        # ---- true_quant（inference-only）----
        self.true_quant = False
        self._tq = None
        self._tq_state_r = None
        self._tq_state_i = None
        self.input_quantizer = None

    def _init_segment_quantizers(self):
        """为分段位宽创建额外的量化器（按位宽去重）。

        默认位宽沿用上面的 q_state / q_act_*，只有"与默认不同"的位宽才需要额外模块；
        这样默认方案（无分段）的 checkpoint 键名保持不变。
        """
        cfg = self.cfg
        self.q_state_extra = nn.ModuleDict()
        self.q_act_extra = nn.ModuleDict()

        if not getattr(cfg, "segment_bits", None):
            return

        state_bits = sorted(
            {
                int(segment["bits_state"])
                for segment in cfg.segment_bits
                if segment.get("bits_state") is not None
            }
            - {cfg.bits_state}
        )
        act_bits = sorted(
            {
                int(segment["bits_act"])
                for segment in cfg.segment_bits
                if segment.get("bits_act") is not None
            }
            - {cfg.bits_act}
        )

        for bits in state_bits:
            self.q_state_extra[str(bits)] = make_quantizer(
                bits, cfg, per_head=cfg.per_head, axis=1, name=f"state.b{bits}"
            )

        for bits in act_bits:
            for kind in ("gelu", "conv", "out"):
                self.q_act_extra[f"{kind}_{bits}"] = make_quantizer(
                    bits, cfg, per_head=cfg.per_head, axis=1,
                    name=f"act.{kind}.b{bits}",
                )

    def _state_quantizer(self, bits):
        if bits == self.cfg.bits_state:
            return self.q_state
        return self.q_state_extra[str(bits)]

    def _act_quantizer(self, kind, bits):
        if bits == self.cfg.bits_act:
            return {
                "gelu": self.q_act_gelu,
                "conv": self.q_act_conv,
                "out": self.q_act_out,
            }[kind]
        return self.q_act_extra[f"{kind}_{bits}"]

    def _quantize_activations(self, y: torch.Tensor, kind: str) -> torch.Tensor:
        """按 `segment_bits` 对激活沿序列维（最后一维）分段量化。"""
        cfg = self.cfg
        if not cfg.quantize_activations:
            return y

        if not getattr(cfg, "segment_bits", None):
            quantizer = self._act_quantizer(kind, cfg.bits_act)
            return quantizer(y) if self._active(quantizer) else y

        pieces = []
        for start, end, bits_act, _ in cfg.segments_for_length(y.shape[-1]):
            quantizer = self._act_quantizer(kind, bits_act)
            piece = y[..., start:end]
            if self._active(quantizer):
                piece = quantizer(piece)
            pieces.append(piece)

        if len(pieces) == 1:
            return pieces[0]
        return torch.cat(pieces, dim=-1)

    #########################
    # 初始化
    #########################
    @staticmethod
    def _default_cfg():
        """未显式传配置时，退回论文的异构默认值。"""
        from .config import paper_config

        return paper_config()

    def _init_continuous(self, dt_min: float, dt_max: float, lr: float):
        """与仓库 S4DBaseKernel / init_s4d_params 完全一致的初始化。"""
        H, N_half = self.H, self.N_half

        log_dt = torch.rand(H) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        C = torch.randn(H, N_half, dtype=torch.cfloat)
        log_A_real = torch.log(0.5 * torch.ones(H, N_half))
        A_imag = math.pi * repeat(torch.arange(N_half), "n -> h n", h=H)

        # 与仓库 register_param 一致：SSM 参数零权重衰减、可指定更小学习率
        self.log_dt = self._make_param(log_dt, lr)
        self.log_A_real = self._make_param(log_A_real, lr)
        self.A_imag = self._make_param(A_imag, lr)
        # 仓库里 C 是普通 Parameter（无 _optim 钩子），这里保持一致
        self.C = nn.Parameter(torch.view_as_real(C))

    @staticmethod
    def _make_param(tensor: torch.Tensor, lr: float = None) -> nn.Parameter:
        """注册参数并挂上仓库优化器识别的 _optim 元信息。"""
        p = nn.Parameter(tensor)
        optim = {"weight_decay": 0.0}
        if lr is not None:
            optim["lr"] = lr
        p._optim = optim
        return p

    #########################
    # 参数化转换
    #########################
    @torch.no_grad()
    def to_discrete_mode(self, freeze_a: bool = False):
        """把连续参数物化为离散参数，并切换到 discrete / frozen 参数化。

        应在加载完 FP checkpoint 之后调用。
        """
        A_bar, B_bar, C = self._continuous_discrete()
        A_bar = A_bar.detach()
        B_bar = B_bar.detach()
        C = C.detach()

        # 删除连续参数（nn.Module.__delattr__ 会同步清理 _parameters）
        del self.log_dt
        del self.log_A_real
        del self.A_imag
        del self.C

        self.A_bar_real = nn.Parameter(A_bar.real.clone())
        self.A_bar_imag = nn.Parameter(A_bar.imag.clone())
        self.B_bar_real = nn.Parameter(B_bar.real.clone())
        self.B_bar_imag = nn.Parameter(B_bar.imag.clone())
        self.C_real = nn.Parameter(C.real.clone())
        self.C_imag = nn.Parameter(C.imag.clone())

        if freeze_a:
            # 论文的 Frozen Ā：只冻结状态转移矩阵，B̄ / C / D 仍训练
            self.A_bar_real.requires_grad_(False)
            self.A_bar_imag.requires_grad_(False)
            self.param_mode = "frozen"
        else:
            self.param_mode = "discrete"

        # 参数已更换，清空推理缓存
        self._cached_A_bar = self._cached_B_bar = self._cached_C = self._cached_D = None

    #########################
    # 离散化
    #########################
    def _continuous_discrete(self):
        """由连续参数计算 ZOH 离散参数（未量化）。"""
        dt = torch.exp(self.log_dt)                                   # (H,)
        C = torch.view_as_complex(self.C)                             # (H, N/2)
        A = -torch.exp(self.log_A_real) + 1j * self.A_imag            # (H, N/2)
        dtA = A * dt.unsqueeze(-1)
        A_bar = torch.exp(dtA)
        B_bar = (torch.exp(dtA) - 1.0) / A
        return A_bar, B_bar, C

    def _discrete_params(self):
        """按当前参数化返回未量化的 (Ā, B̄, C)。"""
        if self.param_mode == "continuous":
            return self._continuous_discrete()
        A_bar = torch.complex(self.A_bar_real, self.A_bar_imag)
        B_bar = torch.complex(self.B_bar_real, self.B_bar_imag)
        C = torch.complex(self.C_real, self.C_imag)
        return A_bar, B_bar, C

    def quantized_params(self):
        """返回量化后的 (Ā, B̄, C)——论文：Q(·) 总是作用在 Disc(·) 之后。

        推理（PTQ/eval）时缓存结果：静态校准下它与输入无关，只需算一次。
        """
        if self._cached_A_bar is not None:
            return self._cached_A_bar, self._cached_B_bar, self._cached_C

        A_bar, B_bar, C = self._discrete_params()
        A_q = self.q_a.forward_complex(A_bar)
        B_q = self.q_b.forward_complex(B_bar)
        C_q = self.q_c.forward_complex(C)

        if (
            can_cache_weight(self.q_a)
            and can_cache_weight(self.q_b)
            and can_cache_weight(self.q_c)
        ):
            self._cached_A_bar = A_q.detach()
            self._cached_B_bar = B_q.detach()
            self._cached_C = C_q.detach()

        return A_q, B_q, C_q

    def quantized_D(self, D):
        """量化直通项 D（推理时缓存）。"""
        if self._cached_D is not None:
            return self._cached_D
        D_q = self.q_d(D)
        if can_cache_weight(self.q_d):
            self._cached_D = D_q.detach()
        return D_q

    #########################
    # 前向
    #########################
    def forward(self, u, D, dropout, activation, output_linear, transposed=True):
        """完整序列前向。

        Args:
            u: (B, H, L)
            D: (H,) 直通项
            dropout: 仓库传入的 dropout 模块（eval 时无效）
            activation: qGELU 模块（构建量化模型时替换）
            output_linear: Sequential(QuantConv1d, nn.GLU)
            transposed: 是否为 (B, H, L) 布局
        """
        if not transposed:
            u = u.transpose(-1, -2)

        B_batch, H, L = u.shape

        if self.true_quant:
            # Phase A：真整数递推 + C 读出；D/激活/Conv1x1/GLU 仍走 fake 路径
            y = self._true_forward(u)
            y = y + u * self.quantized_D(D).unsqueeze(-1)
            y = dropout(activation(y))
            y = self._quantize_activations(y, "gelu")
            y = self._quantized_output_linear(y, output_linear)
            if not transposed:
                y = y.transpose(-1, -2)
            return y, None

        # ---- 1) 参数：离散化 + 伪量化 ----
        A_bar, B_bar, C = self.quantized_params()
        D_q = self.quantized_D(D)

        # ---- 2) 递推 ----
        x = torch.zeros(
            B_batch, H, self.N_half, dtype=torch.cfloat, device=u.device
        )
        A_b = A_bar.unsqueeze(0)          # (1, H, N/2)
        B_b = B_bar.unsqueeze(0)
        C_b = C.unsqueeze(0)

        # 分段位宽：预先算出每个时间步的状态位宽（无分段时为 None，保持原来的快速路径）
        state_bits_seq = None
        if getattr(self.cfg, "segment_bits", None):
            state_bits_seq = [self.cfg.bits_at(t)[1] for t in range(L)]

        steps = []
        for t in range(L):
            u_t = u[:, :, t]                                # (B, H)
            x = A_b * x + B_b * u_t.unsqueeze(-1)           # 状态更新

            # 论文 IV 节：每步裁剪，防止量化误差随 n 放大导致发散
            x = clip_state(x, self.cfg.state_clip)

            # 状态量化（论文：量化 x 是低比特 SSM 的必要条件）
            # 快速路径：量化关闭且不在校准时，跳过（避免每步 torch.cat 的开销）
            if self.cfg.quantize_state:
                bits = state_bits_seq[t] if state_bits_seq is not None else self.cfg.bits_state
                quantizer = self._state_quantizer(bits)
                if self._active(quantizer):
                    x = quantizer.forward_complex(x)

            steps.append(2.0 * (C_b * x).sum(dim=-1).real)  # y_t = Re(2ΣCx)

        y = torch.stack(steps, dim=-1)                      # (B, H, L)

        # ---- 3) D 跳连 ----
        y = y + u * D_q.unsqueeze(-1)

        # ---- 4) qGELU + Dropout + 激活量化 ----
        # 与仓库 s4d_recurrent_kernel 一致：dropout(activation(y))
        y = dropout(activation(y))
        y = self._quantize_activations(y, "gelu")

        # ---- 5) Conv1D(1x1) + GLU ----
        y = self._quantized_output_linear(y, output_linear)

        if not transposed:
            y = y.transpose(-1, -2)
        return y, None

    #########################
    # 流式逐步前向（顺序递推 / 提前退出）
    #########################
    @torch.no_grad()
    def prepare_for_inference(self):
        """预热推理缓存（Q(Ā/B̄/C)）。

        与整段 forward 相同：静态校准 + eval + no_grad 下，量化后的 SSM 参数
        与输入无关，只需要算一次。流式推理前调用可避免第 0 步的重复离散化。
        """
        if self.true_quant:
            return
        # 未校准时不要预热（否则会按默认 scale 触发一次兜底校准）
        if not (self.q_a.calibrated and self.q_b.calibrated and self.q_c.calibrated):
            return
        self.quantized_params()

    #########################
    # true_quant（inference-only）
    #########################
    @torch.no_grad()
    def enable_true_quant(self, fixed_point_bits: int = 28):
        """由已校准的 fake 量化器构造 integer 递推参数。

        仅替换 SSM 递推核（A/B/state/C 读出）的数据通路：
        - 权重/状态/输入都以整数码参与乘加；
        - 用 Q15 per-head 乘子做 requant，clip 并入饱和；
        - 读出每 head 一次 dequant。
        D/qGELU/激活量化/Conv1x1/GLU 仍走原 fake/fp32 路径（Phase A）。
        """
        if getattr(self.cfg, "segment_bits", None):
            raise RuntimeError("true_quant 不支持 segment_bits")
        if not (self.cfg.quantize_state and self.cfg.quantize_activations
                and self.cfg.quantize_weights):
            raise RuntimeError("true_quant 需要 state/activation/weight 量化同时开启")
        qs = (self.q_a, self.q_b, self.q_c, self.q_state)
        if not all(q.calibrated for q in qs):
            raise RuntimeError("true_quant 需要先完成静态校准")
        if self.input_quantizer is None or not self.input_quantizer.calibrated:
            raise RuntimeError("true_quant 需要已校准的 layer 输入激活量化器")
        for q in (self.q_a, self.q_b, self.q_c, self.q_state,
                  self.input_quantizer):
            if q.dynamic:
                raise RuntimeError("true_quant 只支持 static 校准")

        A_bar, B_bar, C = self._discrete_params()
        a_r, a_i = self.q_a.codes_complex(A_bar)
        b_r, b_i = self.q_b.codes_complex(B_bar)
        c_r, c_i = self.q_c.codes_complex(C)

        def _f(x):
            return x.detach().float().reshape(-1)

        s_a, z_a = _f(self.q_a.scale), _f(self.q_a.zero_point)
        s_b, z_b = _f(self.q_b.scale), _f(self.q_b.zero_point)
        s_c, z_c = _f(self.q_c.scale), _f(self.q_c.zero_point)
        s_h, z_h = _f(self.q_state.scale), _f(self.q_state.zero_point)
        s_u, z_u = _f(self.input_quantizer.scale), _f(self.input_quantizer.zero_point)

        dev = A_bar.device
        # 参考实现默认 Q28；Phase B kernel 可用更低位宽（如 Q19/Q20），
        # 通过该参数对比精度/溢出约束。
        F = int(fixed_point_bits)
        twoF = 1 << F
        za = z_a.to(torch.int64).view(-1, 1)
        zb = z_b.to(torch.int64).view(-1, 1)
        zc = z_c.to(torch.int64).view(-1, 1)
        a_r_c = a_r.to(torch.int64) - za
        a_i_c = a_i.to(torch.int64) - za
        b_r_c = b_r.to(torch.int64) - zb
        b_i_c = b_i.to(torch.int64) - zb
        c_r_c = c_r.to(torch.int64) - zc
        c_i_c = c_i.to(torch.int64) - zc

        z_h_l = z_h.to(torch.int64)
        self._tq = {
            "F": F,
            "a_r": a_r_c,
            "a_i": a_i_c,
            "b_r": b_r_c,
            "b_i": b_i_c,
            "bsum_r": b_r_c.sum(dim=1),
            "bsum_i": b_i_c.sum(dim=1),
            "c_r": c_r_c,
            "c_i": c_i_c,
            "z_h": z_h_l,
            "z_u": z_u.to(torch.int64),
            "qmin": int(self.q_state.qmin),
            "qmax": int(self.q_state.qmax),
            "M_A": torch.round(s_a * twoF).to(torch.int64),
            "M_B": torch.round(s_b * s_u / s_h * twoF).to(torch.int64),
            "clip": torch.round(
                float(self.cfg.state_clip) / s_h * twoF
            ).to(torch.int64),
            "s_y": (2.0 * s_c * s_h).to(dev),
            "N_half": int(self.N_half),
            "H": int(self.H),
        }
        self.true_quant = True
        self._tq_state_r = None
        self._tq_state_i = None
        return self

    def disable_true_quant(self):
        self.true_quant = False
        self._tq = None
        self._tq_state_r = None
        self._tq_state_i = None
        return self

    def _true_state_zeros(self, batch_size, device):
        tq = self._tq
        shape = (batch_size, tq["H"], tq["N_half"])
        z = tq["z_h"].view(1, -1, 1).expand(*shape)
        return z.to(torch.int16).clone(), z.to(torch.int16).clone()

    @staticmethod
    def _true_requant(num, shift):
        half = 1 << (shift - 1)
        sign = torch.sign(num)
        return sign * ((num.abs() + half) >> shift)

    def _true_step_codes(self, u_codes, h_r, h_i):
        """一步真整数递推；返回 (y, new_h_r, new_h_i)。"""
        tq = self._tq
        a_r, a_i = tq["a_r"], tq["a_i"]
        b_r, b_i = tq["b_r"], tq["b_i"]
        z_h = tq["z_h"].view(1, -1, 1)
        h_r = h_r.to(torch.int64) - z_h
        h_i = h_i.to(torch.int64) - z_h

        u_c = (u_codes.to(torch.int64) - tq["z_u"].unsqueeze(0)).unsqueeze(-1)

        # 逐状态分量（对角 A/B）：不做 n 维求和；求和只发生在 C 读出
        xA_r = a_r.unsqueeze(0) * h_r - a_i.unsqueeze(0) * h_i
        xA_i = a_r.unsqueeze(0) * h_i + a_i.unsqueeze(0) * h_r
        xB_r = b_r.unsqueeze(0) * u_c
        xB_i = b_i.unsqueeze(0) * u_c

        M_A = tq["M_A"].view(1, -1, 1)
        M_B = tq["M_B"].view(1, -1, 1)
        num_r = M_A * xA_r + M_B * xB_r
        num_i = M_A * xA_i + M_B * xB_i
        clip = tq["clip"].view(1, -1, 1)
        num_r = torch.clamp(num_r, -clip, clip)
        num_i = torch.clamp(num_i, -clip, clip)

        new_r = self._true_requant(num_r, tq["F"]) + z_h
        new_i = self._true_requant(num_i, tq["F"]) + z_h
        new_r = torch.clamp(new_r, tq["qmin"], tq["qmax"])
        new_i = torch.clamp(new_i, tq["qmin"], tq["qmax"])

        # 读出使用更新后的状态（与 fake 路径 y_t = 2Re(C x_t) 一致）
        dot = (tq["c_r"].unsqueeze(0) * (new_r - z_h)
               - tq["c_i"].unsqueeze(0) * (new_i - z_h)).sum(dim=-1)
        y = dot.float() * tq["s_y"].unsqueeze(0)
        return y, new_r, new_i

    def _true_step(self, u_t):
        u_codes = self.input_quantizer.codes(u_t)
        y, h_r, h_i = self._true_step_codes(
            u_codes, self._tq_state_r, self._tq_state_i
        )
        self._tq_state_r = h_r.to(torch.int16)
        self._tq_state_i = h_i.to(torch.int16)
        return y

    def _true_forward(self, u):
        """(B,H,L) 的整段真整数递推，返回 (B,H,L) 的 C 读出（已 dequant）。"""
        u_codes = self.input_quantizer.codes(u)       # (B,H,L)
        h_r, h_i = self._true_state_zeros(u.shape[0], u.device)
        outs = []
        for t in range(u.shape[-1]):
            y, h_r, h_i = self._true_step_codes(u_codes[..., t], h_r, h_i)
            outs.append(y)
        return torch.stack(outs, dim=-1)

    def reset_state(self, batch_size, device=None):
        """重置流式递推状态 h_0 = 0（complex64，与整段 forward 的初值一致）。"""
        if device is None:
            device = next(self.parameters()).device
        if self.true_quant:
            self._tq_state_r, self._tq_state_i = self._true_state_zeros(
                batch_size, device
            )
            return
        self._state = torch.zeros(
            batch_size, self.H, self.N_half, dtype=torch.cfloat, device=device
        )

    def select_active(self, keep):
        """ragged batching：把状态压缩到仍然活跃的样本。"""
        if self.true_quant:
            if self._tq_state_r is not None:
                self._tq_state_r = self._tq_state_r[keep]
                self._tq_state_i = self._tq_state_i[keep]
            return
        if self._state is not None:
            self._state = self._state[keep]

    def forward_step(self, u_t, state=None):
        """单步递推：u_t (B, H) -> y_t (B, H)（仅 C 路读出）。

        与整段 forward 的循环体逐步等价：
            x = A·x + B·u_t -> clip -> Q_h -> y = 2·Re(Σ C·x)
        D 跳连、qGELU、Conv1x1/GLU 由 `QuantS4DLayer.forward_step` 完成。

        `state` 传入时用外部固定 buffer 原地更新（batch=1 CUDA Graph 用）；
        不传时保持原有语义：内部 `self._state` 指向新张量。

        注意：`segment_bits` 依赖 token 位置，逐步推理无法在不传位置的情况下
        选位宽，因此流式模式明确不支持（会抛 RuntimeError）。
        """
        if self.true_quant:
            if self._tq_state_r is None:
                raise RuntimeError(
                    "true_quant state 未初始化：请先调用 reset_state()"
                )
            return self._true_step(u_t)
        if state is None and self._state is None:
            raise RuntimeError(
                "state 未初始化：请先调用 reset_state(batch_size, device)"
            )
        if getattr(self.cfg, "segment_bits", None):
            raise RuntimeError(
                "segment_bits 按 token 位置分段，流式逐步推理暂不支持；"
                "请使用整段 forward 或去掉 segment_bits"
            )
        A_bar, B_bar, C = self.quantized_params()
        st = self._state if state is None else state
        x = A_bar.unsqueeze(0) * st + B_bar.unsqueeze(0) * u_t.unsqueeze(-1)
        x = clip_state(x, self.cfg.state_clip)
        if self.cfg.quantize_state and self._active(self.q_state):
            x = self.q_state.forward_complex(x)
        if state is None:
            self._state = x
        else:
            # CUDA Graph 友好：写回固定 buffer，避免每步重新绑定 Python 属性
            state.copy_(x)
        return 2.0 * (C.unsqueeze(0) * x).sum(dim=-1).real

    def quantize_step_activation(self, y: torch.Tensor, kind: str) -> torch.Tensor:
        """对逐步张量 (B, H) / (B, 2H) 做激活量化（与整段路径同 per-head scale）。"""
        if not self.cfg.quantize_activations:
            return y
        if getattr(self.cfg, "segment_bits", None):
            raise RuntimeError(
                "segment_bits 按 token 位置分段，流式逐步推理暂不支持"
            )
        quantizer = self._act_quantizer(kind, self.cfg.bits_act)
        return quantizer(y) if self._active(quantizer) else y

    def step_output_linear(self, y: torch.Tensor, output_linear: nn.Module):
        """逐步 Conv1d(1x1) + 激活量化 + GLU（与整段 `_quantized_output_linear` 对齐）。"""
        conv = output_linear[0]
        if hasattr(conv, "quantized_weight"):
            w = conv.quantized_weight()
        else:
            w = conv.weight
            if hasattr(conv, "weight_quantizer"):
                w = conv.weight_quantizer(w)
        y = F.conv1d(y.unsqueeze(-1), w, conv.bias).squeeze(-1)
        y = self.quantize_step_activation(y, "conv")
        y = F.glu(y, dim=-1)
        y = self.quantize_step_activation(y, "out")
        return y

    #########################
    # 输出混合（Conv1D + GLU）
    #########################
    def _quantized_output_linear(self, y: torch.Tensor, output_linear: nn.Module):
        """Conv1d(1x1) 权重量化 + 输出激活量化 + GLU。"""
        conv = output_linear[0]
        if hasattr(conv, "quantized_weight"):
            w = conv.quantized_weight()   # 复用 QuantConv1d 的推理缓存
        else:
            w = conv.weight
            if hasattr(conv, "weight_quantizer"):
                w = conv.weight_quantizer(w)
        y = F.conv1d(y, w, conv.bias)

        y = self._quantize_activations(y, "conv")

        y = F.glu(y, dim=-2)

        y = self._quantize_activations(y, "out")
        return y

    @staticmethod
    def _active(quantizer) -> bool:
        """量化器是否需要执行（启用中，或校准观察中）。"""
        return quantizer.enabled or quantizer.observing

    def calibrate_params(self):
        """按当前权重一次性校准 SSM 参数的量化范围（论文的 PTQ 参数校准）。"""
        self.disable_true_quant()
        with torch.no_grad():
            A_bar, B_bar, C = self._discrete_params()
            self.q_a.calibrate_complex(A_bar)
            self.q_b.calibrate_complex(B_bar)
            self.q_c.calibrate_complex(C)
        self._cached_A_bar = self._cached_B_bar = self._cached_C = self._cached_D = None

    def extra_repr(self) -> str:
        return f"H={self.H}, N={self.N}, mode={self.param_mode}"
