"""model.py —— 量化版 S4D 分类模型。

结构与仓库 models/networks/s4d_classification.py + models/backbones/s4d_backbone.py
完全对应，只是把每一层换成“递推 + 量化”的版本：

    x = encoder(u)                       # QuantLinear, 权重 4-bit
    x = x.transpose(-1, -2)              # (B, H, L)
    for layer, norm, dropout in ...:
        z = norm(x) if prenorm          # QuantLayerNorm, 权重 4-bit
        z, _ = layer(z)                 # QuantS4DLayer（递推 S4D + qGELU + Conv1D + GLU）
        z = dropout(z)
        x = z + x
        x = norm(x) if not prenorm
        x = q_block(x)                  # 块输出激活 6-bit
    x = x.transpose(-1, -2)
    x = x.mean(dim=1)                   # 平均池化
    x = q_head(x)                       # 池化后激活 6-bit
    logits = decoder(x)                 # QuantLinear, 权重 4-bit

state_dict 键名与仓库 FP 模型一致（continuous 参数化下可直接 load best.pth）：
    backbone.encoder.weight / bias
    backbone.s4_layers.{i}.D
    backbone.s4_layers.{i}.kernel.{log_dt,log_A_real,A_imag,C}
    backbone.s4_layers.{i}.output_linear.0.{weight,bias}
    backbone.norms.{i}.{weight,bias}
    decoder.{weight,bias}
"""

import torch
import torch.nn as nn

from .config import QuantConfig
from .fake_quant import QGELU, UniformQuantizer, make_quantizer
from .modules import (
    QuantConv1d,
    QuantLayerNorm,
    QuantLinear,
    invalidate_weight_cache,
    set_observing,
    set_quant_enabled,
)
from .recurrent import QuantS4DRecurrentKernel


#############################
# 单个 S4D 层
#############################
class QuantS4DLayer(nn.Module):
    """递推 S4D 层：量化核 + D 跳连 + qGELU + Dropout + Conv1D/GLU。"""

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        dropout: float = 0.0,
        transposed: bool = True,
        lr: float = None,
        cfg: QuantConfig = None,
        param_mode: str = "continuous",
    ):
        super().__init__()
        self.h = d_model
        self.n = d_state
        self.d_output = d_model
        self.transposed = transposed

        # 直通项 D（论文归入 SSM 权重，量化到 bits_d）
        self.D = nn.Parameter(torch.randn(self.h))

        # 递推核（内部完成 Ā/B̄/C 的量化与状态量化）
        self.kernel = QuantS4DRecurrentKernel(
            self.h, N=self.n, lr=lr, cfg=cfg, param_mode=param_mode
        )

        # 论文的 qGELU 替换原始 GELU；做 FP 基线时可切回 nn.GELU
        self.activation = QGELU() if cfg.use_qgelu else nn.GELU()
        self.dropout = nn.Dropout1d(dropout) if dropout > 0.0 else nn.Identity()

        # 逐点混合：Conv1d(1x1) + GLU（权重 4-bit，输出激活 6-bit 在核内量化）
        self.output_linear = nn.Sequential(
            QuantConv1d(self.h, 2 * self.h, kernel_size=1, cfg=cfg),
            nn.GLU(dim=-2),
        )

    def forward(self, u):
        """输入/输出 (B, H, L)。"""
        return self.kernel(
            u, self.D, self.dropout, self.activation, self.output_linear, self.transposed
        )

    def forward_with_y(self, u, y):
        """用外部递推 kernel 给出的 C 读出 y 完成层尾（D/激活/Conv/GLU）。"""
        D_q = self.kernel.quantized_D(self.D)
        y = y + u * D_q.unsqueeze(-1)
        y = self.dropout(self.activation(y))
        y = self.kernel._quantize_activations(y, "gelu")
        return self.kernel._quantized_output_linear(y, self.output_linear)

    def forward_step(self, u, state=None):
        """单步前向：u (B, H) -> (B, H)。

        与 `kernel.forward` 的循环体 + 后续算子逐步等价：
            递推(C 路) -> D 跳连 -> qGELU -> 激活量化 -> Conv1x1 -> 量化 -> GLU -> 量化
        流式/提前退出使用；需要先 `kernel.reset_state()`。
        `state` 传入时用于 batch=1 CUDA Graph 的固定 buffer 原地更新。
        """
        y = self.kernel.forward_step(u, state=state)        # (B, H)
        D_q = self.kernel.quantized_D(self.D)               # (H,)
        y = y + u * D_q.unsqueeze(0)
        y = self.activation(y)
        if self.training:
            y = self.dropout(y.unsqueeze(-1)).squeeze(-1)
        y = self.kernel.quantize_step_activation(y, "gelu")
        return self.kernel.step_output_linear(y, self.output_linear)


#############################
# 骨干
#############################
class QuantS4DBackbone(nn.Module):
    """S4D 骨干：线性编码器 + N 个残差块 + 块间激活量化。"""

    def __init__(
        self,
        d_input: int,
        d_model: int = 256,
        n_layers: int = 4,
        dropout: float = 0.2,
        prenorm: bool = False,
        lr: float = 0.001,
        cfg: QuantConfig = None,
        param_mode: str = "continuous",
        d_state: int = 64,
    ):
        super().__init__()
        self.cfg = cfg
        self.prenorm = prenorm
        self.d_model = d_model

        # 线性编码器（d_input=1 对应灰度像素 / tokenizer 的最后一维）
        self.encoder = QuantLinear(d_input, d_model, bias=True, cfg=cfg)

        # 编码器输出激活量化（形状 (B, H, L)，沿 H 轴）
        self.q_in = make_quantizer(
            cfg.bits_act, cfg, per_head=cfg.per_head, axis=1, name="backbone.in"
        )

        self.s4_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        self.q_blocks = nn.ModuleList()

        for _ in range(n_layers):
            self.s4_layers.append(
                QuantS4DLayer(
                    d_model,
                    d_state=d_state,
                    dropout=dropout,
                    transposed=True,
                    lr=min(0.001, lr),
                    cfg=cfg,
                    param_mode=param_mode,
                )
            )
            self.norms.append(QuantLayerNorm(d_model, cfg=cfg))
            self.dropouts.append(nn.Dropout1d(dropout))
            # 每个残差块输出后的激活量化（论文：除状态外激活 6-bit）
            self.q_blocks.append(
                make_quantizer(
                    cfg.bits_act, cfg, per_head=cfg.per_head, axis=1,
                    name=f"backbone.block{len(self.q_blocks)}",
                )
            )

        # true_quant 用：每层的输入激活量化器（layer0 用 q_in，其余用前一块 q_block）
        for i, layer in enumerate(self.s4_layers):
            layer.kernel.input_quantizer = (
                self.q_in if i == 0 else self.q_blocks[i - 1]
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入 (B, L, d_input)，输出 (B, L, d_model)。"""
        return self.forward_with_recurrence(x, None)

    def forward_with_recurrence(self, x: torch.Tensor, recurrence_fn=None):
        """与 forward 相同，但每层递推可由外部函数 `recurrence_fn(i, z)` 提供。

        `recurrence_fn` 返回 (B,H,L) 的 C 读出 y；层尾仍走 `layer.forward_with_y`。
        """
        x = self.encoder(x)                    # (B, L, d_model)
        x = x.transpose(-1, -2)                # (B, d_model, L)
        if self.cfg.quantize_activations and self._active(self.q_in):
            x = self.q_in(x)

        for i, (layer, norm, dropout, q_block) in enumerate(zip(
            self.s4_layers, self.norms, self.dropouts, self.q_blocks
        )):
            z = x
            if self.prenorm:
                z = norm(z.transpose(-1, -2)).transpose(-1, -2)

            if recurrence_fn is None:
                z, _ = layer(z)                # 量化递推 S4D
            else:
                y = recurrence_fn(i, z)        # 外部递推（B0/B1 kernel）
                z = layer.forward_with_y(z, y)

            if self.training:
                z = dropout(z)

            x = z + x                          # 残差

            if not self.prenorm:
                x = norm(x.transpose(-1, -2)).transpose(-1, -2)

            if self.cfg.quantize_activations and self._active(q_block):
                x = q_block(x)                 # 块输出激活量化

        return x.transpose(-1, -2)             # (B, L, d_model)

    #########################
    # 流式逐步前向（顺序递推 / 提前退出）
    #########################
    def prepare_for_inference(self):
        for layer in self.s4_layers:
            layer.kernel.prepare_for_inference()

    def reset_state(self, batch_size, device=None):
        for layer in self.s4_layers:
            layer.kernel.reset_state(batch_size, device)

    def select_active(self, keep):
        for layer in self.s4_layers:
            layer.kernel.select_active(keep)

    def forward_step(self, x_t: torch.Tensor, states=None) -> torch.Tensor:
        """输入 x_t (B, d_input)，输出 (B, d_model)。

        与整段 forward 逐步等价：encoder -> q_in -> 每层
        [prenorm] -> 递推层单步 -> [dropout] -> 残差 -> [postnorm] -> q_block。
        `states` 为每层固定状态 buffer 的列表（batch=1 CUDA Graph 用）；
        为空时保持原有行为。
        """
        if getattr(self.cfg, "segment_bits", None):
            raise RuntimeError(
                "segment_bits 按 token 位置分段，流式逐步推理暂不支持"
            )
        x = self.encoder(x_t)                                  # (B, H)
        if self.cfg.quantize_activations and self._active(self.q_in):
            x = self.q_in(x)

        for i, (layer, norm, dropout, q_block) in enumerate(zip(
            self.s4_layers, self.norms, self.dropouts, self.q_blocks
        )):
            z = x
            if self.prenorm:
                z = norm(z)

            state = None if states is None else states[i]
            z = layer.forward_step(z, state=state)             # (B, H)

            if self.training:
                z = dropout(z.unsqueeze(-1)).squeeze(-1)

            x = z + x
            if not self.prenorm:
                x = norm(x)

            if self.cfg.quantize_activations and self._active(q_block):
                x = q_block(x)

        return x

    @staticmethod
    def _active(quantizer) -> bool:
        """量化器是否需要执行（启用中，或校准观察中）。"""
        return quantizer.enabled or quantizer.observing


#############################
# 分类模型
#############################
class QuantS4DClassification(nn.Module):
    """量化版序列分类模型：骨干 + 均值池化 + 线性分类头。"""

    def __init__(
        self,
        d_input: int = 1,
        d_output: int = 10,
        d_model: int = 128,
        n_layers: int = 4,
        dropout: float = 0.1,
        prenorm: bool = False,
        lr: float = 0.001,
        cfg: QuantConfig = None,
        param_mode: str = "continuous",
        d_state: int = 64,
        streaming: bool = False,
        early_stop_strategy=None,
        debug: bool = True,
        record_history: bool = False,
    ):
        super().__init__()
        cfg = cfg if cfg is not None else QuantConfig()
        self.cfg = cfg
        self.prenorm = prenorm
        self.d_output = d_output
        self.d_model = d_model

        self.backbone = QuantS4DBackbone(
            d_input=d_input,
            d_model=d_model,
            n_layers=n_layers,
            dropout=dropout,
            prenorm=prenorm,
            lr=lr,
            cfg=cfg,
            param_mode=param_mode,
            d_state=d_state,
        )

        # 池化后激活量化（(B, H) 形状，沿 H 轴）
        self.q_head = make_quantizer(
            cfg.bits_act, cfg, per_head=cfg.per_head, axis=1, name="head"
        )

        # 线性分类头（权重 4-bit）
        self.decoder = QuantLinear(d_model, d_output, bias=True, cfg=cfg)

        # 流式推理（顺序递推 + 提前退出）状态；与 FP 模型 `Model` 对齐
        self.streaming = bool(streaming)
        self.true_quant = False
        self.early_stop_strategy = early_stop_strategy
        self.debug = bool(debug)
        self.record_history = bool(record_history)
        self._currrent_step = 0
        self._total_steps = 0
        self._pool_sum = None
        self._active_mask = None
        self._stop_step = None
        self._final_logits = None
        self._confidence_history = []

    #########################
    # 前向
    #########################
    def forward(self, x: torch.Tensor, early_stop: bool = True):
        """(B, L, d_input) -> (B, d_output) logits。

        `streaming=True` 时返回 `(logits, info)`，与 FP 模型
        `models/networks/s4d_classification.py` 的 `forward` 完全一致。
        """
        if self.streaming:
            return self._forward_stream(x, early_stop=early_stop)

        x = self.backbone(x)          # (B, L, d_model)
        x = x.mean(dim=1)             # 序列平均池化
        if self.cfg.quantize_activations and (self.q_head.enabled or self.q_head.observing):
            x = self.q_head(x)
        return self.decoder(x)

    def forward_with_recurrence(self, x: torch.Tensor, recurrence_fn):
        """整段前向，但 SSM 递推由外部 kernel 提供（B2 用）。"""
        feats = self.backbone.forward_with_recurrence(x, recurrence_fn)
        pooled = feats.mean(dim=1)
        if self.cfg.quantize_activations and self._active(self.q_head):
            pooled = self.q_head(pooled)
        return self.decoder(pooled)

    #########################
    # 量化相关工具
    #########################
    def calibrate_weights(self):
        """校准所有“与数据无关”的量化参数（SSM 矩阵、Linear/Conv/Norm 权重）。"""
        for layer in self.backbone.s4_layers:
            layer.kernel.calibrate_params()
            layer.output_linear[0].calibrate()
        self.backbone.encoder.calibrate()
        for norm in self.backbone.norms:
            norm.calibrate()
        self.decoder.calibrate()
        invalidate_weight_cache(self)

    def quantizers(self):
        """遍历所有量化器（便于统计/调试）。"""
        for m in self.modules():
            if isinstance(m, UniformQuantizer):
                yield m

    def mark_calibrated(self):
        """从 checkpoint 恢复后，把所有量化器标记为“已校准”。"""
        self.disable_true_quant()
        for q in self.quantizers():
            q.calibrated = True
        invalidate_weight_cache(self)

    def enable_true_quant(self, fixed_point_bits: int = 28):
        """把已校准的 fake 量化模型转换为 INT8 true-quant 推理（inference-only）。"""
        for layer in self.backbone.s4_layers:
            layer.kernel.enable_true_quant(fixed_point_bits=fixed_point_bits)
        self.true_quant = True
        return self

    def disable_true_quant(self):
        self.true_quant = False
        for layer in self.backbone.s4_layers:
            layer.kernel.disable_true_quant()
        return self

    def set_quantization(self, enabled: bool):
        """推理/训练时开量化；校准阶段关闭。"""
        set_quant_enabled(self, enabled)

    def set_observing(self, observing: bool):
        """校准阶段只让未校准的量化器收集统计量。"""
        set_observing(self, observing)

    #########################
    # 流式推理（顺序递推 + 提前退出）
    #
    # 与 FP 模型 models/networks/s4d_classification.py 的 streaming 分支一一对应：
    #   reset_state / forward_step / _step_compact / _forward_stream /
    #   forward_stream_ragged / forward_step_logits / forward_prefix_logits
    # 策略对象直接复用 policies/（只依赖 logits），因此量化 logits 无需改造策略。
    #########################
    @staticmethod
    def _active(quantizer) -> bool:
        return quantizer.enabled or quantizer.observing

    def enable_streaming(self, early_stop_strategy=None, debug: bool = True,
                         record_history: bool = False):
        """在已构建/已加载的模型上启用流式推理（用于 quant checkpoint 的部署）。"""
        self.streaming = True
        self.early_stop_strategy = early_stop_strategy
        self.debug = bool(debug)
        self.record_history = bool(record_history)
        self._currrent_step = 0
        self._total_steps = 0
        self._pool_sum = None
        self._active_mask = None
        self._stop_step = None
        self._final_logits = None
        self._confidence_history = []
        return self

    def prepare_for_inference(self):
        """流式推理前预热：缓存整数/伪量化后的权重与 SSM 参数。"""
        self.backbone.prepare_for_inference()

    def reset_state(self, batch_size, device=None, total_steps: int = 0):
        """重置流式状态（各层 h_0=0、池化和、退出掩码、策略状态）。"""
        if not self.streaming:
            raise RuntimeError("reset_state() 只在 streaming=True 时可用")
        if device is None:
            device = next(self.parameters()).device

        self.backbone.reset_state(batch_size, device)
        self._currrent_step = 0
        self._total_steps = int(total_steps or 0)
        self._pool_sum = torch.zeros(batch_size, self.d_model, device=device)
        self._active_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self._stop_step = torch.full(
            (batch_size,), -1, dtype=torch.int, device=device
        )
        self._final_logits = torch.zeros(batch_size, self.d_output, device=device)
        self._confidence_history = []

        if self.early_stop_strategy is not None and hasattr(
            self.early_stop_strategy, "reset"
        ):
            self.early_stop_strategy.reset(batch_size, self._total_steps, device)

    def _pooled_logits(self, t: int) -> torch.Tensor:
        """第 t 步（0-based）的 prefix-mean logits；含 q_head 激活量化。"""
        feats = self._pool_sum / (t + 1)
        if self.cfg.quantize_activations and self._active(self.q_head):
            feats = self.q_head(feats)
        return self.decoder(feats)

    def _step_compact(self, x_t: torch.Tensor, t: int) -> torch.Tensor:
        """ragged batching 用：在压缩后的 active batch 上执行一步。"""
        self._pool_sum.add_(self.backbone.forward_step(x_t))
        return self._pooled_logits(t)

    def forward_step(self, x_t: torch.Tensor):
        """单步推理：x_t (B, d_input) -> (logits, all_stop, info)。

        返回结构与 FP 模型一致：
            logits: (B, d_output)
            all_stop: bool（当前 batch 是否全部已退出）
            info: debug=True 时为 dict（prediction/confidence/should_stop/current_step/info）
        """
        if not self.streaming:
            raise RuntimeError("forward_step() 只在 streaming=True 时可用")

        batch_size = x_t.shape[0]
        device = x_t.device
        info = None

        if self._active_mask is None or self._active_mask.shape[0] != batch_size:
            self.reset_state(batch_size, device)

        self._pool_sum.add_(self.backbone.forward_step(x_t))
        logits = self._pooled_logits(self._currrent_step)

        if self.early_stop_strategy is not None:
            should_stop, info = self.early_stop_strategy.should_stop(
                logits, self._currrent_step, self._total_steps,
                return_info=self.debug,
            )
            newly_stopped = should_stop & ~self._active_mask
            self._final_logits[~self._active_mask] = logits[~self._active_mask]
            self._stop_step[newly_stopped] = self._currrent_step
            self._active_mask = self._active_mask | should_stop
        else:
            should_stop = torch.zeros(batch_size, dtype=torch.bool, device=device)

        self._currrent_step += 1
        all_stop = self._active_mask.all().item()

        if self.debug:
            probs = torch.softmax(logits, dim=-1)
            confidence, prediction = probs.max(dim=-1)
            if self.record_history:
                self._confidence_history.append(confidence.detach().cpu())
            return logits, all_stop, {
                "prediction": prediction,
                "confidence": confidence,
                "should_stop": should_stop,
                "current_step": self._currrent_step - 1,
                "info": info,
            }
        return logits, all_stop, None

    @torch.no_grad()
    def _forward_stream(self, x: torch.Tensor, early_stop: bool = True):
        """整段序列的流式前向：逐时间步 forward_step，可被策略提前结束。"""
        batch_size, length, _ = x.shape
        device = x.device
        self.reset_state(batch_size, device, total_steps=length)

        logits = None
        for x_t in x.unbind(dim=1):
            logits, all_stop, results = self.forward_step(x_t)
            if early_stop and all_stop:
                break

        if not self._active_mask.all():
            # 早退样本固定在退出时刻；未退出的样本固定在最后一步
            self._final_logits[~self._active_mask] = logits[~self._active_mask]
            self._stop_step[~self._active_mask] = self._currrent_step - 1

        if self.debug:
            probs = torch.softmax(self._final_logits, dim=-1)
            confidence, prediction = probs.max(dim=-1)
            return self._final_logits, {
                "prediction": prediction,
                "confidence": confidence,
                "stop_step": self._stop_step,
                "steps": self._stop_step + 1,
                "confidence_history": self._confidence_history,
            }
        return self._final_logits, None

    @torch.no_grad()
    def forward_stream_ragged(self, x: torch.Tensor, early_stop: bool = True,
                              sync_every: int = 1):
        """ragged batching：已退出样本从 active batch 移除，真实减少计算。"""
        batch_size, length, _ = x.shape
        device = x.device
        self.reset_state(batch_size, device, total_steps=length)

        active = torch.arange(batch_size, device=device)
        self._pool_sum = self._pool_sum[active]
        final = self._final_logits
        stop_step = self._stop_step
        prev_stop = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for t in range(length):
            if active.numel() == 0:
                break
            x_t = x[:, t] if active.numel() == batch_size else x[active, t]
            logits = self._step_compact(x_t, t)
            keep_final = ~prev_stop
            final[active[keep_final]] = logits[keep_final]

            if self.early_stop_strategy is not None:
                stop, _ = self.early_stop_strategy.should_stop(
                    logits, t, length, return_info=False
                )
            else:
                stop = torch.zeros(active.numel(), dtype=torch.bool, device=device)
            if not early_stop:
                stop = torch.zeros_like(stop)

            newly = stop & ~prev_stop
            stop_step[active[newly]] = t
            prev_stop = stop

            if sync_every > 1 and (t + 1) % sync_every != 0 and t != length - 1:
                continue

            keep = ~stop
            if not bool(keep.all()):
                active = active[keep]
                self._pool_sum = self._pool_sum[keep]
                self.backbone.select_active(keep)
                prev_stop = prev_stop[keep]
                if self.early_stop_strategy is not None and hasattr(
                    self.early_stop_strategy, "select_active"
                ):
                    self.early_stop_strategy.select_active(keep)

        if active.numel() > 0:
            stop_step[active] = length - 1

        self._currrent_step = length
        self._active_mask = torch.ones(batch_size, dtype=torch.bool, device=device)

        if self.debug:
            probs = torch.softmax(final, dim=-1)
            confidence, prediction = probs.max(dim=-1)
            return final, {
                "prediction": prediction,
                "confidence": confidence,
                "stop_step": stop_step,
                "steps": stop_step + 1,
                "confidence_history": self._confidence_history,
            }
        return final, None

    @torch.no_grad()
    def forward_step_logits(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, d_input) -> (B, L, d_output)：逐步递推的精确 logits（无策略）。"""
        batch_size, length, _ = x.shape
        self.reset_state(batch_size, x.device, total_steps=length)
        outputs = []
        for t in range(length):
            self._pool_sum.add_(self.backbone.forward_step(x[:, t]))
            outputs.append(self._pooled_logits(t))
        return torch.stack(outputs, dim=1)

    @torch.no_grad()
    def forward_prefix_logits(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, d_input) -> (B, L, d_output)：整段前向 + prefix mean 的 logits。

        与逐步路径数学等价（backbone 的 LN/GLU 都是逐位置运算），适合一次性
        dump 量化模型的早退轨迹；q_head 按 (B, H, L) 的 H 轴量化，与逐步路径一致。
        """
        feats = self.backbone(x)                      # (B, L, H)
        length = feats.size(1)
        denom = torch.arange(1, length + 1, device=feats.device,
                             dtype=feats.dtype).view(1, length, 1)
        prefix = feats.cumsum(dim=1) / denom
        if self.cfg.quantize_activations and self._active(self.q_head):
            prefix = self.q_head(prefix.transpose(-1, -2)).transpose(-1, -2)
        return self.decoder(prefix)

    def get_statistics(self):
        if self._stop_step is None:
            return {}
        stopped_mask = self._stop_step >= 0
        avg_stop_step = (
            self._stop_step[stopped_mask].float().mean().item()
            if stopped_mask.any() else -1
        )
        return {
            "avg_stop_step": avg_stop_step,
            "early_stop_ratio": stopped_mask.float().mean().item(),
            "stop_step": self._stop_step,
            "confidence_history": self._confidence_history,
        }

    #########################
    # 权重缓存失效
    #########################
    def train(self, mode: bool = True):
        if mode and getattr(self, "true_quant", False):
            raise RuntimeError("true_quant 只用于推理，不能进入 train()")
        super().train(mode)
        if mode:
            # 训练时权重会更新，必须丢弃 Q(W) 缓存
            invalidate_weight_cache(self)
        else:
            # eval 时预热推理缓存（流式推理尤其需要）
            self.prepare_for_inference()
        return self

    def load_state_dict(self, *args, **kwargs):
        result = super().load_state_dict(*args, **kwargs)
        invalidate_weight_cache(self)
        return result


#############################
# 从 FP checkpoint 构建
#############################
def infer_model_config(fp_state_dict: dict) -> dict:
    """从 FP state_dict 的键名/形状反推模型结构。"""
    d_model, d_input = fp_state_dict["backbone.encoder.weight"].shape
    d_output = fp_state_dict["decoder.weight"].shape[0]

    layer_ids = {
        int(k.split(".")[2])
        for k in fp_state_dict
        if k.startswith("backbone.s4_layers.")
    }
    d_state = fp_state_dict[
        "backbone.s4_layers.0.kernel.A_imag"
    ].shape[1] * 2

    return dict(
        d_input=d_input,
        d_output=d_output,
        d_model=d_model,
        n_layers=len(layer_ids),
        d_state=d_state,
    )


def build_quant_model(
    fp_state_dict: dict,
    model_cfg: dict = None,
    qcfg: QuantConfig = None,
    verbose: bool = True,
    streaming: bool = False,
    early_stop_strategy=None,
    debug: bool = True,
    record_history: bool = False,
) -> QuantS4DClassification:
    """由 FP state_dict 构建量化模型。

    步骤：
        1. 按 FP 键名构建同构模型（continuous 参数化）
        2. 加载 FP 权重
        3. 若需要 discrete/frozen，把连续参数物化为离散参数
        4. 校准 SSM 参数与非 SSM 权重
    """
    qcfg = qcfg if qcfg is not None else QuantConfig()
    model_cfg = model_cfg or infer_model_config(fp_state_dict)

    model = QuantS4DClassification(
        **model_cfg,
        cfg=qcfg,
        param_mode="continuous",   # 先按连续参数加载，再按需转换
        streaming=streaming,
        early_stop_strategy=early_stop_strategy,
        debug=debug,
        record_history=record_history,
    )

    missing, unexpected = model.load_state_dict(fp_state_dict, strict=False)

    # 只允许“量化器 buffer”缺失；其余缺失/多余都说明键名不匹配
    real_missing = [k for k in missing if not _is_quant_buffer(k)]
    if real_missing or unexpected:
        raise RuntimeError(
            f"checkpoint 与模型结构不匹配：missing={real_missing[:5]} unexpected={list(unexpected)[:5]}"
        )

    # 参数化转换
    if qcfg.param_mode != "continuous":
        for layer in model.backbone.s4_layers:
            layer.kernel.to_discrete_mode(freeze_a=(qcfg.param_mode == "frozen"))

    # 校准权重相关的量化参数（不需要数据）
    model.calibrate_weights()

    # 消融实验：完全跳过非 SSM 权重量化
    if not qcfg.quantize_weights:
        for module in model.modules():
            if isinstance(module, (QuantLinear, QuantConv1d, QuantLayerNorm)):
                module.weight_quantizer.bypass = True

    if verbose:
        print(f"[quant] 模型: {model_cfg}")
        print(f"[quant] 方案: {qcfg.describe()}")

    return model


def _is_quant_buffer(key: str) -> bool:
    """判断 state_dict 的缺失键是否只是量化器 buffer（允许缺失）。"""
    return any(
        key.endswith(suffix)
        for suffix in ("scale", "zero_point", "obs_min", "obs_max")
    )


#############################
# checkpoint 存取
#############################
def save_quant_checkpoint(
    model: QuantS4DClassification,
    path: str,
    meta: dict = None,
    training_state: dict = None,
):
    """保存量化模型（含量化参数与结构信息，可选训练状态）。

    `training_state` 用于断点续训，约定字段：
        optimizer : `optimizer.state_dict()`（Adam 动量）
        epoch     : 已完成的 epoch 数（续训从 `epoch` 之后继续）
        history   : 到当前为止的逐 epoch 记录列表
        rng       : `{"torch": ..., "cuda": [...]}`（torch RNG 状态）
        args      : 本次运行的 CLI 参数（可选，便于追溯）
    旧代码不传 `training_state` 时，保存格式与之前完全一致。
    """
    payload = {
        "model": model.state_dict(),
        "model_config": {
            "d_input": model.backbone.encoder.in_features,
            "d_output": model.d_output,
            "d_model": model.d_model,
            "n_layers": len(model.backbone.s4_layers),
            "d_state": model.backbone.s4_layers[0].n,
            "dropout": 0.0,          # 推理时已无意义
            "prenorm": model.prenorm,
        },
        "quant_config": model.cfg.to_dict(),
        "meta": meta or {},
    }
    if training_state:
        payload["training_state"] = training_state
    torch.save(payload, path)


def load_quant_checkpoint(
    path: str,
    map_location="cpu",
    with_training_state: bool = False,
    streaming: bool = False,
    early_stop_strategy=None,
    debug: bool = True,
    record_history: bool = False,
):
    """加载量化模型 checkpoint。

    map_location 可以是 "cpu" / "cuda" / "cuda:0"，模型会在加载完成后整体搬到该设备
    （不能直接把参数量化 buffer 混在两个设备上）。

    `with_training_state=True` 时返回 `(model, state)`；`state` 为保存时写入的
    `training_state`（缺失则为空 dict，调用方应回退为"只热启动权重"），并附带
    `state["meta"]`。默认行为仍只返回 model，与旧调用方兼容。
    """
    ckpt = torch.load(path, map_location="cpu")
    mcfg = ckpt["model_config"]
    qcfg = QuantConfig.from_dict(ckpt["quant_config"])

    model = QuantS4DClassification(
        **mcfg,
        cfg=qcfg,
        param_mode="continuous",
        streaming=streaming,
        early_stop_strategy=early_stop_strategy,
        debug=debug,
        record_history=record_history,
    )
    if qcfg.param_mode != "continuous":
        for layer in model.backbone.s4_layers:
            layer.kernel.to_discrete_mode(freeze_a=(qcfg.param_mode == "frozen"))

    _load_state_dict_with_buffers(model, ckpt["model"])
    model.mark_calibrated()

    if map_location is not None and map_location != "cpu":
        model = model.to(map_location)

    if with_training_state:
        state = dict(ckpt.get("training_state") or {})
        state.setdefault("meta", ckpt.get("meta") or {})
        return model, state
    return model


def _load_state_dict_with_buffers(model: nn.Module, state_dict: dict):
    """加载 state_dict，允许量化参数 buffer 的形状与初始值不同。"""
    own = model.state_dict()
    to_load = {}
    for key, value in state_dict.items():
        if key in own and own[key].shape != value.shape:
            # 量化参数（scale/zero_point）：直接替换 buffer
            module_path, _, attr = key.rpartition(".")
            module = model.get_submodule(module_path)
            setattr(module, attr, value)
        else:
            to_load[key] = value
    model.load_state_dict(to_load, strict=False)
