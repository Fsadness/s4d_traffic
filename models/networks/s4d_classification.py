"""S4D 分类网络：整段前向 + 可选流式推理（早退）。

state_dict 键名与历史 checkpoint 完全一致：

    backbone.encoder.{weight,bias}
    backbone.s4_layers.{i}.{D,kernel.*,output_linear.0.*}
    backbone.norms.{i}.{weight,bias}
    decoder.{weight,bias}

因此 conv 训练的权重可以直接加载到 `streaming=True` 的模型里做递推推理。

历史实现拆成了 `s4d_classification.py` 与 `s4d_recurrent_classification.py` 两个类，
二者除流式状态机外完全相同；这里合并为一个类，`streaming` 控制走哪条前向。
"""

import torch
import torch.nn as nn

from models.backbones.s4d_backbone import S4DBackbone


class Model(nn.Module):

    def __init__(
        self,
        d_input,
        d_output=10,
        d_model=256,
        n_layers=4,
        dropout=0.2,
        prenorm=False,
        lr=0.001,
        kernel_type='conv',
        streaming=False,
        early_stop_strategy=None,
        debug=True,
        record_history=False,
    ):
        super().__init__()

        if streaming and kernel_type != 'recurrent':
            raise ValueError(
                "streaming=True requires kernel_type='recurrent' "
                f"(got kernel_type={kernel_type!r})"
            )

        self.d_output = d_output
        self.d_model = d_model
        self.prenorm = prenorm
        self.streaming = streaming
        self.debug = debug
        # 逐步 confidence history 会每步触发 device->CPU 同步，默认关闭；
        # 只有显式做轨迹分析时才打开（--record-history）。
        self.record_history = bool(record_history)

        # Backbone
        self.backbone = S4DBackbone(
            d_input=d_input,
            d_model=d_model,
            n_layers=n_layers,
            dropout=dropout,
            prenorm=prenorm,
            lr=lr,
            kernel_type=kernel_type,
        )

        # Linear decoder
        self.decoder = nn.Linear(d_model, d_output)

        # Early stop strategy（仅在 streaming=True 时使用）
        self.early_stop_strategy = early_stop_strategy

        # 流式推理状态
        self._currrent_step = 0
        self._total_steps = 0
        self._pool_sum = None       # (B, d_model)，已累积的特征和
        self._active_mask = None    # (B,) Bool，True 表示已停止
        self._stop_step = None      # (B,) Int，每个样本停止的步数
        self._final_logits = None   # (B, d_output)
        self._confidence_history = []

    # ------------------------------------------------------------------
    # 推理准备
    # ------------------------------------------------------------------
    def prepare_for_inference(self):
        """缓存每层离散化后的 SSM 参数。"""
        self.backbone.prepare_for_inference()

    def train(self, mode=True):
        super().train(mode)
        if not mode:
            self.prepare_for_inference()
        return self

    # ------------------------------------------------------------------
    # 流式推理
    # ------------------------------------------------------------------
    def reset_state(self, batch_size, device=None, total_steps=0):
        if not self.streaming:
            raise RuntimeError("reset_state() is only available when streaming=True")

        self.backbone.reset_state(batch_size, device)

        self._currrent_step = 0
        self._total_steps = total_steps
        self._pool_sum = torch.zeros(batch_size, self.d_model, device=device)
        self._active_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self._stop_step = torch.full((batch_size,), -1, dtype=torch.int, device=device)
        self._final_logits = torch.zeros(batch_size, self.d_output, device=device)
        self._confidence_history = []

        # 策略状态必须按序列重置；否则同一 batch size 的后续 batch 会继承
        # 上一个 batch 的 count/stopped（早期实现的致命 bug）。
        if self.early_stop_strategy is not None and hasattr(
            self.early_stop_strategy, "reset"
        ):
            self.early_stop_strategy.reset(batch_size, total_steps, device)

    def forward_step(self, x_t):
        """单步推理。

        input:  x_t: (B, d_input)
        output: logits (B, d_output),
                以及 debug=True 时的附加信息（prediction / confidence / should_stop / ...）
        """
        if not self.streaming:
            raise RuntimeError("forward_step() is only available when streaming=True")

        batch_size = x_t.shape[0]
        device = x_t.device
        info = None

        # Check reset state
        if self._active_mask is None or self._active_mask.shape[0] != batch_size:
            self.reset_state(batch_size, device)

        # Forward step and pooling
        self._pool_sum.add_(self.backbone.forward_step(x_t))  # (B, d_model)

        # decoder
        logits = self.decoder(self._pool_sum / (self._currrent_step + 1))  # (B, d_output)

        # Early stop strategy
        if self.early_stop_strategy is not None:
            should_stop, info = self.early_stop_strategy.should_stop(
                logits, self._currrent_step, self._total_steps,
                return_info=self.debug,
            )

            # Update active mask
            newly_stopped = should_stop & ~self._active_mask
            self._final_logits[~self._active_mask] = logits[~self._active_mask]
            self._stop_step[newly_stopped] = self._currrent_step
            self._active_mask = self._active_mask | should_stop
        else:
            should_stop = torch.zeros(batch_size, dtype=torch.bool, device=device)
            info = None

        self._currrent_step += 1

        all_stop = self._active_mask.all().item()

        # Update confidence history（默认关闭：每步 .cpu() 会强制同步）
        if self.debug:
            probs = torch.softmax(logits, dim=-1)
            confidence, prediction = probs.max(dim=-1)
            if self.record_history:
                self._confidence_history.append(confidence.detach().cpu())
            return logits, all_stop, {
                'prediction': prediction,
                'confidence': confidence,
                'should_stop': should_stop,
                'current_step': self._currrent_step - 1,
                'info': info,
            }
        else:
            return logits, all_stop, None

    def _step_compact(self, x_t, t):
        """在压缩后的 active batch 上执行一步（ragged batching 用）。"""
        self._pool_sum.add_(self.backbone.forward_step(x_t))
        return self.decoder(self._pool_sum / (t + 1))

    @torch.no_grad()
    def forward_stream_ragged(self, x, early_stop=True, sync_every=1):
        """ragged batching：已退出样本从 active batch 中移除，真实减少计算。

        与 `_forward_stream` 的区别：后者为了保持 batch 形状，已退出样本仍参与
        backbone 计算，因此步数下降 ≠ 延迟下降。这里切片 SSM state、pool_sum
        与策略状态，退出样本不再计算；batch 会逐步缩小。

        `sync_every > 1` 时每 k 步才做一次 device->host 同步与压缩，把手写的
        per-step `.item()/.all()` 同步开销摊薄（代价是最多多算 k-1 步）。
        """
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
            # 已退出但尚未压缩的样本不再更新 final logits，保证“退出时刻”语义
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

            # 记录首次退出的步数；不在热循环里做 .any() 同步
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
                'prediction': prediction,
                'confidence': confidence,
                'stop_step': stop_step,
                'steps': stop_step + 1,
                'confidence_history': self._confidence_history,
            }
        return final, None

    def _forward_stream(self, x, early_stop=True):
        """整段序列的流式前向：逐时间步调用 forward_step，可被策略提前结束。"""
        batch_size, length, _ = x.shape
        device = x.device

        self.reset_state(batch_size, device, total_steps=length)

        for x_t in x.unbind(dim=1):
            logits, all_stop, results = self.forward_step(x_t)

            if early_stop and all_stop:
                break

        # Final logits
        if not self._active_mask.all():
            self._final_logits[~self._active_mask] = logits[~self._active_mask]
            self._stop_step[~self._active_mask] = self._currrent_step - 1

        # 注意：必须返回 `_final_logits`，而不是循环最后一轮的 `logits`。
        # 早退样本的预测应固定在退出时刻；否则 test.py 报的“早退精度”是错的。
        if self.debug:
            probs = torch.softmax(self._final_logits, dim=-1)
            confidence, prediction = probs.max(dim=-1)

            return self._final_logits, {
                'prediction': prediction,
                'confidence': confidence,
                'stop_step': self._stop_step,
                'steps': self._stop_step + 1,
                'confidence_history': self._confidence_history,
            }
        else:
            return self._final_logits, None

    def export_folded(self):
        """导出 batch=1 fast 模型所需的折叠常量。

        只读；要求 `eval()` / `prepare_for_inference()` 已经执行。
        """
        bb = self.backbone.export_folded()
        return {
            "backbone": bb,
            "decoder_w": self.decoder.weight.detach().clone(),
            "decoder_b": self.decoder.bias.detach().clone(),
            "d_model": int(self.d_model),
            "d_output": int(self.d_output),
            "n_layers": len(self.backbone.s4_layers),
        }

    def get_statistics(self):
        if self._stop_step is None:
            return {}

        stopped_mask = self._stop_step >= 0
        avg_stop_step = (
            self._stop_step[stopped_mask].float().mean().item()
            if stopped_mask.any() else -1
        )
        early_stop_ratio = stopped_mask.float().mean().item()

        return {
            'avg_stop_step': avg_stop_step,
            'early_stop_ratio': early_stop_ratio,
            'stop_step': self._stop_step,
            'confidence_history': self._confidence_history,
        }

    # ------------------------------------------------------------------
    # 前缀 logits（轨迹提取用）
    # ------------------------------------------------------------------
    def forward_prefix_logits(self, x):
        """(B, L, d_input) -> (B, L, d_output)：每步 prefix-mean 的 logits。

        对 `kernel_type='recurrent'` 与逐步 `forward_step` 数学等价：
        backbone 的 LayerNorm/GLU 都是逐位置运算，prefix mean 只是对位置维求平均。
        这条路径没有逐步 Python 循环与 device 同步，适合一次性 dump 轨迹。
        """
        feats = self.backbone(x)                      # (B, L, d_model)
        length = feats.size(1)
        denom = torch.arange(1, length + 1, device=feats.device,
                             dtype=feats.dtype).view(1, length, 1)
        prefix = feats.cumsum(dim=1) / denom          # (B, L, d_model)
        return self.decoder(prefix)                   # (B, L, d_output)

    @torch.no_grad()
    def forward_step_logits(self, x):
        """(B, L, d_input) -> (B, L, d_output)：逐步递推的精确 logits。

        与 `forward_step` 使用完全相同的算子与形状，但去掉策略判断、debug
        字典与每步 `.item()` 同步，因此适合一次性 dump 轨迹。
        """
        batch_size, length, _ = x.shape
        self.reset_state(batch_size, x.device, total_steps=length)
        outputs = []
        for t in range(length):
            self._pool_sum.add_(self.backbone.forward_step(x[:, t]))
            outputs.append(self.decoder(self._pool_sum / (t + 1)))
        return torch.stack(outputs, dim=1)

    # ------------------------------------------------------------------
    # 前向
    # ------------------------------------------------------------------
    def forward(self, x, early_stop=True):
        """(B, L, d_input) -> logits；streaming=True 时返回 (logits, info)。"""
        if self.streaming:
            return self._forward_stream(x, early_stop=early_stop)

        # 整段前向：平均池化 + 线性分类头
        x = self.backbone(x)          # (B, L, d_model)
        x = x.mean(dim=1)             # (B, d_model)
        x = self.decoder(x)           # (B, d_output)

        return x
