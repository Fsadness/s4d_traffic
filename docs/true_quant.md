# quant-true（Phase A：推理参考实现）

> 命名：`quant-fake` = fake-quant 路径；`quant-true` = 本文的 INT8 true-quant；
> `quant-fp32-state` = 量化权重 + FP32 状态；原始 FP 路径为 FP-native / FP-fast。
>
> 范围：**只改推理**。PTQ 校准、QAT 训练、quant-fake 路径均保持不变；
> quant-true 在推理/早退评估/CUDA Graph 测试时由已校准 quant-fake 模型转换而来。
> Phase A 是 **PyTorch 整数参考实现**（正确性/精度优先），不是性能 kernel；
> CUDA 融合 int8 kernel 属于 Phase B（本轮未做）。

## 1. 开关与用法

```python
from quant.true_quant import to_true_quant
model = load_quant_checkpoint("quant_best.pth")   # quant-fake 模型
to_true_quant(model)                              # 切到 quant-true 推理
```

```bash
# 全量推理/精度对照
python scripts/quant/true_quant_eval.py --datasets cic_packet \
    --variants ptq_a8,ptq_w4a6,qat_w4a6 --split test --device cuda

# 早退评估
python scripts/quant/quant_exit_eval.py ... --true-quant

# CUDA Graph（no early exit）
python scripts/batch_graph_eval.py ... --kind qat --true-quant
```

- 支持 `GELU` 与 `qGELU`（true 路径不改变激活模块，只替换 SSM 递推核）；
- 支持 full forward / `forward_step` / `forward_step_logits` / `forward_prefix_logits`
  / `forward_stream_ragged`；
- `segment_bits`、dynamic 校准、非 static 校准会明确拒绝。

## 2. 转换内容（S4D 递推核）

fake 单步：

```
x_t = clip(A_q ⊙ x_{t-1} + B_q u_t, ±c)
x_t ← Q_h(x_t) = (clamp(round(x_t/s_h)+z_h) - z_h) s_h   # fp32 逐元素
y_t = 2 Re Σ C_q x_t
```

true 单步（integer codes + Q28 fixed-point requant）：

```
h_r/h_i ∈ Z^8             # 状态码
ã=a-z_a, h̃=h-z_h, ũ=U-z_u  # centered codes
xA_r = ã_r h̃_r - ã_i h̃_i     # A 路（对角，不求和）
num_r = M_A xA_r + M_B b̃_r ũ
h'_r = sat8( round(num_r / 2^F) + z_h )
y_t = (Σ (c̃_r h'_r - c̃_i h'_i)) · (2 s_c s_h)   # 每 head 一次 dequant
```

- `M_A = s_a·2^F`，`M_B = s_b s_u/s_h·2^F`，`F=28`（参考实现的高精度定点；
  硬件实现可用 Q15/Q31，需重新评估精度/溢出）；
- clip(±c) 并入整数 clamp/饱和；零状态 = `z_h`；
- D / qGELU / 激活量化 / Conv1x1 / GLU / LN / decoder **仍走 quant-fake/FP32 路径**
  （Phase A 只替换递推核，故称“递推层 true quant”）。

## 3. 精度：quant-fake → quant-true（test 全量）

| 数据集 | 结构 | 量化 | n | quant-fake acc | quant-true acc | Δpp | 预测一致率 |
|---|---|---|---:|---:|---:|---:|---:|
| CICIoT2022 | packet | PTQ-INT8 | 1951 | 97.796 | 97.9498 | +0.154 | 98.51% |
| CICIoT2022 | packet | PTQ-W4A6 | 1951 | 95.1307 | 95.2845 | +0.154 | 97.33% |
| CICIoT2022 | packet | QAT-W4A6 | 1951 | 94.2594 | 93.9518 | −0.308 | 98.56% |
| CICIoT2022 | compressed | PTQ-INT8 | 1951 | 98.3086 | 98.3086 | 0.000 | 99.80% |
| CICIoT2022 | compressed | PTQ-W4A6 | 1951 | 97.7447 | 97.9498 | +0.205 | 99.33% |
| CICIoT2022 | compressed | QAT-W4A6 | 1951 | 96.4121 | 96.4634 | +0.051 | 99.59% |
| Android | packet | PTQ-INT8 | 4656 | 78.5653 | 78.7156 | +0.150 | 95.21% |
| Android | packet | PTQ-W4A6 | 4656 | 72.6375 | 72.7234 | +0.086 | 95.94% |
| Android | packet | QAT-W4A6 | 4656 | 72.9811 | 72.7663 | −0.215 | 95.27% |
| Android | compressed | PTQ-INT8 | 4656 | 85.3308 | 85.2019 | −0.129 | 98.17% |
| Android | compressed | PTQ-W4A6 | 4656 | 81.6796 | 81.5507 | −0.129 | 97.92% |
| Android | compressed | QAT-W4A6 | 4656 | 77.2552 | 77.0189 | −0.236 | 97.53% |

**结论**：12 个模型全部 |Δacc| ≤ **0.31pp**；预测一致率 95.2%—99.8%。
转换本身没有引入系统性精度损失。

### 3.1 GELU / qGELU 支持

| 模型/激活 | quant-fake acc | quant-true acc | Δpp |
|---|---:|---:|---:|
| CIC packet PTQ-INT8 / GELU | 97.796 | 97.9498 | +0.154 |
| CIC packet PTQ-W4A6 / GELU | 95.1307 | 95.2845 | +0.154 |
| CIC packet QAT-W4A6 / GELU | 90.6714 | 90.6714 | 0.000 |
| CIC packet PTQ-INT8 / qGELU（显式） | 97.591 | 97.2322 | −0.359 |

两种激活均可跑通；绝对值差异来自“用 qGELU 校准的模型强行切 GELU”的校准错配，
不代表 true 路径问题（true 本身不改激活）。

## 4. 早退评估（quant-fake vs quant-true，CIC packet QAT，n=256）

policy: conf-static(tau=0.999, patience=2, rho=[0.2,1.0])

| 口径 | full_acc | exit_acc | Δacc | mean steps | work | latency |
|---|---:|---:|---:|---:|---:|---:|
| quant-fake | 93.75 | 92.97 | +0.78 | 167.3 | 52.29% | 67.6 ms/样本 |
| quant-true（Phase A 参考） | 93.75 | 92.97 | +0.78 | 168.5 | 52.65% | 78.3 ms/样本 |

早退语义/精度一致；quant-true 路径 Python 整数参考比 quant-fake 慢约 16%（Phase B 才做性能）。

## 5. CUDA Graph 单步时延（FP recurrent graph vs quant-true recurrent）

CIC packet，L=320，valid，no early exit，batch CUDA Graph：

| B | FP graph ms/样本 | FP per-step | quant-true graph ms/样本 | quant-true per-step | **quant-true/FP 单步比** |
|---:|---:|---:|---:|---:|---:|
| 1 | 14.065 | 43.95 µs | 66.417 | 207.55 µs | **4.72×** |
| 8 | 1.909 | 5.96 µs | 10.115 | 31.61 µs | **5.30×** |
| 32 | 0.620 | 1.94 µs | 4.411 | 13.78 µs | **7.10×** |

> 该比率是 **Phase A PyTorch int64 参考实现**，不是 int8 kernel 性能；
> 其中大量开销来自 Python 逐 step 循环与 int64 小算子。Phase B 的融合 int8
> kernel 目标是把比例降到 ~1.0—1.5×（递推层），需另测。

## 6. 限制

- Phase A 只替换 **SSM 递推核**；D/激活/Conv1x1/GLU/LN/decoder 仍 quant-fake/FP32；
- 定点乘子用 Q28 参考精度；真实硬件可用 Q15/Q31，需重新做精度/溢出评估；
- quant-true 路径只用于推理（`train()` 会显式拒绝）；
- PTQ/QAT 训练与 quant-fake 路径默认行为不变；所有旧测试/回归通过；
- 性能数据仅作“Phase A 参考实现”对照，不能当作 int8 加速结论。
