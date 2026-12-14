# Phase B B0/B1：quant-fp32-state / quant-fake vs quant-true 递推 kernel

> 范围：B0/B1 是 **kernel 级**对比（单层递推 + C 读出）。D / qGELU / 激活量化 /
> Conv1x1 / GLU / LN / decoder 仍由 PyTorch 执行；整网接入、CUDA Graph 与
> early-exit 属于后续 B2/B3，本轮未做。
>
> 命名：`quant-fp32-state` = 量化 dequant 权重 + FP32 状态（旧 `fp32 nofake`）；
> `quant-fake` = 同权重 + 每步状态 fake-quant；`quant-true` = int8 码/整数递推。
> 三者都使用**量化模型的权重与 tail**；原始 FP 路径是 FP-native / FP-fast。

## 1. 同骨架设计

一个 CUDA kernel 处理**一层、全序列 L**：

- **warp-per-(batch, head)**：`B·H` 个 warp；`lane n` 持有该 head 的第 n 个复状态；
- 状态/权重（或 int8 码）常驻寄存器；`C` 读出用 warp shuffle 归约（lane 0 写回）；
- 层间非线性/Conv/LN 在 Python 执行；每层 1 次 kernel launch（4 层共 4 次，而不是 320×4 次）。

同一骨架实现三种数据通路：

| 模式 | 数据通路 | 说明 |
|---|---|---|
| B0 `quant-fp32-state`（旧 `fp32 nofake`） | fp32 状态/权重 + clip ±50 | 量化模型内的 FP32 状态基线 |
| B0 `quant-fake`（旧 `fp32 fake`） | fp32 + 每步 fake-quant 状态（round/clamp/dequant） | 对应 fake 数学 |
| B1 `quant-true`（旧 `int8`） | int8 码状态/权重 + int32 累加 + QF requant + 饱和 | 真整数 |

### B1 的优化：乘子/零点折叠

把 per-head 的定点乘子与零点折叠进权重（kernel 外一次完成）：

```
ae = MA·(a - za),  be = MB·(b - zb),  bb = -be·zu,  cc = c - zc
num_r = ae_r·h_r - ae_i·h_i + be_r·u_code + bb_r      # 3 次 IMAD
num_i = ae_r·h_i + ae_i·h_r + be_i·u_code + bb_i
q = (num + 2^(F-1)) >> F;  q = clamp(q + z_h, qmin, qmax);  h = q - z_h
y = 2·(cc_r·h_r - cc_i·h_i) 经 warp 归约 · s_y             # 2 次 IMAD
```

- `F` 由 int32 安全上界自动选择（`|num| < 2^31`）：CIC packet `F=22`，pixel `F=21`；
- 相比不折叠版本（8 次 IMAD + 多次零点减法），B1 的 int8/FP 单步比从 2.7×/1.36×
  降到 **1.54×/1.065×**（packet B1/B32）；
- 与 `quant/recurrent.py` 的 Phase A 整数参考（Q28）同口径；kernel 与同 F 的
  Python 整数参考 **逐元素 0.0 误差**。

## 2. 编译与运行

```bash
bash quant/build_int_kernel.sh          # nvcc -arch=sm_86 -> quant/_int_kernel.so
python scripts/quant/int_kernel_eval.py \
    --source <exp> --quant-ckpt <quant_best.pth> \
    --data-dir <data> --batch-sizes 1,8,32 --device cuda
```

PTQ 用 `--ptq-json/--ptq-label/--fp-ckpt`；`--fixed-point-bits` 可强制 F（默认自动）。

## 3. Parity（首个样本、第一层、同 F 参考）

| 模型 | quant-fp32-state vs ref | quant-fake vs ref | quant-true vs ref |
|---|---:|---:|---:|
| CIC packet QAT | 7.4e-6 | 7.2e-7 | **0.0** |
| CIC packet PTQ | 3.2e-6 | 0.269（参考 fp32 顺序差异） | **0.0** |
| CIC pixel QAT | 1.2e-3（L=1600 累加顺序） | 1.4e-6 | **0.0** |

> quant-true 与同 F 整数参考逐元素一致；quant-fp32-state 的差异来自 CUDA/PyTorch 求和顺序与 1600 步
> 浮点累计，不影响精度/时延结论。

## 4. Kernel 级时延（RTX 3080，4 层递推合计）

“per-step”= 4 层×1 token 的 kernel 时间（不含 D/激活/Conv/LN/解码）。

### CIC packet QAT（L=320）

| B | quant-fp32-state ms/批 | quant-true ms/批 | quant-fp32-state µs/step | quant-true µs/step | **quant-true/quant-fp32-state** |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.414 | 0.637 | 1.29 | 1.99 | **1.54×** |
| 8 | 0.442 | 0.667 | 1.38 | 2.08 | **1.51×** |
| 32 | 0.942 | 1.004 | 2.94 | 3.14 | **1.07×** |

### CIC pixel QAT（L=1600）

| B | quant-fp32-state ms/批 | quant-true ms/批 | quant-fp32-state µs/step | quant-true µs/step | **quant-true/quant-fp32-state** |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.598 | 0.846 | 0.37 | 0.53 | **1.42×** |
| 8 | 1.192 | 1.283 | 0.75 | 0.80 | **1.08×** |
| 32 | 4.179 | 4.243 | 2.61 | 2.65 | **1.02×** |

### CIC packet PTQ-W4A6（L=320）

| B | quant-fp32-state µs/step | quant-true µs/step | **quant-true/quant-fp32-state** |
|---:|---:|---:|---:|
| 1 | 1.31 | 1.99 | **1.52×** |
| 8 | 1.40 | 2.04 | **1.45×** |
| 32 | 2.95 | 3.12 | **1.06×** |

### 读法

1. **B ≥ 8 时 quant-true 与 quant-fp32-state 优化程度相当**：pixel B=8 1.08×、B=32 **1.02×**；packet B=32 **1.07×**。
2. **B=1 仍是延迟受限**：quant-true 的 requant 依赖链更长，约 1.4—1.54×；与已往
   `int_kernel_bench` 的“B1 int8 更慢、B≥8 基本持平”结论一致。
3. 与 quant-fake 对比：quant-fake 相对 quant-fp32-state 约 1.07—1.23×，说明 quant-true 折叠后
   开销已低于每步 fake-quant 的 fp32 路径。
4. **3080 上没有 int8 逐元素 SIMD**，因此这里看到的是“quant-true ≈ quant-fp32-state”（B≥8），不是
   4×；要 3—4× 需 Orin ARM NEON / Cortex-M / x86 VNNI 的 int8 SIMD 路径。

## 5. 精度（F=22，CIC packet 全量 test）

| 模型 | quant-fake acc | quant-true acc (F=22) | Δpp |
|---|---:|---:|---:|
| PTQ-INT8 | 97.796 | 97.796 | 0.000 |
| PTQ-W4A6 | 95.131 | 95.592 | +0.461 |
| QAT-W4A6 | 94.259 | 94.464 | +0.205 |

F=22 相对 Phase A 的 Q28 只引入 ≤0.5pp 变化；B1 kernel 与同 F 参考完全一致。

## 6. 限制与下一步

- 本轮仅 kernel 级；**未接入整模型 forward / CUDA Graph / early exit**；
- int8 kernel 已支持可选 clip(±c)：`clip` 被换算为逐 head accumulator 阈值
  （`--clip` / backend.clip；0=关闭；默认 50 时本模型不触发；实测 `--clip 0.01`
  可生效且与参考 0.0 误差）；
- `NH ≤ 32`（当前模型 N=64）；`segment_bits` 不支持；
- 下一步 B2：把 B0/B1 kernel 接入 `QuantS4DClassification`（层间 tail 仍 PyTorch），
  测全模型时延/精度；B3：chunked kernel + CUDA Graph + early-exit/bucket。
