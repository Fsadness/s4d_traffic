# Phase B2：B0/B1 kernel 接入整模型

> B0/B1 是 kernel 级（`docs/int_kernel_b01.md`）；B2 把每层 SSM 递推替换为
> 自定义 CUDA kernel，层尾（D / qGELU / 激活量化 / Conv1x1 / GLU / LN / 池化 /
> decoder）仍由 PyTorch 执行。CUDA Graph 与 early-exit 属于 B3，本轮未做。

## 1. 接入方式

- `quant/model.py`：
  - `QuantS4DLayer.forward_with_y(u, y)`：用外部 C 读出 `y` 完成层尾；
  - `QuantS4DBackbone.forward_with_recurrence(x, recurrence_fn)`；
  - `QuantS4DClassification.forward_with_recurrence(x, recurrence_fn)`；
  - 默认 `forward` 路径不变（fake 仍为默认）。
- `quant/int_backend.py::CudaRecurrenceBackend(model, mode=..., clip=...)`：
  - `mode`：`int8` / `fp32_fake` / `fp32`（nofake）；
  - 自动提取每层参数、安全 F（int32 上界，cap 22）、可选 clip；
  - `forward_logits(x)` 跑整模型 forward。
- `scripts/quant/b2_eval.py`：fake vs backend 的整模型精度 + 时延（B=1/8/32）。

## 2. clip(±c) 选项

- int8 kernel 现在支持 **per-head clip**：`clip(±c)` 被换算成 accumulator 阈值
  `round(c/s_h·2^F)`；若超出 int32 或 `c<=0` 则视为“不启用”（int32 累加器不可能
  达到该阈值，状态本身由 qmin/qmax 饱和）。
- 配置入口：
  - `CudaRecurrenceBackend(..., clip=...)`（默认 `cfg.state_clip=50`）；
  - `scripts/quant/b2_eval.py --clip C`、`int_kernel_eval.py --clip C`；
  - `0` = 关闭；当前模型 clip=50 时 `clip_active_heads=0`（不触发）。
- 实测：`--clip 0.01` 时 `clip_active_heads=512`，kernel 与同 F 参考
  **int8 vs ref = 0.0**；准确率按预期下降（状态被硬裁到 ±0.01，256 样本 93.36%→12.5%），
  说明裁剪选项确实生效；默认 50 不改变精度。

## 3. 精度（test 全量，CIC packet）

| 模型 | fake | fp32（nofake） | fp32_fake | int8（F=22） |
|---|---:|---:|---:|---:|
| QAT-W4A6 | 94.26% | 95.75%（+1.49pp） | 94.36%（+0.10pp） | **94.67%（+0.41pp）** |
| PTQ-W4A6 | 95.13% | 97.80%（+2.67pp） | 94.98%（−0.15pp） | **95.44%（+0.31pp）** |

- `fp32_fake` 与 fake 基本一致（≤0.15pp），验证层尾/接入正确；
- `fp32`（去掉状态 fake-quant）反而更高（+1.5—2.7pp），说明 fake 状态量化是精度损失来源之一；
- `int8` 相对 fake +0.3—0.4pp（F=22 的 requant 舍入），与 Phase A 精度结论一致。

## 4. 整模型时延（RTX 3080，CIC packet L=320，no early exit）

`ms/批` 为完整模型一次 forward（4 层递推 + tail + 池化 + decoder），
`µs/step` = `ms/批 / L`（每 token 的全模型时间，整批），B=1 时即每样本。

### QAT-W4A6

| B | fake eager ms/批 | fp32 ms/批 | fp32_fake ms/批 | int8 ms/批 | int8/FP | int8 µs/step |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 673.27 | 4.211 | 4.291 | **4.887** | 1.16× | 15.27 |
| 8 | 682.12 | 4.320 | 4.546 | **4.997** | 1.16× | 15.61 |
| 32 | 686.75 | 5.591 | 5.672 | **5.809** | **1.04×** | 18.15 |

### PTQ-W4A6

| B | fake eager ms/批 | fp32 ms/批 | int8 ms/批 | int8/FP |
|---:|---:|---:|---:|---:|
| 1 | 604.43 | 4.034 | **4.614** | 1.14× |
| 8 | 618.42 | 4.028 | **4.621** | 1.15× |
| 32 | 706.02 | 5.377 | **6.083** | 1.13× |

说明：

- 相对 **fake eager 全模型**（~605—706 ms/批）约 **120—150×**，但 fake eager 是
  逐 step Python 路径；更公平的对照是 fake 整段 CUDA Graph（B=32 packet
  `2.30 ms/样本 = 73.5 ms/批`）→ B2 int8 约 **12.6×**；
- 相对 **FP recurrent PyTorch graph**（B=32 `0.620 ms/样本`）→ B2 int8
  `0.182 ms/样本`，约 **3.4×**（因为 B0/B1 是 persistent kernel，FP graph 仍是
  PyTorch 递推）；
- int8/FP（同为自定义 kernel）在 B=32 为 **1.04×（QAT）/1.13×（PTQ）**；
  B=1 为 1.14—1.16×；与 kernel 级结论一致（B≥8 接近持平）；
- 全模型下 tail（D/qGELU/Conv/GLU/LN/池化/decoder）占比已明显：B=1 时
  kernel-only FP 0.42ms vs 全模型 4.21ms，所以整模型比例比 kernel 级更接近 1。

## 5. 复现

```bash
bash quant/build_int_kernel.sh
python scripts/quant/b2_eval.py --source <exp> --quant-ckpt <quant_best.pth> \
    --data-dir <data> --split test --batch-sizes 1,8,32 --device cuda
```

PTQ 用 `--ptq-json/--ptq-label/--fp-ckpt`；`--clip` 可配；`--fixed-point-bits` 强制 F。

## 6. 限制与下一步（B3）

- B2 仅 eager 整模型；**未做 CUDA Graph、early-exit、bucket**；
- 层尾仍 PyTorch（D/qGELU/Conv/GLU/LN/池化/decoder），下一步可与 kernel 融合或
  用 batch CUDA Graph 覆盖；
- int8 kernel 仅支持 `NH ≤ 32`、static 校准、无 `segment_bits`；
- B3：chunked kernel（支持早退）+ CUDA Graph（B=1/8/32 与 bucket）+ 早退评估。
