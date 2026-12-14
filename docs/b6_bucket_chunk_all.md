# Phase B6：bucket chunk 的五类早退策略与固定截断

本阶段把 **bucket chunk 早退/截断** 从单一策略扩展到全部策略，并覆盖
`CIC + Android`、`pixel / packet / compressed` 输入表示与五种场景：

- `FP`
- `PTQ-W4A6+GELU`：`quant-fake`、`quant-true`
- `QAT-W4A6+qGELU`：`quant-fake`、`quant-true`

评测口径：`ε=0.5`，`seed=0`，统一 `chunk=32`；精度/步数为 **test 全量**；
时延为 test 子集（pixel 128、packet/compressed 256 样本）在 `B=1/8/32`
下的 **3 次重复中位数**。`FP` 使用 FP-fast bucket chunk；`quant-fake` 使用
quant-fake bucket chunk；`quant-true` 使用 int8 码/整数递推的 bucket chunk。
`quant pixel` 不进入主矩阵，只做特殊固定截断（`T*`）适配。

**结果表**：

- [docs/b6_results.md](b6_results.md)：两组延迟对比（标定最优 vs full；conf-static + 固定截断 vs full）
- [docs/b6_best_vs_full.csv](b6_best_vs_full.csv)：组 1 完整数据
- [docs/b6_conf_fixed_vs_full.csv](b6_conf_fixed_vs_full.csv)：组 2 完整数据
- [docs/b6_true_policies.csv](b6_true_policies.csv)：quant-true 五类自适应/截断的全部重标定参数与 valid/test 指标

## 1. 实现

### 1.1 共享 chunk 策略引擎

`policies/chunk_exit.py` 把逐 step 早退策略改写为 chunk 级执行：

- 支持 `conf-static / margin-static / combo-static / conf-annealed / conf-3stage`
  以及 `require_stable_pred`、`none`（no_early_exit）；
- 每类策略给出 `gate_len(t_min)=ceil(rho_min·L)-1`；`t<t_min` 走一张
  **prefix graph**，之后才按 chunk 执行；
- prefix 段只维护 `count=0` 与（stable 策略的）`prev_pred`，避免对整段
  前缀 logits 重复跑策略；
- `plan_chunk` 与逐 step `simulate_exit_fast` 在合成 logits 上对 5 类策略
  + stable + 3stage stable 全部 0 mismatch（chunk=32/7）。

### 1.2 FP-fast 与 quant bucket

- `fast_exit/bucket.py::FastBucketExitModel` 复用 `_step_core` 的 mask-free
  chunk graph 与 active-batch/bucket 切换，支持 5 类自适应与 `none`；
- `quant/int_backend.py::ChunkGraphEarlyExit` 使用同一套 `plan_chunk`，
  chunk 图仍为 policy-agnostic，只保存 `logits_buf`；支持 5 类自适应与 `none`；
- 固定截断按“截断后的输入长度 `L=T` + `family=none`”走 noearly bucket chunk，
  因此不需要单独的 fixed-trunc 内核；`quant pixel` 的 `T*` 也用同一路径；
- 默认 `chunk_size=32`（`ChunkGraphEarlyExit`/`ChunkedRecurrenceBackend`/FP bucket）。

### 1.3 标定来源

| 场景 | 5 类自适应 | 固定截断 | 说明 |
|---|---|---|---|
| FP | 旧 `strategy_sweep/strategy_grid.csv` | 旧 FP traces 按同协议补 T | 不重跑模型；只对旧参数做 valid 统计以选最优族 |
| PTQ-W4A6+GELU fake | 旧 `quant_exit_matrix_v2/exit_grid.csv` | 旧 `exit_grid.csv` | 复用旧标定 |
| QAT-W4A6+qGELU fake | 旧 `quant_exit_matrix_v2/exit_grid.csv` | 旧 `exit_grid.csv` | 复用旧标定 |
| PTQ-W4A6+GELU true | **重标定**，B32 chunk traces | **重标定** | 与运行时 full B=32 同路径 |
| QAT-W4A6+qGELU true | **重标定**，B32 chunk traces | **重标定** | 与运行时 full B=32 同路径 |
| quant pixel 特殊 | — | fake 用旧 `T*`；true 用 B32 重标定 `T*` | 主矩阵排除 pixel |

“标定最优策略”统一按旧/新标定协议：5 类中 `valid Δ≤0.5` 且
`valid mean_steps` 最小（次级按 `p95`）；若全部不可行则取 valid Δ 最小。
最终报告按需求只给两组延迟：**组 1 = 标定最优自适应 vs full**；
**组 2 = conf-static + 固定截断 vs full**。其它策略只用于选优，不在正文展开。

**quant-true 重标定的批次/数值一致性**：同一 PTQ-W4A6 CIC packet 模型上，
true chunk 轨迹在 trace batch=32 时 full acc=95.13%，batch=64 时 95.44%；
关闭 TF32 后 B32/B64 都为 94.98%。即 TF32 下该路径存在 batch 相关数值差异。
由于运行时全量验证使用 B=32，本次 true 重标定统一使用 **trace batch=32**，
使标定与运行时 full 对齐；量化模型权重/激活校准本身对 torch RNG 是确定的
（实测 seed 0/1/None 在 512 子集上一致）。

## 2. 结果摘要

完整数值见 [docs/b6_results.md](b6_results.md)。以下为关键结论。

### 2.1 组 1：标定最优自适应 vs full

- **FP**：6 个模型的最优族为 `conf-static`（4）、`margin-static`（AND pixel）、
  `conf-3stage`（CIC compressed）；B=1 加速 **1.26–1.94×**，B=8 **0.89–1.20×**，
  B=32 **0.99–1.20×**。B=8/32 时部分模型早退已慢于/no better than full。
- **quant**：16 个模型的最优族为 `conf-static`（7）、`margin-static`（6）、
  `conf-annealed`（2）、`conf-3stage`（1）；B=1 加速 **0.34–1.73×**，
  B=8 **0.22–1.10×**，B=32 **0.29–0.97×**。
  最优策略按 **步数** 选出，未必是时延最优：例如 PTQ-fake AND compressed
  选中 `conf-3stage`（B=1 6.73 ms vs full 2.26 ms，0.34×）；
  `conf-3stage` 的 chunk 内逐 token 规划带来明显 Python/同步开销。
  若以时延为部署目标，应在可行策略中另选时延最优，而不是直接取步数最优。

### 2.2 组 2：conf-static 与固定截断 vs full

**固定截断（noearly 截断输入）**

- FP 6 个模型：B=1 加速 **1.14–1.37×**，B=8 **1.14–1.35×**，B=32 **1.14–1.36×**；
  全量 noearly acc 与标定期望 **全部 0.00pp 偏差**。
- quant 主矩阵 16 个模型：固定 T 相对 full（L）大多更短（packet 151–301 / 320，
  compressed 122–133 / 146），B=1 加速 **1.00–2.59×**，B=8/B=32 约 **1.0–2.2×**；
  其中长序列 AND packet 的加速最大（约 1.6–2.6×）。
- quant pixel 特殊：B=1 加速 **1.41–8.90×**，且 `T*` 截断后的 test acc
  可以显著高于 full（例如 CIC PTQ true：79.55% vs full 39.83%，Δ=-39.7pp），
  这是 `T*` 按 valid 前缀峰值选取的结果，不是 ε=0.5 截断。

**conf-static**

- FP：B=1 加速 **1.26–2.12×**，B=8 **0.88–1.20×**，B=32 **0.95–1.20×**。
- quant：B=1 **0.72–1.47×**，B=8/B=32 多为 **0.45–1.10×**；在 packet/compressed
  的短序列上，conf-static 在 B=8/32 常慢于 full。原因：full 是单一
  noearly 满 L 图/少量 chunk，而 conf-static 要经过 prefix 图、chunk 切换、
  bucket 切换和策略 plan；大 batch 下这些固定开销大于少跑的步数收益。

### 2.3 固定截断的 no_early_exit 兼容性

固定截断在运行时全部以 `family=none` + 截断输入实现，**30/30 功能兼容**
（test 全量 B=32 实跑步数均等于 T）：

| 类别 | 数量 | 功能兼容 | 精度偏差 | 说明 |
|---|---:|---|---|---|
| FP（6 主矩阵） | 6 | 6/6 | 全部 0.00pp | 旧 trace 补 T；runtime noearly 与期望一致 |
| quant-true（8 主矩阵 + 4 pixel） | 12 | 12/12 | 全部 0.00pp | B32 重标定与运行时同路径 |
| quant-fake（8 主矩阵 + 4 pixel） | 12 | 12/12 | 9/12 在 0.5pp 内 | 3 个偏差：QAT-fake CIC packet -0.72pp、PTQ-fake AND pixel +0.60pp、QAT-fake CIC pixel +0.82pp |

fake 的偏差来自 runtime 的 quant-fake bucket chunk 使用 custom fp32 kernel +
量化 chunk tail，而旧 fake 标定轨迹来自旧的 eager/fake 路径；不是 noearly
截断逻辑的问题。若要求旧 fake 标定精度严格复现，需要让 fake 标定与 runtime
使用同一 kernel 重标定（本轮按约定复用旧 fake 标定，未重标定）。

### 2.4 旧 FP artifacts 的一致性说明

旧 FP 自适应结果（`strategy_sweep/strategy_grid.csv`）与旧 FP traces
（`exit_v3/traces/.../seed0`）不是同一套数值口径：例如
CIC pixel full acc 98.46% vs 98.82%，AND pixel 85.19% vs 84.90%，
AND compressed 84.64% vs 85.67%。因此本报告里 FP 组 1 的 `full acc`
（旧策略标定）与组 2 的 `fixed full`（旧 trace 补 T 时使用的 full）可能差
0.3–1.0pp；固定截断的 Δ 是相对于同一条 FP trace 的 full 计算的。
按约定没有重跑 FP 模型，也没有重新标定旧 FP 策略参数。

## 3. quant pixel 特殊固定截断

| 数据集 | 场景 | 旧 fake T* | true B32 T* | true 旧 B64 T* |
|---|---|---:|---:|---:|
| CIC | PTQ-W4A6 | 208 | 208 | 256 |
| CIC | QAT-W4A6 | 130 | 136 | 136 |
| AND | PTQ-W4A6 | 464 | 464 | 464 |
| AND | QAT-W4A6 | 865 | 1120 | 874 |

true 的 `T*` 与 true 固定截断 T 全部按 B32 重新扫描；fake 的 `T*` 与固定
截断 T 沿用旧标定。像素特例的 `T*` 在 valid 上前缀准确率首次峰值处，故
test Δ 为负是正常现象（截断后更好），不应与主矩阵 ε=0.5 的截断混淆。

## 4. 复现

```bash
# quant-true 重标定（B32 traces；输出含 5 类 + trunc；pixel T* 另存）
python scripts/quant/b6_calibrate_true.py --trace-batch-size 32 \
  --out /root/tq_probe/b6_true_calib_b32.json

# 汇总 FP/fake 旧标定、补 FP 固定截断、合并 true；并选出 best
python scripts/quant/b6_prepare_calib.py \
  --true-calib /root/tq_probe/b6_true_calib_b32.json \
  --out /root/tq_probe/b6_calibration_b32.json

# 全量测时延 + 固定截断全量 noearly 兼容性
python scripts/quant/b6_all_eval.py \
  --calib /root/tq_probe/b6_calibration_b32.json \
  --chunk-size 32 --batch-sizes 1,8,32 --repeats 3 \
  --packet-latency-samples 256 --pixel-latency-samples 128

# full（noearly 满 L）基线时延
python scripts/quant/b6_full_baseline.py --chunk-size 32 \
  --batch-sizes 1,8,32 --repeats 3 \
  --packet-latency-samples 256 --pixel-latency-samples 128

# 单元测试（共享策略语义）
python -m unittest tests.test_chunk_policy
```

结果 JSON 位于远端 `/root/tq_probe/b6_runtime*.json`、`b6_full_baseline.json`；
本次的汇总 CSV/表已提交到 `docs/`。
