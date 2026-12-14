# Phase B7：全量 test 的 no_early_exit / conf-static 与 quant 时延比

范围：`CICIoT2022 + CrossPlatform-Android` × `{packet, compressed}`，`seed=0`；
`batch=1/8/32`；**test 全量**（CIC 1951、Android 4656 样本）。

模型与路径：

- **FP**：**FP-fast**（原始 FP + 折叠 chunk/bucket **CUDA Graph**，`FastBucketExitModel`）；
  不使用默认 eager FP，也不使用 FP-native。
- **quant**：PTQ-W4A6（PTQ+GELU）、PTQ-INT8（PTQ+GELU）、QAT-W4A6（QAT+qGELU）
  × `quant-fake` / `quant-true`，均走 bucket chunk 图。
- `no_early_exit` 为 `family=none` 跑满 `L`；`conf-static` 为预热门控前缀 +
  bucket chunk 早退。

测量：时延为每次**全量 test pass** 的逐 batch 同步计时平均（不计结果收集），
**3 次重复取中位数**；正确率/平均退出步数取第 1 次全量 pass。
完整表见 [b7_full_test.md](b7_full_test.md)（自动生成）与
[b7_full_test.csv](b7_full_test.csv)；时延比值见
[b7_noearly_ratios.csv](b7_noearly_ratios.csv)。

## 1. 全量结果要点

### 1.1 FP-fast（CUDA Graph）

| 数据集/表示 | 策略 | acc% | mean steps | B=1 ms | B=8 ms | B=32 ms |
|---|---|---:|---:|---:|---:|---:|
| CIC packet | no_early_exit | 98.82 | 320.0 | 26.199 | 3.817 | 1.467 |
| CIC packet | conf-static | 98.72 | 141.0 | 14.201 | 2.921 | 1.195 |
| CIC compressed | no_early_exit | 98.82 | 146.0 | 13.363 | 1.930 | 0.739 |
| CIC compressed | conf-static | 98.51 | 90.6 | 9.759 | 1.881 | 0.711 |
| AND packet | no_early_exit | 84.02 | 320.0 | 26.296 | 3.834 | 1.517 |
| AND packet | conf-static | 83.83 | 156.5 | 15.834 | 3.744 | 1.428 |
| AND compressed | no_early_exit | 85.67 | 146.0 | 13.351 | 1.940 | 0.761 |
| AND compressed | conf-static | 85.05 | 94.6 | 10.409 | 2.006 | 0.766 |

FP-fast noearly 的准确率与 FP trace full acc 一致（CIC 98.8211；Android
packet 84.0206、compressed 85.6744）；conf-static 的步数约为满 L 的
44%–65%，B=1 时延约降至 0.54–0.78×；B=8/32 收益较小。

### 1.2 quant no_early_exit（test 全量）

各 B 的 acc/步数/时延见 [b7_full_test.md](b7_full_test.md)。主要 noearly
准确率（B 间不变）：

| 模型 | CIC packet | CIC compressed | AND packet | AND compressed |
|---|---:|---:|---:|---:|
| PTQ-W4A6-fake | 94.77 | 97.85 | 72.70 | 81.34 |
| PTQ-W4A6-true | 95.13 | 97.69 | 72.59 | 81.31 |
| PTQ-INT8-fake | 97.69 | 98.36 | 78.80 | 85.09 |
| PTQ-INT8-true | 97.69 | 98.31 | 78.37 | 85.20 |
| QAT-W4A6-fake | 93.85 | 96.41 | 73.15 | 77.17 |
| QAT-W4A6-true | 94.26 | 96.87 | 72.90 | 77.17 |

注意：quant-fake 的运行时准确率与旧 fake 标定并不完全相同（例如
QAT-W4A6-fake CIC compressed 96.41 vs 旧标定 95.54；PTQ-W4A6-fake CIC
packet 94.77 vs 95.13）。旧 fake 标定轨迹与 runtime 的 custom fp32 kernel /
量化 chunk tail 路径不同；本轮报告的是 **runtime 全量实测**，旧标定仅用于
conf-static 参数。quant-true 的 full 准确率与 B32 重标定轨迹一致
（如 PTQ-W4A6 true CIC packet 95.13，QAT true CIC packet 94.26）。

### 1.3 conf-static 全量结果

conf-static 的准确率/步数在 B=1/8/32 间可能有小幅差异（TF32/批处理数值
路径，quant-fake 与 quant-true 均有），因此表中按每个 batch 分别给出；
典型如 CIC packet QAT-W4A6-fake：acc 93.34/93.39/94.26，步数约 164.5–164.9。
完整逐 B 数值见 [b7_full_test.md](b7_full_test.md)。

## 2. no_early_exit 时延比值

时延比值以 **FP-fast noearly** 为分母；`fake/FP`、`true/FP`、`true/fake`
均按同一数据集/表示、同一 batch 的 noearly 平均单样本时延计算。

4 个数据集/表示的平均：

| 量化 | B | fake/FP | true/FP | true/fake |
|---|---:|---:|---:|---:|
| PTQ-W4A6 | 1 | 0.165 | 0.176 | 1.064 |
| PTQ-W4A6 | 8 | 0.168 | 0.176 | 1.051 |
| PTQ-W4A6 | 32 | 0.145 | 0.150 | 1.034 |
| PTQ-INT8 | 1 | 0.164 | 0.177 | 1.083 |
| PTQ-INT8 | 8 | 0.165 | 0.178 | 1.082 |
| PTQ-INT8 | 32 | 0.146 | 0.152 | 1.044 |
| QAT-W4A6 | 1 | 0.167 | 0.180 | 1.078 |
| QAT-W4A6 | 8 | 0.169 | 0.181 | 1.069 |
| QAT-W4A6 | 32 | 0.148 | 0.154 | 1.037 |

逐数据集/表示的比值见 [b7_full_test.md](b7_full_test.md) 与
[b7_noearly_ratios.csv](b7_noearly_ratios.csv)：

- `fake/FP`：约 **0.14–0.18**（B=1/8），B=32 约 0.15；
- `true/FP`：约 **0.15–0.19**（B=1/8），B=32 约 0.15–0.16；
- `true/fake`：约 **1.03–1.10**，true 比 fake 慢 3%–10%。

这里的 FP 是 **FP-fast（CUDA Graph bucket/chunk）**；若换成 FP conv 全段
graph（B5 记录的另一种实现，B32 CIC packet 约 0.070 ms），分母会小很多，
量化/FP 比值会相应变大；本报告按用户指定的 FP-fast 口径统计。

## 3. 标定与参数

- FP：conf-static 参数沿用旧 FP `strategy_grid`；FP-fast 的 noearly 为满 L。
- PTQ-W4A6 / QAT-W4A6 fake：conf-static 沿用旧 `quant_exit_matrix_v2`；
- PTQ-W4A6 / QAT-W4A6 true：conf-static 使用 B6 的 B32 重标定；
- PTQ-INT8 fake：conf-static 沿用旧 `quant_exit_matrix_v2`（`PTQ-int8`）；
- PTQ-INT8 true：新增 B32 chunk 轨迹重标定（`scripts/quant/b7_calibrate_ptq_int8_true.py`），
  test Δ 分别为 CIC packet 0.36、CIC compressed 0.72、AND packet 0.06、
  AND compressed 0.67pp；完整参数见 [b7_full_test.csv](b7_full_test.csv) 的
  `params` 列。

PTQ-INT8 true 选中的 conf-static 参数：

| 数据集/表示 | tau | rho_min | 步数(b32) |
|---|---:|---:|---:|
| CIC packet | 0.999 | 0.30 | 157.36 |
| CIC compressed | 0.999 | 0.50 | 91.82 |
| AND packet | 0.900 | 0.10 | 160.24 |
| AND compressed | 0.950 | 0.50 | 95.40 |

## 4. 复现

```bash
# PTQ-INT8 true conf-static 标定
python scripts/quant/b7_calibrate_ptq_int8_true.py --trace-batch-size 32

# 全量 test：分别跑 FP / PTQ-W4A6 / PTQ-INT8 / QAT-W4A6
python scripts/quant/b7_full_test_eval.py --repeats 3 --only FP- \
  --out /root/tq_probe/b7_full_test_fp.json
python scripts/quant/b7_full_test_eval.py --repeats 3 --only PTQ-W4A6- \
  --out /root/tq_probe/b7_full_test_PTQ-W4A6.json
python scripts/quant/b7_full_test_eval.py --repeats 3 --only PTQ-INT8- \
  --out /root/tq_probe/b7_full_test_PTQ-INT8.json
python scripts/quant/b7_full_test_eval.py --repeats 3 --only QAT- \
  --out /root/tq_probe/b7_full_test_QAT.json
```

结果 JSON 在远端 `/root/tq_probe/b7_full_test_*.json`。
