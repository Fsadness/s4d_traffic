# FP-fast 的 batch / bucket CUDA Graph

> 目标：给 `fast_exit` 的 FP-fast 补充 batch>1 与 active-batch bucket graph，
> 复用现有 `FastS4DExitModel` / `FastExitPolicy` / chunk 图思路；并测 packet
> B=1/8/32 的 batch graph 与 bucket graph 表现。
>
> 命名：**FP-fast** = 原始 FP + 折叠 chunk/bucket graph；**FP-native** = 原始 FP +
> 原生 ragged；**quant-fake** / **quant-true** = 量化路径（见 README 命名约定）。

## 1. 实现（代码复用）

- **`FastExitPolicy`**：支持 `batch_size`（默认 1，保持旧 batch=1 行为），
  新增 `compact_()` / `load_active_from_()`，用于 bucket 压缩/切换。
- **`FastS4DExitModel`**：支持 `batch_size`；`_step_core()` 增加：
  - `x=`：直接传入当前 token（chunk 捕获时从 `x_chunk[:, j]` 取，不必每步拷 x_buf）；
  - `mask=False`：无 active mask 的快速前向（state 原地更新、不做 `where`）；
  - `logits_out/step_index`：把每步 logits 写入 `(B,T,d_out)` buffer；
  - `copy_state_from_()` / `compact_()`：bucket 间复制与 active 压缩。
- **`FastBucketExitModel`**（`fast_exit/bucket.py`）：
  - 每个 bucket 是一个 `FastS4DExitModel(batch_size=B)`；
  - 每个 bucket 捕获一张 **chunk graph**（`chunk_size=32` 步，含 mask-free 前向
    + 每步 logits 写入 `logits_buf`）；chunk 末用向量化 `conf-static` 判退
    （与 quant B4 同语义：run-length + soft/hard + first stop）；
  - 按最小可用 bucket 切换图；`buckets=(B,)` 即固定 batch，`buckets=1..32` 为
    active-batch 桶图；
  - 支持 `conf-static`（非 stable）与 `none`；其他策略仍用逐 step
    `FastS4DExitModel`。
- 原有 batch=1 的 `GraphStepper.predict` 路径不变；`tests/test_fast_exit.py` 保持通过。
- 新增 `scripts/fp_fast_bucket_eval.py`、`tests/test_fast_bucket.py`。

三种评估模式：
- **batch_noexit**：固定 B、policy=none，全段 chunk 图；
- **batch_exit**：固定 B、早退策略，但**不切 bucket**；
- **bucket_exit**：早退策略 + active batch 桶图。

## 2. 结果（packet；chunk=32；test 512 样本子集；FP-fast 策略沿用 B5 标定）

CIC 策略：`conf-static tau=.9995, n=1, rho_min=.25`；
Android 策略：`tau=.9, n=1, rho_min=.1`。

### CIC packet

| B | 模式 | latency ms/样本 | acc | mean steps |
|---:|---|---:|---:|---:|
| 1 | batch_noexit | 25.81 | 98.05% | 320.0 |
| 1 | batch_exit | **13.66** | 98.44% | 138.35 |
| 1 | bucket_exit | **13.66** | 98.44% | 138.35 |
| 8 | batch_noexit | 3.77 | 98.05% | 320.0 |
| 8 | batch_exit | 3.88 | 98.44% | 138.35 |
| 8 | bucket_exit | 3.78 | 98.44% | 138.35 |
| 32 | batch_noexit | 1.459 | 98.05% | 320.0 |
| 32 | batch_exit | 1.687 | 98.44% | 138.35 |
| 32 | bucket_exit | **1.417** | 98.44% | 138.35 |

- 全量 test（n=1951）B=32 bucket_exit：**1.170 ms/样本，acc 98.719%，mean steps 138.46**
（与 B5 FP-native 离线一致）。
- 等价性：B=8 bucket vs 逐样本 B=1 fast：`max_abs_diff=3.8e-6`，stop steps 完全一致。

### Android packet

| B | 模式 | latency ms/样本 | acc | mean steps |
|---:|---|---:|---:|---:|
| 1 | batch_noexit | 25.78 | 84.77% | 320.0 |
| 1 | batch_exit | **14.50** | 84.38% | 151.19 |
| 1 | bucket_exit | **14.56** | 84.38% | 151.19 |
| 8 | batch_noexit | 3.84 | 84.77% | 320.0 |
| 8 | batch_exit | 4.22 | 84.38% | 151.19 |
| 8 | bucket_exit | 4.08 | 84.38% | 151.19 |
| 32 | batch_noexit | 1.500 | 84.77% | 320.0 |
| 32 | batch_exit | 1.666 | 84.38% | 151.19 |
| 32 | bucket_exit | **1.364** | 84.38% | 151.19 |

- 全量 test（n=4656）B=32 bucket_exit：**1.358 ms/样本，acc 83.527%，mean steps 150.06**
（与 B5 FP-native 离线一致）。
- 等价性：`max_abs_diff=3.8e-6`，stop steps 一致。

## 3. 与 FP-native / 其他 FP 基线对比（CIC packet）

| 路径 | B=1 | B=8 | B=32 | 早退 |
|---|---:|---:|---:|---|
| FP-native（B5，未优化） | 188.49 | 44.74 | 13.37 | 是 |
| **FP-fast batch_noexit（本实现）** | 25.81 | 3.77 | 1.46 | 否 |
| **FP-fast bucket_exit（本实现）** | **13.66** | 3.78 | **1.42** | 是 |
| FP-fast 旧版 batch=1 | 17.6（122 步） | — | — | 是 |
| FP 全段 batch graph（recurrent，无早退） | 12.47 | 1.93 | **0.633** | 否 |
| FP 全段 batch graph（conv，无早退） | **0.515** | **0.107** | **0.070** | 否 |
| quant-true（B5，bucket graph） | 2.80 | 0.74 | 0.27—0.31 | 是 |

- FP-fast bucket 相对 FP-native：B1 **13.8×**、B8 **11.8×**、B32 **9.4×**；
  Android 对应 B1 **14.6×**、B8 **13.2×**、B32 **10.8×**。
- 但 FP-fast 仍是 PyTorch 级实现：B32 **1.42 ms/样本**仍慢于
  FP 全段 batch graph（recurrent）**0.633 ms**（约 2.2×）、quant-true **0.27—0.31 ms**（约 5×）、
  FP 全段 batch graph（conv）**0.070 ms**（约 20×）。
- 早退在 B=1 有效（13.66 vs 25.81，**1.89×**）；B=8/32 收益很小或没有：
  - B32 CIC：bucket 1.417 vs noexit 1.459（−2.9%）；Android bucket 1.364 vs noexit 1.500（−9.1%）；
  - B8 两者几乎相同（3.78 vs 3.77）；
  - `batch_exit`（固定 batch、不切 bucket）在 B8/32 反而更慢（1.687/4.22 等）：
    早退省下的行仍在固定 B 图里算，另有策略/压缩开销。
- 原因：早退 loop 要跑到 batch 内最后一个样本（p95 steps=320），active batch 缩小
  只在部分区间发生；chunk/policy/压缩开销 + FP-fast 每步 PyTorch 开销抵消了收益。
  FP-fast bucket 的意义是“把 FP 早退从 FP-native 的 188/45/13 ms 拉回
  13.7/3.8/1.4 ms”，而不是打败全段 graph 或 custom kernel。

## 4. 结论

1. **batch 与 bucket graph 已补齐且数值正确**（B=8 vs B=1 逐样本差 3.8e-6、stop 一致；
   full test 精度与 B5 FP-native 完全一致）。
2. **B=1 早退值得**（bucket 13.66 ms vs batch_noexit 25.81 ms）；**B=8/32 早退桶图
   几乎没有收益**，固定 batch graph（noexit）已更快。
3. **packet 上 FP 最优路径仍是无早退的全段 graph**：FP 全段 graph（conv，B32 0.070 ms）
   / FP 全段 graph（recurrent，0.633 ms）；早退 FP-fast（1.42 ms）只适合必须早退/按 token
   流式输出的场景。
4. FP-fast batch/bucket 仍是 PyTorch 级；若要在 FP 上同时拿到早退+低时延，需要
   FP 的自定义 kernel/更融合的 chunk graph（类似 B0/B1 的 int8 kernel 路线），
   或继续使用全段 batch graph。

## 5. 复现

```bash
python scripts/fp_fast_bucket_eval.py --dataset cic_packet \
    --data-dir /root/autodl-tmp/datasets/NetMamba \
    --batch-sizes 1,8,32 --latency-samples 512 --chunk-size 32 \
    --buckets 1,2,4,8,16,32 --full-eval --device cuda
```

## 6. 限制

- bucket chunk graph 目前只支持 `conf-static`（非 stable）与 `none`；其他策略走逐 step
  `FastS4DExitModel`（未做批量 bucket）。
- chunk=32；latency 为 512 样本子集；全量仅 B=32 bucket 评估。
- 未做预热门控前缀特殊处理（首个 chunk 已覆盖 prefix；理论可像 B5 那样把前缀单独
  一张图，但 FP-fast 未做）。
- 仅 packet；compressed/pixel 未测。
