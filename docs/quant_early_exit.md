# 量化模型的顺序递推与提前退出（quant early exit）

> 命名：本文写于 quant-true 之前，文中的 **FP 模型/FP 流式路径** 指原始 FP
> （对应 FP-native / FP-fast）；量化模型的 fake 路径为 **quant-fake**；
> quant-fp32-state / quant-true 是后续 B2/B5 的路径名。
>
> 目标：为量化模型补上与 FP 模型 `models/networks/s4d_classification.py` 的
> `streaming=True` 分支**同构**的顺序递推 / 提前退出能力，并复用 `policies/` 里的
> 退出策略（策略只依赖 logits，与是否量化无关）。
>
> 实现入口：`quant/model.py`（模型层）、`quant/runtime.py`（部署运行时）、
> `scripts/quant/quant_exit_eval.py`（评估 CLI）。

---

## 1. 设计

FP 模型的流式分支提供如下接口，量化模型逐一对齐：

| FP `Model`（streaming=True） | 量化 `QuantS4DClassification` | 说明 |
|---|---|---|
| `reset_state(B, device, total_steps)` | 同名 | 各层 `h_0=0`、池化和、退出掩码、策略状态 |
| `forward_step(x_t)` | 同名 | 单步：encoder→q_in→每层递推→q_block→pool→q_head→decoder |
| `_step_compact(x_t, t)` | 同名 | ragged batching 的单步（压缩后的 active batch） |
| `_forward_stream(x, early_stop)` | 同名 | 整段流式前向，可被策略提前结束 |
| `forward_stream_ragged(x, sync_every)` | 同名 | 已退出样本移出 batch，真实减少计算 |
| `forward_step_logits(x)` | 同名 | 逐步递推的精确 logits（无策略，dump 轨迹用） |
| `forward_prefix_logits(x)` | 同名 | 整段前向 + prefix mean 的 logits（轨迹用） |
| `get_statistics()` | 同名 | 平均退出步 / 早退比例 |
| `forward(x, early_stop=True)` | 同名 | streaming=True 时返回 `(logits, info)` |

量化特有的部分：

- 单步递推状态 `kernel._state` 是 **fake-quant 后的 complex64**（在量化网格上），
  与整段 forward 的循环体逐步等价；
- 单步的激活量化（qGELU 输出 / Conv1x1 输出 / GLU 输出 / 块输出 / 池化后）
  都复用同一组 per-head 静态量化器，与整段路径共享 scale/zero_point；
- `forward_step` 内 D 跳连、qGELU、Conv1x1/GLU 的算子顺序与整段
  `QuantS4DRecurrentKernel.forward` 完全一致；
- 推理前调用 `model.prepare_for_inference()` 预热 `Q(Ā/B̄/C)` / `Q(W)` 缓存。

## 2. 用法

### 2.1 模型级

```python
from quant.model import load_quant_checkpoint

model = load_quant_checkpoint(
    "quant_best.pth", map_location="cuda", streaming=True,
    early_stop_strategy=None, debug=True,
)
model.eval()
model.set_quantization(True)
model.prepare_for_inference()

logits, info = model.forward_stream_ragged(x, sync_every=8)
# logits: (B, d_output)，为退出时刻的 logits
# info: stop_step / steps / prediction / confidence
```

### 2.2 运行时（推荐部署入口，与 `early_exit/runtime.py` 对应）

```python
from quant.runtime import load_quant_exit_model

m = load_quant_exit_model(
    "quant_best.pth",
    family="conf-static",
    params={"tau": 0.99, "patience": 2},   # canonical 键，见 early_exit/config.py
)
logits, info = m.predict(x, mode="ragged", sync_every=8)
payload = m.evaluate(test_loader, split="test")
# payload["streaming"]: exit_acc / full_acc / avg_steps / p95_steps / work_pct / ...
```

### 2.3 CLI

```bash
python scripts/quant/quant_exit_eval.py \
    --ckpt-dir <训练实验目录> --quant-ckpt <quant_best.pth> \
    --policy conf-static --policy-params '{"tau":0.99,"patience":2}' \
    --split test --max-samples 256 --sync-every 8 \
    --out quant_exit_test.json
```

## 3. 语义与口径

- **退出时刻的 logits**：与 FP-native 一致，早退样本的预测固定在退出时刻，而不是循环
  最后一轮的 logits；
- **full 基线**：`forward_step_logits(x)[:, -1]`，即同一权重的逐步全长递推；
- **ragged batching**：`sync_every>1` 时每 k 步才做一次 device→host 同步与压缩，
  摊薄同步开销（代价是最多多算 k-1 步）；注意**平均步数下降 ≠ 延迟下降**：
  ragged 循环以“最慢样本”为准，只要还有样本走满 L，墙钟时间就是 L 步，
  因此部署时应同时看 `p95_steps`（`evaluate` 已输出）；
- **精度口径**：与 `quant/evaluate.py` 一致（量化开启、静态校准、eval 模式）；
- **策略复用**：`policies/` 里的 `none / conf-static / margin-static / combo-static /
  conf-annealed / conf-3stage` 直接可用，无需针对量化改造。

### 3.1 数值一致性（重要：cudnn TF32）

整段 forward 的 Conv1d(1x1) 是 `(B,H,L)` 形状的 GEMM，逐步 forward 是 `(B,H,1)`。
本仓库 GPU 环境默认 `torch.backends.cudnn.allow_tf32 = True`，两种形状的 TF32
舍入路径不同（实测 conv 差 ~1.5e-3）；该差异在 6-bit 激活量化处被放大成整步误差，
经过 4 层后 full/streaming 的 logits 最大差可达 **3.58**（真实 QAT checkpoint、
64 样本；argmax/精度仍完全一致：93.75% vs 93.75%，预测一致率 100%）。

**关闭 cudnn TF32 后，full 与 streaming 的 logits 逐比特一致（实测 max|d| = 0）。**

因此：

- 做一致性验证 / 轨迹复现时，用 `quant.runtime.deterministic_quant_inference()`：
  ```python
  from quant.runtime import deterministic_quant_inference
  with deterministic_quant_inference():
      logits_full = model_full(x)
      logits_stream, info = model_stream.forward_stream_ragged(x)
  ```
  或在 CLI 加 `--deterministic`；
- 若要复现既有 PTQ/QAT 全量评估的默认口径（TF32 on），不要改全局开关；
- **早退策略的标定与部署应使用同一数值口径**：若策略参数来自 full-trajectory
  （`forward_prefix_logits`，TF32 on），而部署走 streaming（TF32 路径不同），
  置信度分布会有偏移；建议用 `deterministic_quant_inference()` 统一，或直接用
  `QuantExitModel.evaluate` 的 streaming 轨迹标定。

### 3.2 与修改前离线评估（`exit_v3/quant_exit_20261212`）的一致性

修改前的评估流程是：`forward_prefix_logits` 导出轨迹 → `simulate_exit_fast`
离线回放 → `exit_grid.csv`。新实现提供了两种对等入口：

| 入口 | 轨迹来源 | 与旧结果的关系 |
|---|---|---|
| `QuantExitModel.evaluate_trace()` / `--trace-replay` | `forward_prefix_logits` + 离线回放 | **同口径，逐行一致** |
| `QuantExitModel.evaluate()` / 默认 CLI | 逐步 streaming（`forward_step`） | 部署路径，与旧离线结果有小幅差异 |

实测（CICIoT2022 / packet / QAT-w4a6，全量 test n=1951，conf-static@ε=0.5，
tau=0.999、patience=2、rho_min=0.2）：

| 口径 | full_acc | exit_acc | Δacc | mean steps | work |
|---|---:|---:|---:|---:|---:|
| 修改前旧评估（trace replay） | 94.26 | 93.80 | 0.461 | 163.3 | 51.02% |
| 新代码 `evaluate_trace`（TF32 默认） | **94.26** | **93.80** | **0.461** | **163.3** | **51.02%** |
| 新代码 streaming（TF32 默认） | 94.00 | 93.54 | 0.461 | 166.3 | 51.98% |
| 新代码 streaming（TF32 off） | 94.00 | 93.54 | 0.461 | 166.3 | 51.98% |

> 旧 `dump_split` 把 conf/margin 落盘为 **fp16**；`evaluate_trace` 默认
> `fp16_trace=True` 与之对齐（CLI 可用 `--trace-fp32` 关闭）。
> 若不做 fp16 舍入，同参数下平均步数会变成 166.4（vs 旧 163.3）——
> 这是“CLI 首次 trace-replay 与旧行差 3 步”的原因，而不是模型/策略差异。

**差异分解矩阵**（同一 checkpoint/策略/全量 test，只切换两个开关）：

| trace 口径 | full_acc | exit_acc | Δacc | mean steps | work |
|---|---:|---:|---:|---:|---:|
| TF32 on + fp16（旧默认） | 94.26 | 93.80 | 0.461 | 163.3 | 51.02% |
| TF32 on + fp32 | 94.26 | 94.00 | 0.256 | 166.4 | 52.00% |
| TF32 off + fp16 | 94.00 | 93.34 | 0.666 | 163.1 | 50.97% |
| TF32 off + fp32 | **94.00** | **93.54** | **0.461** | **166.3** | **51.98%** |
| streaming（TF32 on/off 相同） | **94.00** | **93.54** | **0.461** | **166.3** | **51.98%** |

结论：两个开关各自解释一部分差异，**没有隐藏 bug**：

1. **fp16 轨迹**（旧 `dump_split` 的落盘精度）把 163.3 步变成 166.4 步、
   exit_acc 从 93.80→94.00——因为 τ=0.999 附近 fp16 舍入（~5e-4）会改变
   “连续 patience 步超过阈值”的时机；
2. **cudnn TF32** 只影响整段 forward 的 `(B,H,L)` conv（full/trace 路径），
   使 full_acc 94.26→94.00；streaming 的 `(B,H,1)` conv 不受 TF32 影响，
   所以 streaming 开/关 TF32 结果完全相同；
3. 把 trace 也改成 **fp32 + TF32 off** 后，trace-replay 与 streaming 的
   full/exit/Δ/步数/work **完全一致**——说明其余差异只是 fp16 落盘与 TF32 路径。

结论：

1. **模型/forward 代码与修改前完全一致**：新 `forward_prefix_logits` 复现旧轨迹
   逐比特一致（pred 一致率 100%、max|Δconf|=0、full_acc 94.26%）。
2. **新 streaming 路径与旧离线 replay 不是逐比特一致，但量级一致**：Δacc 完全相同
   （0.461pp），绝对 acc 差 0.26pp、平均步数差 +3（work 差 +0.96pp）。原因：
   - 整段 conv1x1 与逐步 conv1x1 在 cudnn TF32 下形状不同（见 3.1）；
   - 即使用 TF32 off，prefix mean 用 `cumsum`、streaming 用逐步累加，浮点顺序不同，
     再被 6-bit 激活量化放大，导致少量样本的置信度/退出步变化。
3. 因此：**复现旧表用 `--trace-replay`；部署/标定策略用 streaming（或两种都跑并报告差值）**，
   不要交叉引用两者的绝对精度。旧评估结果本身仍然有效，只是它描述的是离线轨迹口径。

### 3.3 Pixel 量化模型的独立固定截断（特例）

Pixel 量化模型的前缀准确率**非单调**（先升后降，见表 6-5），按 ε 预算选点会直接落到
扫描下界 0.10L；因此论文对 Pixel 采用**独立协议**：

- **不做自适应早退**，只做固定截断；
- 在 **valid** 上扫描每步准确率，取 `T* = argmax_t valid_acc(t)`（首次最大，最小 T）；
- 在 **test** 上只评一次（`full_test` 与 `test@T*` 一起报，`delta = full - trunc`）。

旧结果由两个脚本产生，扫描网格不同：

| 模型组 | 旧脚本 | 网格 | 表 6-6 的 T* |
|---|---|---|---|
| PTQ pixel（INT8/W4A6） | `exit_v3/quant_exit_20261212` 的 `trunc_scan` | 0.10—0.99，步长 0.01 | 208 / 208 / 624 / 464 |
| QAT pixel | `exit_v3/audit_20261212/qat_pixel_special.py` | **逐 step 全扫描** | 130 / 865 |

新实现把两种口径都接进来（`quant/runtime.py`）：

```python
# 固定截断（任意 split）
model.evaluate_trunc(loader, steps=T, mode="trace"|"streaming")
# Pixel 特例：valid 选 T*，test 一次
model.evaluate_trunc_peak(valid_loader, test_loader,
                          mode="trace", grid="all"|"frac1pct")
```

CLI：

```bash
# QAT pixel（逐 step 扫描）
python scripts/quant/quant_exit_eval.py --ckpt-dir <exp> --quant-ckpt <quant_best.pth> \
    --trunc-peak --trunc-grid all --trunc-mode trace --split test

# PTQ pixel（旧 quant_exit 的 1% 网格口径；从 FP best.pth + PTQ JSON 重建）
python scripts/quant/quant_exit_eval.py --ckpt-dir <exp> \
    --ptq-json <exp>/quant_gelu/ptq_uniform.json --ptq-label uniform-A8 \
    --trunc-peak --trunc-grid frac1pct --trunc-mode trace --split test

# 部署口径（逐步 streaming）的固定截断
python scripts/quant/quant_exit_eval.py --ckpt-dir <exp> --quant-ckpt <...> \
    --truncate 130 --trunc-mode streaming --split test
```

实测复现（全量 valid/test）：

| 模型 | T* | full valid/test | valid@T* | test@T* | delta | 旧结果 | 对齐 |
|---|---:|---|---:|---:|---:|---|---|
| CI-pixel-QAT5pct-10ep | 130 | 41.00 / 40.85 | 54.95 | **56.74** | −15.89 | 130 / 56.74 / −15.89 | ✅ |
| AND-pixel-QAT5pct-ep1best | 865 | 9.86 / 8.59 | 11.41 | **11.04** | −2.45 | 865 / 11.04 / −2.45 | ✅ |
| CI-pixel-PTQ-int8（1% 网格） | 208 | 53.21 / 56.43 | 81.73 | **84.26** | −27.83 | 208 / 84.26 / −27.83 | ✅ |
| CI-pixel-PTQ-w4a6（1% 网格） | 208 | 37.56 / 40.44 | 78.30 | **79.65** | −39.21 | 208 / 79.65 / −39.21 | ✅ |
| AND-pixel-PTQ-int8 | 624 | — | 64.21 | **63.36** | −5.00 | 624 / 63.36 | 旧 trace 协议核对 |
| AND-pixel-PTQ-w4a6 | 464 | — | 42.79 | **41.49** | −12.50 | 464 / 41.50 | 旧 trace 协议核对 |

> 复现说明：
> - QAT pixel 两个模型、以及 CI-pixel PTQ-int8/W4A6，均由**新代码全量跑通**，
>   与旧 `qat_pixel_special_trunc.csv` / 表 6-6 逐项一致（含 T*/valid/test@T*/delta/work）；
> - AND-pixel PTQ 的 T*/test 数值由旧 trace 的 `frac1pct` 网格回放核对（与表 6-6 一致），
>   新 CLI 的 `--ptq-json` 路径按同一构建/校准/网格口径实现，可直接复跑（约 5—10 min/模型）；
> - 固定截断用 `mode="trace"` 复现旧表；部署时用 `--trunc-mode streaming` 评估逐步实现。

## 4. 限制

1. **不支持 `segment_bits`**：按 token 位置分段位宽依赖位置，流式逐步推理无法在不
   传位置的情况下选位宽；`forward_step` 会抛 `RuntimeError`。需要分段位宽时请用
   整段 `forward`。
2. **仅静态校准**：`calibration="dynamic"` 每步重算 scale，无法与流式状态机/常量
   缓存配合；流式部署请使用 `static`。
3. **仅推理**：流式路径假设 `eval()` + 量化开启（与 PTQ/QAT 评估一致）。
4. **fast_exit 折叠模型尚未覆盖量化**：FP-fast 的 batch-1 版本（`fast_exit/`，
  折叠 + CUDA Graph）当时只支持原始 FP 模型；量化版的折叠导出可作为后续工作。
5. `prenorm` 时 q_in/q_block 的位置与整段 forward 保持完全一致（逐 token 应用）。

## 5. 等价性测试

`tests/test_quant_early_exit.py`（CPU 秒级）覆盖：

- 流式逐步 logits == 整段 forward（末步）；
- `forward_prefix_logits` == `forward_step_logits`；
- ragged == dense（无策略时），且步数/stop_step 正确；
- 策略在第 4 步停止时 `stop_step/steps` 正确，退出 logits 固定在退出时刻；
- `segment_bits` 流式抛错；
- 量化 checkpoint 保存/加载后流式结果一致；
- `QuantExitModel.evaluate` 在 `none` 策略下 `exit_acc == full_acc`。

真实 checkpoint 的逐比特一致性测试是可选集成测试，默认跳过；设置环境变量后运行：

```bash
QUANT_EXIT_INTEGRATION_EXP=<训练实验目录> \
QUANT_EXIT_INTEGRATION_CKPT=<quant_best.pth> \
QUANT_EXIT_INTEGRATION_DATA=<data_dir> \
python tests/test_quant_early_exit.py -v
```

运行：

```bash
python tests/test_quant_early_exit.py -v
```
