# 量化实验（Edge AI）

> 命名：本文的 FP / FP best.pth 指**原始 FP**（对应 FP-native / FP-fast 的权重来源）；
> 训练与 PTQ/QAT 的 fake 路径为 **quant-fake**；INT8 推理为 **quant-true**；
> 量化 dequant 权重 + FP32 状态为 **quant-fp32-state**（B2 起）。

复刻论文 **[Quantizing Small-Scale State-Space Models for Edge AI](https://arxiv.org/abs/2506.12480)**
（Zhao et al., 2025），作用对象是主仓 `experiments/<...>/best.pth` 里的 S4D 流量分类模型。

> 本目录已合并进 s4d 仓库，不再是独立工程：
> 数据/配置复用 `datasets/` 与 `engine/config.py`，指标复用 `engine/metrics.py`，
> checkpoint 键名与 `models/networks/s4d_classification.py` 完全一致。

```text
quant/                       # 量化库
├── fake_quant.py            # 均匀伪量化 + STE、复数量化、qGELU、状态裁剪
├── config.py                # QuantConfig：位宽/粒度/校准/参数化 + 分段位宽(segment_bits)
├── modules.py               # QuantLinear / QuantConv1d / QuantLayerNorm
├── recurrent.py             # 递推 S4D 核：量化 Ā/B̄/C/D、状态 x（支持分段位宽）
├── model.py                 # QuantS4DClassification（键名与主仓对齐）
├── data.py                  # 复用 datasets.dataloader 的数据加载
├── calibrate.py             # 静态校准
├── evaluate.py              # 精度/延迟/吞吐（复用 engine.metrics）
├── qat.py                   # QAT（STE + 梯度裁剪 + 三种参数化）
├── memory.py                # 权重/状态显存估算（分段时按平均状态位宽）
├── cli.py                   # 脚本共用的量化参数与策略构造
├── runtime.py               # 量化模型流式推理/提前退出运行时（QuantExitModel）
└── repo.py                  # 定位仓库根目录

scripts/quant/               # 入口
├── ptq_eval.py              # PTQ 评估（单策略 / 位宽扫描）
├── qat_train.py             # QAT 微调
├── diag_components.py       # 组件消融
└── quant_exit_eval.py       # 量化模型 + 提前退出评估

configs/quant/               # 策略文件（可被 PTQ / QAT 共用）
├── paper_w4a6.yaml
├── uniform8.yaml
└── segment_8_4.yaml         # 前 800 token 8-bit，其余 4-bit

tests/test_quant_smoke.py    # 单元 + 集成冒烟
tests/test_quant_early_exit.py  # 顺序递推 / 提前退出等价性测试
```

---

## 1. 环境

沿用主仓的 uv 虚拟环境（torch 1.13.1+cu116）：

```bash
cd /mnt/c/Users/Fsadness/Desktop/models/research/s4d
source .venv/bin/activate
```

---

## 2. 快速开始

### 2.1 冒烟测试

```bash
# 单元测试（秒级）
python tests/test_quant_smoke.py --unit-only

# 集成：加载 best.pth → FP 递推 → 校准 → PTQ → QAT 一步
python tests/test_quant_smoke.py --max-samples 16
```

### 2.2 PTQ

```bash
# 论文异构方案（W4A6，Ā 与 x 8-bit）
python scripts/quant/ptq_eval.py \
    --ckpt-dir experiments/new/s4d_classification/20261028_110942 \
    --preset paper --max-samples 256

# 统一位宽扫描
python scripts/quant/ptq_eval.py --ckpt-dir <exp> --sweep 16,8,6,4

# 组件敏感度（只量化 Ā / 状态）
python scripts/quant/ptq_eval.py --ckpt-dir <exp> --bits-a 8 --bits-state 8

# 策略文件（推荐：策略可复用、可记录）
python scripts/quant/ptq_eval.py --ckpt-dir <exp> \
    --quant-config configs/quant/segment_8_4.yaml
```

输出：终端表格 + 可选 `--out result.json`（含完整 `quant_config`、精度、延迟、显存）。

### 2.3 QAT

```bash
python scripts/quant/qat_train.py --ckpt-dir <exp> \
    --quant-config configs/quant/segment_8_4.yaml \
    --tag seg84 --epochs 2 --param-mode discrete
```

产物：`<exp>/quant_qat_<tag>/quant_best.pth` 与 `qat_report.json`
（含 `quant_config`、PTQ/QAT 精度、显存估算、训练历史）。

小比例数据微调（按类别分层抽样，每类至少 1 个）：

```bash
python scripts/quant/qat_train.py --ckpt-dir <exp> \
    --quant-config configs/quant/paper_w4a6.yaml --param-mode discrete \
    --train-fraction 0.05 --epochs 10 --batch-size 32 --eval-batch-size 128 \
    --num-workers 0 --max-eval-samples 0 --eval-every-epoch \
    --tag frac5
```

`--eval-every-epoch` 会在每个 epoch 后用 valid 集评估并写入 `history`；
最终指标仍在全量 test 集上计算。参考结果见
[docs/qat_data_fraction.md](qat_data_fraction.md)。

**断点续训**：每个 epoch 结束都会写 `<out_dir>/quant_epochN.pth`，其中除权重与量化参数外，
还包含 **Adam 动量、已完成 epoch 数、history 与 torch/CUDA RNG 状态**。中断后用
`--init-quant` 指向该文件即可原地接续（不再是从头热身）：

```bash
python scripts/quant/qat_train.py --ckpt-dir <exp> \
    --init-quant <exp>/quant_qat_<tag>/quant_epoch2.pth \
    --train-fraction 0.05 --epochs 2 --batch-size 8 --eval-batch-size 8 \
    --num-workers 0 --max-eval-samples 0 --eval-every-epoch --tag frac5
```

- `--epochs` 是**本次运行**的轮数：上例接着已完成的 2 轮再跑 2 轮，日志与文件名从 `epoch 3` 开始；
- checkpoint 文件名使用**全局 epoch 编号**，续训不会覆盖已有的 `quant_epoch1/2.pth`；
- `qat_report.json` 的 `history` 是拼接后的完整曲线，并记录 `resumed_from` / `start_epoch` / `total_epochs`；
- 旧版本保存的 checkpoint（没有 `training_state`）仍可加载，但会回退为“只热启动权重”，
  日志会明确打印 `Adam 动量: 缺失`；
- 优化器参数组不匹配（例如中途改了 `param_mode`）时只告警、不中断训练；
- 续训的首个 epoch 前会恢复 RNG，因此 `shuffle=True` 的采样顺序与连续训练一致。

### 2.5 推理缓存（PTQ / eval 加速）

静态校准之后，权重的伪量化结果 `Q(W)` 与输入无关。推理（`model.eval()` + `no_grad`）时
实现会自动缓存：

- `QuantLinear` / `QuantConv1d` / `QuantLayerNorm` 的 `Q(weight)`；
- 递推核的 `Q(Ā) / Q(B̄) / Q(C) / Q(D)`（`continuous` 模式下还省掉每批的 `exp/log` 离散化）。

缓存会在以下时机自动失效：

| 触发 | 原因 |
| --- | --- |
| `model.train()` | QAT 时权重每步更新 |
| `model.set_quantization(...)` / `set_observing(...)` | 量化开关/校准状态变化 |
| `calibrate_params()` / `calibrate_weights()` | 量化范围更新 |
| `model.load_state_dict(...)` | 权重被替换 |
| `torch.is_grad_enabled() == True` | 有梯度需求时不缓存 |

注意：**每步的状态 `x` 伪量化仍然无法缓存**（它随 token 变化），因此对 L=1600 的
递推路径，缓存只省掉"每批一次"的参数伪量化，占比很小；对 L=100/146 的短序列、
以及重复评估（PTQ 扫描、逐 epoch 评估）收益更明显。

手工清理缓存（一般不需要）：

```python
from quant.modules import invalidate_weight_cache
invalidate_weight_cache(model)
```

### 2.4 组件消融

```bash
python scripts/quant/diag_components.py --ckpt-dir <exp> --max-samples 32
```

---

## 3. 量化策略（两类混合精度）

### 3.1 按参数分组（论文默认）

`QuantConfig` 的位宽字段：

| 字段 | 含义 |
| --- | --- |
| `bits_a` | 离散状态转移矩阵 Ā（最敏感，PTQ 下限 8-bit） |
| `bits_b` / `bits_c` | 输入矩阵 B̄ / 输出矩阵 C |
| `bits_d` | 直通项 D |
| `bits_state` | 递推状态 x |
| `bits_act` | SSM 之外的激活（qGELU / Conv1D / GLU / 层输出 / 池化） |
| `bits_other` | 非 SSM 权重（encoder / decoder / LayerNorm / Conv1D） |

粒度 `per_head`、对称性 `symmetric`、校准 `static|dynamic`、QAT 参数化
`continuous|discrete|frozen` 同样在 `QuantConfig` 中。

### 3.2 按序列位置分段（本轮新增）

`segment_bits` 允许不同 token 位置使用不同的**运行时**位宽，例如"前 800 个 token
用 int8、后 800 个用 int4"：

```yaml
# configs/quant/segment_8_4.yaml（节选）
bits_state: 8          # 未被分段覆盖时的默认值
bits_act: 6
segment_bits:
  - {start: 0,   end: 800,  bits_state: 8, bits_act: 8}
  - {start: 800, end: null, bits_state: 4, bits_act: 4}
```

语义：

- `start` 含、`end` 不含，`end: null` 表示到序列结尾；
- 只覆盖**运行时量**（状态 x 与激活）；按参数分组的位宽（Ā/B̄/C/D/权重）仍由
  `bits_a…bits_other` 决定，因为它们与位置无关；
- 多段重叠时**后出现的覆盖先出现的**（方便写"默认 + 例外"）；
- 未覆盖的位置回落到 `bits_state` / `bits_act`；
- 显存估算按"每段长度加权平均"计算 state/sample。

命令行简写（等价于上面的 yaml）：

```bash
--segment-bits "0:800:8,800::4"        # 状态与激活都改
--segment-bits "0:400:a8,400::a4"      # 只改激活位宽
--segment-bits "0:400:s8"              # 只改状态位宽
```

实现上：默认位宽沿用原来的 `q_state` / `q_act_*` 量化器；只有"与默认不同"的位宽
才会额外创建量化器（`q_state_extra` / `q_act_extra`），因此**不配置分段时
state_dict 键名与旧版完全一致**。校准时这些额外量化器只在各自负责的区间/时间步
观察范围，因此 PTQ 与 QAT 都无需特殊处理。

### 3.3 策略优先级

`--quant-config`（yaml）< 命令行显式参数。布尔项用成对开关避免"默认值覆盖 yaml"：

```bash
--symmetric / --asymmetric     --per-head / --per-tensor
--dynamic / --static           --qgelu / --gelu
```

---

## 4. 实验流程（每个策略都从 FP 独立出发）

两类混合精度、PTQ/QAT 都遵循同一流程：

```text
FP best.pth
   │  build_quant_model（键名对齐，可直接 load）
   ├─ PTQ：权重校准 → 静态校准（valid 小批）→ 评估 → result.json
   └─ QAT：PTQ 起点 → 递推模式 STE 微调 → 评估 → quant_best.pth + qat_report.json
```

- 每个策略都是**独立一次** PTQ / QAT，互不共享量化参数；
- 产物用 `--tag`（QAT）或 `--out`（PTQ）区分，便于横向对比；
- `qat_report.json` / `result.json` 都写入完整 `quant_config`，可复现。

---

## 5. 已验证（CPU 小样本冒烟）

| 检查 | 结果 |
| --- | --- |
| 单元测试（含分段位宽解析/区间展开/序列化） | 全部通过 |
| PTQ `--preset paper`（8 样本） | FP 递推基线 100%；PTQ 25%（qGELU 未做 QAT，符合此前结论） |
| PTQ `--quant-config segment_8_4.yaml` | 正常跑通；`describe` 显示 `seg [0:800](a8/s8),[800:None](a4/s4)`；state/sample 131072B → 24576B（平均 6 bit） |
| QAT（1 batch，segment 策略） | 16 s 完成，loss 有限；`quant_best.pth` + `qat_report.json` 正常落盘 |
| checkpoint 往返 | `load_quant_checkpoint` 恢复 `param_mode=discrete` 与 `segment_bits`，前向形状正确 |

> 完整实验（全量测试集、多 epoch QAT）建议在更大显存机器上跑；
> 本仓 4 GB 显卡适合做策略可行性验证。

---

## 6. 已知限制

- **只量化递推模式**：卷积（FFT）路径未量化，论文的部署形态也是递推；
- **分段位宽作用于状态与激活**，不影响权重（权重没有"位置"维度）；
- **QAT 代价高**：L=1600 的逐步反传很慢，冒烟时用 `--max-train-batches` / `--batch-size 2~4`；
- **显存估算是常驻量**（权重 + 单样本状态），不含激活峰值；
- **qGELU 会显著掉点**（PTQ 阶段），需要 QAT 才能恢复，与论文一致；做"纯量化"对照请加 `--gelu`。

---

## 7. 与论文的对应关系

| 论文内容 | 实现 |
| --- | --- |
| II 节：均匀量化、有符号网格 | `UniformQuantizer` |
| II 节：99.999% 百分位校准 | `percentile` |
| II 节：per-tensor / per-head | `per_head` + `channel_axis` |
| II 节：对称 / 非对称 | `symmetric` |
| II 节：静态 / 动态校准 | `calibration` |
| II 节：复数量化共用 scale | `forward_complex` |
| II 节：qGELU | `qgelu` / `QGELU` |
| IV 节：状态裁剪 ±50 | `clip_state` |
| V 节：STE + 梯度裁剪 1000 | `qat.py` |
| V 节：三种参数化 | `param_mode` |
| V 节：异构位宽 W4A6 + Ā8/x8 | `paper_config()` / `configs/quant/paper_w4a6.yaml` |
| Table III：显存节省 | `memory.py` |
| Fig.2：单组件消融 | `scripts/quant/diag_components.py` |
| （扩展）按序列位置的混合精度 | `QuantConfig.segment_bits` |

---

## 8. 顺序递推与提前退出（量化模型）

与原始 FP 模型 `models/networks/s4d_classification.py` 的 `streaming=True` 分支同构，
量化模型提供 `reset_state / forward_step / forward_step_logits /
forward_prefix_logits / forward_stream_ragged`，并复用 `policies/` 的退出策略
（策略只依赖 logits，与量化无关）。

部署运行时与 CLI：

```python
from quant.runtime import load_quant_exit_model
m = load_quant_exit_model("quant_best.pth", family="conf-static",
                          params={"tau": 0.99, "patience": 2})
logits, info = m.predict(x)          # ragged batching
payload = m.evaluate(loader, split="test")
```

```bash
python scripts/quant/quant_exit_eval.py \
    --ckpt-dir <实验目录> --quant-ckpt <quant_best.pth> \
    --policy conf-static --policy-params '{"tau":0.99,"patience":2}' \
    --split test
```

限制：流式模式不支持 `segment_bits`，只支持 `calibration="static"`；full 与
streaming 的逐比特对齐需要 `deterministic_quant_inference()`（关闭 cudnn TF32）。
详见 [docs/quant_early_exit.md](quant_early_exit.md)。

### 8.1 batch=1 fast 量化模型（quant-fake + CUDA Graph）

`fast_exit/` 已扩展到 PTQ/QAT 量化模型：复用同一套 `GraphStepper`/`FastExitPolicy`
与 payload/CLI 约定，支持 early-exit / no-early-exit，batch=1 时相对 eager
streaming 约 **8.7—9.3×**。入口：

```bash
python scripts/quant/quant_fast_exit.py convert --source <exp> \
    --quant-ckpt <quant_best.pth> --no-early-exit \
    --out exports/fast/qat_noexit.pth --backend cuda_graph --device cuda
```

详见 [docs/quant_fast_exit.md](quant_fast_exit.md)。

### 8.2 quant-true 推理（Phase A）

推理时可用 `from quant.true_quant import to_true_quant; to_true_quant(model)`
把 SSM 递推核切到整数参考实现（A/B/state/C + Q28 requant）；PTQ/QAT 训练与
quant-fake 路径不变。CIC/Android × packet/compressed × 3 种量化共 12 个模型，
quant-true vs quant-fake test acc 最大 |Δ|=0.31pp；GELU/qGELU、早退、CUDA Graph 均可运行。
详见 [docs/true_quant.md](true_quant.md)。
