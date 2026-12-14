# 加速推理技术报告：从原始模型到 FP/quant-true CUDA Graph 与批量早退

> 范围：训练/微调完成后的 FP 模型、PTQ/QAT 量化模型，以及提前退出（early-exit）
> 评估完成后的策略；**只改变推理执行，不改变训练目标、不改权重、不重新训练**。
> 重点覆盖三部分：FP CUDA Graph、quant-true 的整数化/降级操作、以及批处理下的
> early-exit bucket graph。

## 0. 摘要

本仓库的加速推理可以看成四层叠加：

1. **数值层**：FP 保持 `FP32` 递推，但把权重/状态折叠成静态常量；quant-true 把
   SSM 递推核从 fake-quant/FP32 降成 int8 码 + int32 累加 + 定点 requant。
2. **执行层**：FP-fast 把递推拆成扁平常量模型；batch=1 用单步 CUDA Graph，
   noearly 可用整模型 CUDA Graph；quant 用融合的 int8 kernel 与 chunk kernel。
3. **策略层**：早退策略（conf-static 等 5 类）从逐 step Python 比较改为 GPU tensor
   计算；batch=1 时策略直接进单步 graph；batch>1 时把策略移到 chunk 边界。
4. **批处理层**：用 `1/2/4/8/16/32` 的 bucket + `chunk=32` 的静态图承载
   “同批样本退出步不同”的动态性；chunk 末压缩 active 样本并切换 bucket。

核心路径与命名：

| 路径 | 含义 | 关键实现 |
|---|---|---|
| **FP-native** | 原始 FP + 原始 ragged 早退 | `Model.forward_stream_ragged` |
| **FP-fast** | 原始 FP + 折叠 chunk/bucket CUDA Graph | `FastS4DExitModel` / `FastBucketExitModel` |
| **quant-fake** | 量化权重 + fake-quant 状态/激活 | `QuantS4DClassification` / `quant-fake` kernel |
| **quant-fp32-state** | 量化 dequant 权重 + FP32 状态（无状态 fake） | `fp32_state` |
| **quant-true** | 量化码 + 整数状态递推 | `int8` kernel（Phase B）/ Q28 参考（Phase A） |

实测上，FP-fast 的 bucket 路径把 batch=1 的 FP 早退从 FP-native 的
188.5 ms/样本降到 13.66 ms/样本（CIC packet，B5 bucket_exit）；batch=32
的 bucket 从 13.37 降到 1.42 ms。单步 `FastS4DExitModel` 路径的 B=1
packet 约 17.6 ms（122 步），pixel 约 132 ms（960 步）。
quant-true 在整网/PyTorch 级运行时相对 quant-fake 慢约 3%–10%（B7），但相对
PyTorch 级 FP-fast 约快 5–7 倍（B7）；若使用 FP conv 全段 CUDA Graph，则 FP
本身可到 0.070 ms/样本（B32，CIC packet），这是另一种“只做 noearly 的整模型图”
基线。后文会明确区分这些口径。

---

## 1. 起点：原始模型、早退标定与加速流水线

### 1.1 原始模型

加速推理的输入不是某个特殊“加速模型”，而是训练/微调阶段正常产出的东西：

- **FP**：实验目录中的 `best.pth`（键名与历史 checkpoint 一致）和 `config.yaml`；
  原始模型 `Model` 在 recurrent 模式下用逐步递推做流式推理。
- **PTQ**：FP checkpoint + 量化配置，例如：
  - `quant_gelu/ptq_paper_w4a6.json`，run 标签 `paper_w4a6`；
  - `quant_gelu/ptq_uniform.json`，run 标签 `uniform-A8`（PTQ-INT8）。
  先用 valid 数据做静态权重/激活/状态校准，得到 quant-fake 模型。
- **QAT**：`quant_qat_paper-w4a6/quant_best.pth` 等 QAT checkpoint；训练阶段
  已经完成，推理时直接加载并关闭观察。
- **早退评估结果**：提前退出策略是在 valid 轨迹上离线标定的参数
  （`exit_policy.json`、矩阵 CSV、或 `b6_calibration_b32.json` 中的 `params`），
  不是新的网络权重。

因此加速转换的入口有两种：

```python
# 原始 FP exp_dir 或带 exit_policy.json 的 early_exit bundle
convert_fast_model(exp_dir, "fast_model.pth", policy_json=..., backend="cuda_graph")

# quant：PTQ/QAT 模型 + 量化后端
model = load_quant_checkpoint("quant_best.pth")
backend = ChunkedRecurrenceBackend(model, mode="int8", chunk_size=32)
```

### 1.2 离线早退策略标定（不改权重）

早退策略在 **valid 集** 上标定，test 只评一次；模型权重保持不变。

1. 对每个样本/每个 token 记录 `conf`、`margin`、`pred`、`correct` 等轨迹指标
   （FP 用原始 trace；quant 用 quant-fake/true 轨迹）。
2. 对 `conf-static / margin-static / combo-static / conf-annealed / conf-3stage`
   五类策略的候选参数网格逐一模拟退出，得到 valid 准确率损失与平均步数。
3. 过滤 `valid Δacc ≤ ε`（本仓库主实验取 `ε=0.5`），选择 **valid mean steps
   最小**（同分按 p95）的策略；若全部不可行则取 valid Δ 最小。
4. 输出策略参数（`family`、`tau`、`patience`、`rho_min/rho_max` 等）以及
   `gate_len = ceil(rho_min·L)-1`。`conf-static` 的典型参数是
   `tau`、`patience`、`rho_min`；其余族增加 margin、退火阈值或三段阈值。

FP、quant-fake 的标定可复用历史结果；quant-true 使用与运行时同路径的 B32
chunk 轨迹重标定（B6/B7）。`quant pixel` 不进入主矩阵，只按 valid 前缀准确率
峰值选固定截断 `T*`。

### 1.3 三条加速路径

```text
                     ┌─ FP ──► export_folded / payload ──► FastS4DExitModel ──► 单步 CUDA Graph (batch=1)
 原始训练/微调模型 ──┤                                      └► FastBucketExitModel ──► bucket chunk Graph
                     │
                     └─ PTQ/QAT ──► quant-fake 模型 ──► GraphStepper（batch=1 fast）/ ChunkGraph（bucket）
                                      └─► true quant lowering（int8 kernel / int32 累加）
```

早退策略只在推理阶段注入：

- batch=1：策略进单步 graph（`FastExitPolicy`），host 循环回放；
- batch>1：策略不进 chunk graph，在 chunk 末对 `logits_all` 统一做 `plan_chunk`；
- 固定截断 / no_early_exit：`family="none"`，直接跑满（或截断到 T 后跑满）
  bucket chunk 图。

### 1.4 命名与代码位置

| 文件 | 作用 |
|---|---|
| `fast_exit/convert.py` | 原始 FP -> payload；`export_folded` 的落盘 |
| `fast_exit/model.py` | FP-fast batch=1 扁平模型、`_step_core`、固定 buffer |
| `fast_exit/graph.py` | batch=1 单步 CUDA Graph 捕获/回放/fallback |
| `fast_exit/policy.py` | GPU 侧早退策略 `FastExitPolicy` |
| `fast_exit/batch_graph.py` | noearly 全模型固定 `(B,L)` CUDA Graph |
| `fast_exit/bucket.py` | FP-fast 的 batch/bucket chunk graph |
| `fast_exit/quant_model.py` | quant-fake 的 batch=1 fast（复用 `GraphStepper`） |
| `quant/int_backend.py` | quant 整网 backend、chunk kernel、bucket graph |
| `quant/int_kernel.py` / `int_kernel.cu` | B0/B1 int8/fp32 kernel |
| `policies/conf_step_exit.py` | 离线逐 step 策略与模拟退出 |
| `policies/chunk_exit.py` | chunk 级策略引擎（5 类 + prefix gate） |

---

## 2. FP CUDA Graph

FP 的加速分成三种形态，目的不同：

| 形态 | 输入长度 | 是否早退 | 用途 |
|---|---|---|---|
| `BatchGraphModel`（全模型图） | 固定 `(B,L)` | 否 | noearly 基准；FP conv/recurrent 整段最快 |
| `FastS4DExitModel`（batch=1 单步图） | 任意 L，逐 step 回放 | 是（token 级） | batch=1 早退；B5 FP-fast |
| `FastBucketExitModel`（chunk bucket 图） | 任意 L，chunk 回放 | 是（chunk 边界） | batch=1/8/32 早退与固定截断；B6/B7 |

### 2.1 从原始 FP 到折叠 payload

原始 `Model` 的递推是：

\[
 x_t = \bar A x_{t-1} + \bar B z_t,\qquad
 y_t = 2\,\mathrm{Re}(C x_t) + D z_t,
\]

其中 \(\bar A,\bar B,C\) 由离散化参数计算，`z_t` 是每层输入；层间还有
LayerNorm、GELU/qGELU、Conv1x1、GLU、残差、pool、decoder。

`prepare_for_inference()` 先缓存 \(\bar A,\bar B,C\) 与 Conv1x1 权重；
`export_folded()` 再导出：

- `encoder_w/b`、`decoder_w/b`；
- 每层的 `A_bar`、`B_bar`、`C`、`D`、`W`、`b`、LayerNorm 参数；
- `prenorm`、模型维度等 config。

`FastS4DExitModel` 不再持有原模块树，而是把这些张量作为扁平常量；
运行状态只有固定 buffer：每层 recurrent state、pool、final logits、当前输入
`_x_buf`、当前步号 `_step_t`。这样 CUDA Graph 捕获后无需重新分配或重新绑定。

单步 `_step_core` 的算子顺序（batch=1 非 chunk 路径）：

1. encoder 线性；
2. 每层：pre-norm（可选）→ `A_bar*state + B_bar*z` → `2 Re(C*state)` →
   D 跳连 → GELU → Conv1x1 → GLU → 残差 → post-norm（可选）；
3. pool 累加、`pool/step_t`、decoder；
4. 冻结 `final`（已停止样本不再覆盖）；
5. 调用 GPU 策略 `FastExitPolicy.step`。

`state`、`pool` 用 `torch.where(active,...)` 原地更新；已停止样本的状态、pool、
final 被冻结。这里使用与原始递推相同的原地运算顺序，以降低长序列
（如 pixel L=1600）上的 FP32 漂移。

### 2.2 全模型 CUDA Graph（noearly）

`fast_exit/batch_graph.py::BatchGraphModel` 对固定 `(B,L)` 做最直接的整段
capture：

```python
with torch.cuda.graph(g):
    out = model(self._x_buf)       # 固定 shape 的完整前向

# 运行时
self._x_buf.copy_(x)
g.replay()
return self._out.clone()
```

它不改变数值和 state 语义，只消除 Python/PyTorch 的逐层 launch 开销。
适用于不需要早退的 noearly 基准，支持 FP conv、FP recurrent、Quant fake 等。
B5 记录的 CIC packet B32：FP conv 全段 graph 约 **0.070 ms/样本**，
FP recurrent 全段 graph 约 **0.633 ms/样本**；FP-native 为 13.37 ms。

注意：全模型图要求固定 `(B,L)`，且不能早退；需要早退时必须使用下面的
FP-fast batch=1 单步图或 bucket chunk 图。

### 2.3 batch=1 单步 graph（FP-fast）

B5 的 batch=1 **单步 fast path** 使用 `FastS4DExitModel` + `GraphStepper`
（B5 的 FP-fast `bucket_exit` 则走第 2.4 节的 bucket path）：

- 先对单步 `_step_core()` 做 3 次 warmup；
- 捕获一个只包含 **一步** 的 CUDA Graph（含 encoder、各层、pool、decoder、
  `final` 更新和 GPU 策略）；
- 运行时按 token 循环：`_step_t` 更新 → `_x_buf` 拷贝当前输入 →
  `graph.replay()`；
- 每 `sync_every=8` 步（以及最后一步）从 GPU 读取 `policy.stopped`，一旦为真
  立即跳出；`final`/`stop_step` 已由 GPU 策略记录。

关键点：

- **策略在 graph 内**：`FastExitPolicy` 的 `stopped/count/prev_pred/stop_step`
  都是 GPU tensor，`t_min/t_max` 也由 `t`、`L` 张量计算，因此整个 step 可以
  放进同一个 graph，不需要每步 `.item()` 同步。
- **已停止样本被 mask**：即使 host 还没在 `sync_every` 边界读到停止，后续 replay
  也不会改变其 state/pool/final；`stop_step` 仍是策略首次命中时的精确 token。
- **只支持 batch=1**：单步 path 没有 batch 维的 padding/压缩；适合低延迟流式
  早退。`GraphStepper` 同时被 quant-fake fast（`QuantFastS4DExitModel`）复用。
- **失败回退**：若 CUDA Graph 捕获失败，`GraphStepper` 自动切回 `pytorch` 逐 step
  路径，并在 `info["graph_error"]` 记录原因。

单步 path 的实测（`docs/fast_exit.md`，RTX 3080）：CIC packet 平均 122 步时
**17.6 ms/样本**（eager recurrent 164 ms，9.3×）；CIC pixel 960 步时
**132 ms/样本**（eager 1254 ms，9.5×）；每步约 0.138–0.144 ms（含策略与
graph replay）。batch/bucket path 的实测见 2.4 与 5.6：CIC packet
bucket_exit B=1 **13.66 ms**（138.35 步）、B=8 3.78 ms、B=32 1.42 ms；
`batch_noexit`（同一 chunk 图跑满 L）为 B1 25.81 / B8 3.77 / B32 1.46 ms；
FP-native 为 188.49 / 44.74 / 13.37 ms。也就是说：

- batch=1 时早退有显著收益；
- B=8/32 时 FP-fast 的 PyTorch 级 chunk/policy 开销会抵消少跑步数，收益很小；
- 若只追求 noearly，FP conv 全段 graph 更快，FP-fast 的定位是“必须早退时
  把 FP 早退从 FP-native 的 188/45/13 ms 拉回 13.7/3.8/1.4 ms”。

### 2.4 FP-fast bucket graph（概览）

batch>1 时不能为每个样本单独建图，也不能让一个固定 graph 处理“有的样本已停、
有的还在跑”的 ragged 状态。`FastBucketExitModel` 用 **bucket + chunk** 解决，
细节见第 5 节：

- 为 `B∈{1,2,4,8,16,32}` 各建一个 `FastS4DExitModel(batch_size=B)`；
- 每个 bucket 捕获 `T=chunk` 的 mask-free/policy-free chunk 图；
- 自适应策略再有 `T=gate` 的 prefix 图；`gate=ceil(rho_min·L)-1`；
- 运行时 chunk 末用 `plan_chunk` 决定退出，再压缩 active 样本、必要时切 bucket。

### 2.5 FP CUDA Graph 实际降低了什么

| 原开销 | 处理 |
|---|---|
| 模块树逐层 Python 调用、参数查找 | 扁平 payload；`FastS4DExitModel` 直接 `F.linear`/`layer_norm` |
| 每步动态分配/对象创建 | 固定 state/pool/final/input buffer，graph 原地复用 |
| 每 token 的 kernel launch | batch=1 单步图一次 replay；bucket 一次 chunk 图 `T=32` 步 |
| 每步 `.item()` 同步（策略判断） | 策略全 GPU tensor；batch=1 每 8 步同步一次；batch>1 chunk 末同步 |
| 已退出样本仍在算 | batch=1 用 mask 冻结；batch>1 在 chunk 末压缩 active 行并降 bucket |
| 每步输出/状态拷贝 | 只保留 `final` 和每次 stop 的 logits；chunk 内写 `logits_buf` |

---

## 3. quant-true 的具体 lowering

### 3.1 量化配置与 fake-quant 基线

量化路径分为三种（名称见 README）：

- **quant-fp32-state**：量化 dequant 权重，状态保持 FP32；
- **quant-fake**：量化 dequant 权重 + 每步状态 fake-quant；
- **quant-true**：权重/状态的 **int8 码** + 整数递推 + 定点 requant。

本仓库的 W4A6 / INT8 位宽配置：

| 方案 | A（状态转移） | B/C/D | state | activation | 其他权重 | 激活 |
|---|---:|---:|---:|---:|---:|---|
| PTQ-INT8（`uniform-A8`） | 8 | 8 | 8 | 8 | 8 | GELU |
| PTQ-W4A6（`paper_w4a6`） | 8 | 4 | 8 | 6 | 4 | GELU |
| QAT-W4A6 | 8 | 4 | 8 | 6 | 4 | qGELU |

> “W4A6”不是所有张量都 4-bit：Ā 与状态 x 保留 8-bit，激活 6-bit，B/C/D
> 与非 SSM 权重 4-bit；这是论文 Table III 的异构方案。

fake 单步（每个 token 做一次浮点 round/dequant）：

\[
 x_t = \mathrm{clip}(\bar A_q x_{t-1} + \bar B_q u_t, \pm c),\qquad
 x_t \leftarrow Q_h(x_t) = \big(\mathrm{clamp}(\mathrm{round}(x_t/s_h)+z_h)-z_h\big)s_h,
\]
\[
 y_t = 2\,\mathrm{Re}\sum C_q x_t,\qquad
 z \text{ 经 GELU/qGELU、激活量化、Conv1x1、GLU、LN、decoder}.
\]

即 fake 路径每步都要做：FP32 复数乘加、round、clamp、除 scale、加/减
zero-point、再乘 scale；状态、A/B/C 的码并没有真正以整数参与递推。

### 3.2 true quant：整数递推（Phase A Q28 参考）

Phase A（`quant/true_quant.py` / `quant/recurrent.py`）先做一个 **PyTorch
整数参考实现**：状态与 A/B/C 用量化码表示，乘加用整数，`round` 用移位，
`clip` 用整数饱和，量化参数（scale/zero-point）折叠进乘子。它主要保证
“整数化后的数学与精度”，不是性能实现。

单步（以复状态实/虚部写）：

\[
 h_r, h_i \in \mathbb Z^8,\quad
 \tilde a=a-z_a,\ \tilde h=h-z_h,\ \tilde u=U-z_u
\]
\[
 xA_r=\tilde a_r\tilde h_r-\tilde a_i\tilde h_i,\qquad
 num_r = M_A xA_r + M_B \tilde b_r \tilde u
\]
\[
 h'_r=\mathrm{sat}_8\big(\mathrm{round}(num_r/2^F)+z_h\big),\qquad
 y_t=\Big(\sum(\tilde c_r h'_r-\tilde c_i h'_i)\Big)\cdot(2s_cs_h)
\]

其要点：

- \(h\) 是 **centered** 状态码，零状态对应 `0`；写回时加/减 `z_h`；
- `M_A=s_a·2^F`、`M_B=s_b s_u/s_h·2^F` 是折叠后的定点乘子；
- \(F=28\) 是 Phase A 高精度参考（`Q28`）；硬件实现可用更小 F，Phase B
  使用 int32 安全上界自动选 F；
- `clip(±c)` 被并入整数 clamp/饱和；零状态、初始化、round 全部整数化；
- D / qGELU / 激活量化 / Conv1x1 / GLU / LN / decoder 仍走
  quant-fake 或 FP32 路径。

Phase A 的实测精度：12 个模型 quant-fake → quant-true 的 `|Δacc| ≤ 0.31pp`，
预测一致率 95.2%–99.8%。这证明“递推核整数化”本身没有系统性精度损失。

### 3.3 Phase B：int8 优化 kernel 的进一步 lowering

Phase B（`quant/int_kernel.cu`、`quant/int_backend.py`）把上述整数递推做成
融合 CUDA kernel，并进一步折叠：

#### (1) 折叠乘子与零点

在 kernel 外一次性计算：

\[
 M_A=\mathrm{round}(s_a 2^F),\quad
 M_B=\mathrm{round}\Big(\frac{s_b s_u}{s_h}2^F\Big),\quad
 s_y=2s_cs_h
\]

把每个 head 的量化参数和 zero-point 折进有效权重：

\[
 ae=M_A(a-z_a),\quad be=M_B(b-z_b),\quad bb=-be\,z_u,\quad cc=c-z_c
\]

递推循环内不再出现 `s_a/s_b/s_u/s_h/z_a/z_b/z_u` 的逐元素减法或浮点乘：

\[
 num_r = ae_r h_r - ae_i h_i + be_r u_{code} + bb_r
\]
\[
 num_i = ae_r h_i + ae_i h_r + be_i u_{code} + bb_i
\]
\[
 q_r=(num_r+2^{F-1})\gg F,\quad
 q_r=\mathrm{clamp}(q_r+z_h,q_{min},q_{max}),\quad h_r=q_r-z_h
\]

读出只需：

\[
 y=\sum(c_r h_r-c_i h_i)\cdot s_y
\]

文档口径下，折叠后状态更新约 **3 次 IMAD**、读出 **2 次 IMAD**；不折叠版本
约 8 次 IMAD + 多次零点减法。零点、乘子、clip 阈值都在 kernel 外预计算，
kernel 内只做整数乘加/移位/饱和。

#### (2) 状态/权重码与存储

- `A/B/C` 使用 int8 **code**（实/虚部），`a/b/c` 的 zero-point 被折叠进
  `ae/be/cc`；
- 状态在 kernel 寄存器里是 int8 code 的中心化整数 `h`；
- chunk 之间的状态 buffer 用 **int16**（`_alloc` 中 `int16`）保存，
  比 FP32/complex 状态更小；
- `F` 自动选择：用 `safe_fixed_bits` 按 `|num| < 2^31` 约束计算，
  cap 22；本仓库 packet 实测 F=22、pixel 实测 F=21；
- 状态/权重/int32 累加都在 `int`/`int32` 上进行；`round` 变 `+half >> F`，
  `clip` 变逐 head accumulator clamp 或 `qmin/qmax` 饱和。

#### (3) Kernel 融合与并行

`layer_int8_opt_kernel` / `layer_int8_opt_chunk_kernel` 的组织方式是：

- **warp-per-(batch, head)**：一个 warp 负责一个 `(b,h)`；
- **lane-per-state**：lane 持有该 head 的一个复状态分量；
- A/B/C 有效权重和 `zh/qmin/qmax/clip` 在循环前从全局内存载入寄存器；
- 每个 token 在寄存器里更新 `hr/hi`，`C` 读出用 `__shfl_down_sync` 归约，
  lane 0 写出；
- 一次 kernel 处理该层的一整段 `L`，或 chunk 的 `T` 个 token；而不是每个
  token 一次 launch、一次 Python 调用。

chunk 版本（`int8_layer_opt_chunk_kernel`）还支持 `state_in/state_out`：
从 int16 buffer 读状态、算完 T 步后写回，配合 `ChunkedRecurrenceBackend`
和 `ChunkGraphEarlyExit` 实现 chunk 级早退。

#### (4) 尾部仍保留 quant-fake/FP32

`true quant` 目前只替换 **SSM 递推核 + C 读出**：

- encoder / q_in 的激活量化；
- 每层的 pre/post LayerNorm、GELU 或 qGELU、激活量化、D 跳连、Conv1x1、GLU；
- pool / q_head / decoder；

这些都仍由 PyTorch 的量化模块或 FP32 执行。因此 “quant-true” 是
**递推层的 true quant**，不是全网络所有算子都变成 int8。

### 3.4 操作对照：fake → true 降了什么

| 操作 | quant-fake | quant-true（Phase B） |
|---|---|---|
| 状态表示 | FP32（复/实） | int8 中心化码（寄存器）；chunk 间 int16 buffer |
| A/B/C 权重 | dequant 后 FP32 | int8 code；乘子/零点折叠成 int32 有效权重 |
| 状态更新 | FP32 乘加 + clip | int32 乘加；clip 折成 accumulator 阈值或 qmin/qmax |
| requant | `round(x/s)+z`，clamp，再 dequant `*s` | `(num+half)>>F` + clamp + `-z_h`；无浮点除法/round/dequant |
| 读出 | `2 Re Σ C_q x`（FP32 复数） | int32 `c_r h_r - c_i h_i`，warp shuffle 归约，最后乘一次 `sy` |
| 零点/scale | 每步参与浮点计算 | kernel 外折叠进 `ae/be/bb/cc` |
| 输入 | FP32 | `input_quantizer.codes(z)` 的 int8 code |
| 执行 | 每步 Python/PyTorch 小算子 | 每层一次（或每 chunk 一次）融合 kernel；warp-per-head |
| 激活/尾部 | fake-quant/FP32 | 不变（仍 fake-quant/FP32） |

### 3.5 精度、时延与边界

- Phase A 精度：12 个模型 `|Δacc| ≤ 0.31pp`；predict 一致率 95.2%–99.8%。
- B7 全量 noearly 的 runtime 结果（CIC packet）：
  PTQ-W4A6 fake 94.77 / true 95.13；PTQ-INT8 fake/true 97.69/97.69；
  QAT fake 93.85 / true 94.26；Android 类似，true/fake 差异在约 0.5pp 内。
  注意 B7 的 fake/true 是 runtime bucket path 的实测，不等同于旧标定轨迹。
- B7 noearly 时延（CIC packet，B1/B8/B32，ms/样本）：
  - PTQ-W4A6 fake 4.114/0.609/0.210，true 4.397/0.645/0.216；
  - PTQ-INT8 fake 4.177/0.609/0.212，true 4.448/0.641/0.217；
  - QAT fake 4.162/0.610/0.213，true 4.559/0.665/0.222。
  true 比 fake 慢约 3%–10%（true/fake 1.03–1.10），不是“true 一定更快”。
  原因：B=1 时 requant 的依赖链、状态码/整数量化；B≥8 时 int8 与 fp32-state
  接近（RTX 3080 无 int8 逐元素 SIMD；见 `int_kernel_b01.md`）。
- 相对 FP-fast noearly（B7）：PTQ/INT8/QAT fake/true 约为 FP-fast 的
  0.14–0.19×（约 5–7× 快）；这里的 FP 是 **FP-fast bucket CUDA Graph**，
  不是 FP conv 全段 graph，也不是默认 eager FP。
- 计算精度限制：F 上限 22（int32 安全）；Phase A 的 Q28 只是参考；真实硬件
  可用 Q15/Q31 重新评估；state 8-bit / 激活 6-bit 的量化误差在尾部仍存在。
- 不支持：`segment_bits`（按 token 分段位宽）、dynamic 校准、非 static 校准；
  kernel 要求 `NH ≤ 32`（当前 N=64）；state clip 通过阈值折叠，默认 50 在
  当前模型通常不触发，可用 `--clip` 调整。

---

## 4. batch=1 时的 early_exit

### 4.1 离线策略是什么

`conf-static` 的停止条件为：

\[
 t\ge t_{min},\quad t<t_{max},\quad
 \mathrm{conf}_t\ge\tau\quad\text{连续 }p\text{ 步},
\]

其中 \(t_{min}=\lceil\rho_{min}L\rceil\)，\(t_{max}=\lceil\rho_{max}L\rceil\)。
其它四类策略在此基础上分别用 margin、confidence+margin、退火阈值或
三段阈值/patience。`require_stable_pred` 还要求当前预测与上一 token 一致。

在 batch=1 时，`t` 就是当前 token 下标，退出粒度是 **单个 token**。
策略参数由第 1.2 节的离线标定得到；模型权重不变。

### 4.2 GPU 侧策略 `FastExitPolicy`

`fast_exit/policy.py` 把策略状态全部放在 GPU：

```text
stopped     bool[B]      # 是否已退出
count       long[B]      # 连续命中计数
prev_pred   long[B]      # 上一步预测（stable 策略）
stop_step   long[B]      # 首次退出 token（0-based）
t_min/t_max/L 为按 L 预计算的 GPU tensor
```

`step(logits, t)` 的流程：

1. softmax / top1（margin/combo 再算 top1-top2）；
2. 按 family 计算 `hit`；stable 策略要求 `prev_pred` 相同；
3. `ok = active & mature & hit`；`count = ok ? count+1 : 0`；
4. 非 3stage：`soft = mature & count>=patience`；3stage 按 stage 选择 `n1/n2/n3`；
5. `stop = active & (soft | hard)`；只在第一次 stop 时写 `stop_step`；
6. `stopped |= stop`。

全过程没有 Python `.item()`、没有 host 侧分支，因此可以放进 CUDA Graph。

### 4.3 单步 graph 的 host 循环

`fast_exit/graph.py::GraphStepper` 的 `predict`：

```python
for t in 1..L:
    _step_t.fill(t)
    _x_buf.copy_(x[0, t-1])
    graph.replay()
    if t % sync_every == 0 or t == L:
        if bool(policy.stopped.item()):
            break
```

细节：

- graph 捕获的是 **一步**；`_step_t` 和 `_x_buf` 是固定地址，通过 copy/填充更新；
- `_step_core` 先按 `active=~stopped` mask 状态/pool，再计算 logits；
- 先冻结 `final`（只让已停止样本保留原 final），再调用 `policy.step`；
- `sync_every=8`：每 8 步才做一次 host 同步；已停样本的后续 replay 被 mask，
  所以不会污染 final/state；`stop_step` 仍是精确首次命中；
- 停止后 `info` 返回 `stop_step/steps/backend/graph_error/policy`；
- 若 graph 捕获失败，回退到逐 step `pytorch` 路径，行为一致但更慢。

因此 batch=1 的 early exit 不是“在 graph 里做动态分支”，而是
**单步 graph 捕获 + host 循环控制 + GPU 侧 mask/策略**：图和策略都不需要
为不同退出步重新编译。

### 4.4 quant 的 batch=1

- **quant-fake fast**：`fast_exit/quant_model.py::QuantFastS4DExitModel` 复用
  `GraphStepper` 与 `FastExitPolicy`，状态/pool/final 改为固定 buffer；
  `backbone.forward_step` 和所有量化器仍走模型模块；一步 graph 捕获。
- **quant-true batch=1**：使用 `quant/int_backend.py::ChunkGraphEarlyExit`
  （bucket 1、chunk 32）或 `ChunkedRecurrenceBackend.forward_early`；
  策略在 chunk 末用 `plan_chunk` 在 Python 中执行，不放进 int8 kernel 的
  CUDA Graph。也就是说 quant-true 目前是 **chunk 级早退**，不是单 token
  单步 graph；步数可精确到 chunk 内首次命中（`steps`），实际计算按 chunk
  向上取整（`computed_steps`）。
- FP-fast 除单步 path 外，也有 bucket path；B6/B7 为了统一 B=1/8/32 的
  报告口径，FP 的 B=1 也用了 bucket chunk 图（bucket=1、chunk=32），
  因此与 B5 的 `FastS4DExitModel` 单步 path 在退出粒度和时延上会略有差异。

---

## 5. 批量处理下的 early_exit：bucket graph

### 5.1 为什么不能直接沿用 batch=1 方案

batch>1 时，每步 `stopped` 是不同样本不同步数，形成 ragged batch：

- 不能为每个样本单独 replay 一张图（batch 维消失，失去吞吐）；
- 不能让固定 `(B,L)` 图处理“部分样本已停、部分未停”，否则要么浪费算力、
  要么每步 mask 整个 batch；
- 不能在每个 token 做 host 分支（会引入大量同步/启动开销）；
- 需要保持 CUDA Graph 的固定 shape，同时又能缩小实际 active batch。

`FastBucketExitModel`（FP）与 `ChunkGraphEarlyExit`（quant）采用
**bucket + chunk + active compaction**。

### 5.2 图结构

#### (1) bucket

`buckets = (1, 2, 4, 8, 16, 32)`；每个 bucket 有自己的固定 batch 维：

- FP：每 bucket 一个 `FastS4DExitModel(payload, batch_size=B)`；
- quant：`ChunkGraphEarlyExit` 为每 `(B,T)` 捕获一套 `x_buf/states/pool_buf`。

当前 active 数 `Ba` 选择最小的 `bucket >= Ba`，不足部分 padding 为 0；
当 active 数下降跨越 bucket 边界时，切换目标 bucket 并复制 active 状态。

#### (2) chunk graph

固定 `T=chunk_size`（默认 32）的图做 **无 mask、无策略** 的前向：

- FP：捕获 `T` 个 `_step_core(mask=False, apply_policy=False)`，每步写
  `logits_buf[:, j]`；
- quant：`_chunk_logits` 做 encoder/q_in、各层 int8 chunk kernel、
  layer tail、pool 前缀和、q_head、decoder，一次产出 `(B,T,d_out)` 的
  `logits_all`。

图是 **policy-agnostic** 的：同一个 chunk 图可以被任意策略复用；策略只在
chunk 末读取 `logits_buf` 后计算。

#### (3) prefix graph（自适应策略）

对自适应策略：

\[
 gate = \lceil \rho_{min} L\rceil - 1,
\]

前 `gate` 个 token 必不可能退出（`t<t_min`），因此：

- 把 `[0, gate)` 作为 **一整张 prefix graph** 捕获，不按 chunk 切；
- prefix 段不运行策略；`count=0`；
- 若策略要求 stable，则用 prefix 最后一个 token 的 logits 计算
  `prev_pred`；
- 之后从 `t_start=gate` 开始走 chunk graph。

这样避免在不可能退出的前缀里反复做 chunk 切换/策略规划；代价是 pixel
L=1600 时 prefix 可能长达 959–1119 步，单张 prefix graph 的捕获/显存成本
较高（B6 实测约 20 s/策略的捕获时间）。

### 5.3 chunk 级策略 `plan_chunk`

`policies/chunk_exit.py` 与逐 step 策略语义一致，但一次处理 `(B,T,d_out)`：

- 状态只有 `count (B,)` 与 `prev_pred (B,)`；
- `mature = steps >= t_min`，`hard = steps >= t_max`；
- `conf-static`：`conf >= tau`；
- `margin-static`：`top1-top2 >= tau_margin`；
- `combo-static`：二者同时满足；
- `conf-annealed`：阈值随 `t/L` 从 `tau_hi` 退火到 `tau_lo`；
- `conf-3stage`：按 `t/L` 所属 stage 选 `tau1/tau2/tau3` 与
  `n1/n2/n3`；
- `require_stable_pred`：当前预测要与上一步一致；chunk 内 `prev` 用
  `[state.prev_pred, pred[:, :-1]]` 拼接；
- 多步 patience 用 run-length 算法向量化求每个样本在 chunk 内的首次停止
  位置 `j_stop`；3stage 在 chunk 内逐 token 累积 `count`（这是 3stage 在
  B=1 时较慢的原因之一）；
- 返回 `any_stop`、`j_stop`、`count`、`prev_pred`。

调用侧在 chunk 末：

- 对 `any_stop` 的样本，把 `logits_t[row, j_stop]` 写入 `final`，把
  `t0 + j_stop` 写入 `stop_step`；
- 最后 chunk 仍未停的样本写最后 token 的 logits；
- `keep = ~any_stop`；只对未停样本继续下一步。

### 5.4 active 压缩与 bucket 切换

FP 的 `FastBucketExitModel.predict` 主循环：

```text
active = arange(B)
for t0 in range(t_start, L, T):
    Ba = len(active)
    x_chunk[:Ba, :T_real] = x[active, t0:t0+T_real]
    t0_buf = t0; replay chunk graph
    logits_t = logits_buf[:Ba, :T_real]
    plan_chunk -> any_stop, j_stop, count_next, prev_next
    final[active[any_stop]] = logits_t[any_stop, j_stop]
    keep = ~any_stop
    if not keep.all():
        compact_(keep)              # 原地压缩 state/pool/final/policy
        active = active[keep]
        nb = next_bucket(len(active))
        if nb != bucket:
            copy_state_from_(m -> target bucket)
```

细节：

- `m.compact_` 对每个 state、pool、final、policy 状态按 `keep` 原地压缩；
  尾部 padded 行清零，保持 graph buffer 地址不变；
- 切换 bucket 时 `copy_state_from_` 把前 `newBa` 行复制到目标 bucket 的
  `FastS4DExitModel`，含 policy 的 `stopped/count/prev_pred/stop_step`；
- 末尾不足 chunk 的 `T_real` 用 `x_chunk` 零填充，graph 仍按 `T` 执行，
  但只取前 `T_real` 个 logits；`_step_t` 的初值设为 `t0`，分母按真实
  时间步计算；
- `family="none"`（noearly / 固定截断）不调用 `plan_chunk`；固定截断把输入
  截到 `T` 后直接走完整 chunk 图，最后取最后 token 的 logits；
- `family="none"` 的 noearly 仍然在 chunk 末逐 chunk 判断是否最后一块，
  不做 active 压缩（全部样本同 L）。

quant 的 `ChunkGraphEarlyExit` 逻辑相同，但状态在 `states_act/pool_act`
里以 int16（true）或 float32（fake）手工保存/复制：

- 每个 `(B,T)` 捕获 `_chunk_logits` 图；
- 每次 replay 前把 active 状态复制进 graph 的 `states[:, :Ba]`，输入拷贝
  到 `x_buf[:Ba,:T]`，`t0_buf` 设为当前 t0；
- replay 后取 `logits_all[:Ba, :T]`，由 `plan_chunk` 计算退出；
- chunk 末压缩 `states_act/pool_act`，必要时切换 bucket；
- 策略仍在 Python（`plan_chunk`），不在 CUDA Graph 内；因此 quant-true 的
  graph 只覆盖“chunk 前向 + pool/head/decoder”，不覆盖策略判断。

### 5.5 noearly 与固定截断

- **noearly**：`family="none"`，输入完整 `L`；FP/quant 都走 bucket chunk 图。
  精度/步数应与 full 一致；B7 noearly 的 step 为 L（packet 320、
  compressed 146）。
- **固定截断**：把输入截到 `T`，`family="none"`；不需要新内核。B6 的
  full-test 验证显示：
  - FP 6/6、quant-true 12/12 的 noearly 全量 acc 与标定期望 **0.00pp**；
  - quant-fake 12/12 功能兼容，9/12 在 0.5pp 内；3 个偏差来自旧 fake 轨迹
    与 runtime custom kernel/chunk tail 的路径差异（QAT-fake CIC packet
    -0.72pp、PTQ-fake AND pixel +0.60pp、QAT-fake CIC pixel +0.82pp）。
  - `family="none"` 也是 noearly 兼容性验证的入口。

### 5.6 批量 bucket 的实测与讨论

（完整结果见 `b5_packet_early_exit.md`、`b6_bucket_chunk_all.md`、
`b7_full_test_all_models.md`。）

B5/B6 的时延多为子集或特定策略口径（B6 时延子集：pixel 128、
packet/compressed 256 样本，3 次重复中位数）；B7 是 **test 全量**、逐 batch
同步计时、3 次重复中位数，且 FP 明确为 **FP-fast bucket graph**。比较不同
报告的数字时注意区分样本集与策略。

- **FP-fast bucket path**：CIC packet B1 13.66 ms/样本（138.35 步；
  FP-native 188.49）；B32 bucket 1.42 ms（FP-native 13.37）。单步
  `FastS4DExitModel` 为 B1 17.6 ms（122 步）/ pixel 132 ms（960 步），见
  `fast_exit.md`。
- **FP-fast 全量 test（B7）**：CIC packet noearly 26.199/3.817/1.467 ms
  （B1/8/32），conf-static 14.201/2.921/1.195 ms；Android 类似。
- **quant-true/fake 全量 test（B7）**：CIC packet B1 noearly
  PTQ-W4A6 fake/true 4.114/4.397 ms，B32 0.210/0.216 ms；PTQ-INT8
  4.177/4.448，QAT 4.162/4.559。B=1 时早退/桶化把 B=1 时延压到
  约 2–6 ms 量级；B=32 时约 0.1–0.2 ms。
- **为什么 B=8/32 早退不一定更快**：B6/B7 中，quant conf-static 在
  B=8/32 常慢于 full（约 0.45–1.10×），FP 也只在 B=1 明显受益。
  原因是 full 是单一 noearly 满 L 图，而 bucket 早退要付出 prefix 图、
  chunk 切换、active 压缩、bucket 切换、策略 plan（尤其 conf-3stage 的
  chunk 内逐 token 循环）等固定开销；少跑的步数在大 batch 下摊薄不了
  这些开销。
- **固定截断**通常比早退策略更简单：它不需要 prefix/policy/bucket 切换，
  只在更短的 T 上跑 noearly 图；B6 中 FP 固定截断约 1.14–1.37×，
  quant 固定截断约 1.0–2.6×（视 T 与 L 比例）。
- **选“最优策略”不等于时延最优**：B6 的选择规则是 valid 步数最小；
  B=1 下 conf-3stage 等策略可能比 full 更慢；若部署目标是时延，需要在可行
  策略中另做时延选优。

### 5.7 正确性与限制

- `plan_chunk` 与逐 step `simulate_exit_fast` 在合成 logits 上对 5 类策略、
  stable、3stage stable 全部 0 mismatch；chunk=32/7 均验证。
- FP-fast 与逐 step `FastS4DExitModel` 在 5 类策略上 stop 一致、maxdiff
  约 1e-6 量级；quant bucket 的 B=1 与 eager chunk 结果一致。B6 排查时
  发现旧 eager chunk 在 B=8/32 与 B=1 结果有 batch 相关差异；运行时统一
  以 bucket 路径的 B=1/8/32 结果为准（true 标定也用 B32 对齐）。
- 前缀/门控、bucket、compaction 都是在 **固定 shape 图** 上做数据搬运；
  graph capture 失败会回退到 PyTorch 路径并记录 `graph_errors`。
- 限制：`B ≤ 32`；bucket 形状固定；prefix 图可能很长；quant-true 策略仍在
  Python（chunk 边界）；`family="none"` 才能 noearly；早退实际计算按 chunk
  取整（`computed_steps`），报告的 `steps` 是策略首次命中的 token 数。

---

## 6. API、文件与复现

### 6.1 FP-fast 使用

```python
from fast_exit.convert import convert_fast_model
from fast_exit.bucket import FastBucketExitModel

payload, path = convert_fast_model(
    exp_dir, "fast_model.pth", policy_json=policy_json, backend="cuda_graph")

model = FastBucketExitModel(payload, device="cuda", chunk_size=32)
final, info = model.predict(x)     # x: (B,L,d_input)
# info: stop_step / steps / backend / graph_errors / gate_len / chunk_size
```

固定截断 / noearly：`payload` 的 `exit_policy` 设为
`{"family":"none","params":{}}`，输入 `x[:, :T]`。

### 6.2 quant 使用

```python
from quant.int_backend import ChunkedRecurrenceBackend, ChunkGraphEarlyExit

be = ChunkedRecurrenceBackend(model, mode="int8", chunk_size=32)  # true
# mode="fp32_fake" 即 quant-fake；mode="fp32_state" 为 fp32-state
ge = ChunkGraphEarlyExit(be, buckets=(1,2,4,8,16,32),
                         gate_len=gate_len_for(family, params, L))
out = ge.forward_early(x, family=family, params=params, chunk_size=32)
```

quant-fake 的 batch=1 fast 用 `QuantFastS4DExitModel` + `GraphStepper`；
quant-true 的 batch=1 也走 `ChunkGraphEarlyExit`（bucket 1）。

### 6.3 标定与评估脚本

```bash
# quant-true B32 重标定
python scripts/quant/b6_calibrate_true.py --trace-batch-size 32
python scripts/quant/b7_calibrate_ptq_int8_true.py --trace-batch-size 32

# B7 全量 test：FP / PTQ-W4A6 / PTQ-INT8 / QAT-W4A6
python scripts/quant/b7_full_test_eval.py --repeats 3 --only FP- \
  --out /root/tq_probe/b7_full_test_fp.json
python scripts/quant/b7_full_test_eval.py --repeats 3 --only PTQ-W4A6- \
  --out /root/tq_probe/b7_full_test_PTQ-W4A6.json
python scripts/quant/b7_full_test_eval.py --repeats 3 --only PTQ-INT8- \
  --out /root/tq_probe/b7_full_test_PTQ-INT8.json
python scripts/quant/b7_full_test_eval.py --repeats 3 --only QAT- \
  --out /root/tq_probe/b7_full_test_QAT.json

# 回归测试
python -m unittest discover -s tests -p "test_*.py"
```

结果文件：

- `docs/b5_packet_early_exit.md`：FP-native/quant 早退与 batch 1/8/32；
- `docs/b6_bucket_chunk_all.md`、`docs/b6_results.md`：5 类策略、固定截断、
  最优/conf-static/fixed 两组时延、pixel 特例；
- `docs/b7_full_test_all_models.md`、`docs/b7_full_test.md`：全量 test 的
  7 模型 × 2 策略 × B=1/8/32 acc/步数/时延，以及 noearly 时延比；
- `docs/true_quant.md`、`docs/int_kernel_b01.md`、`docs/b2_full_model.md`：
  true quant 公式、kernel 与整网接入。

---

## 7. 关键边界与经验

1. **图捕获不是无条件成功**：CUDA Graph 可能因显存、算子/stream 约束失败；
   代码自动 fallback 到 PyTorch 路径并记录错误。静态 buffer、固定 shape、
   无动态分配是前提。
2. **FP CUDA Graph 有多条路径，不要混用口径**：全模型图（`BatchGraphModel`）
   只适合 noearly fixed `(B,L)`，最快；FP-fast 单步图适合 B=1 早退；
   bucket chunk 图适合批量早退/固定截断。报告中的 FP 分母需注明是
   FP-fast 还是 FP conv 全段 graph（B7 的 FP 是 FP-fast）。
3. **早退的收益在低 batch**：B=1 时少跑步数直接减少时间；B=8/32 时
   full/整段图已经高效，bucket/策略/prefix 的固定开销可能抵消收益。
4. **早退粒度与图粒度**：batch=1 单步图可 token 级；bucket chunk 图以
   chunk 为计算粒度（`computed_steps` 向上取整），但 `steps` 仍记录策略
   首次命中 token。量化 true 目前是 chunk 粒度。
5. **quant-true 是混合路径**：只替换递推核；尾部仍 quant-fake/FP32。
   不要把它理解成“全网络 int8”或“相对 quant-fake 一定更快”；它的价值是
   用整数递推替代每步 fake 浮点量化，同时保持精度（Phase A ≤0.31pp），
   并在 B≥8 时与 fp32-state 接近；B=1 的 requant 链更慢。
6. **数值/批次问题**：true quant 在 TF32 下存在 batch 相关差异（B6：B32
   95.13% vs B64 95.44%；关 TF32 后均 94.98%），因此 true 标定与运行时
   full 统一用 B=32；FP32 长序列也有求和顺序带来的微小漂移（pixel L=1600）。
7. **旧标定与 runtime 的差异**：quant-fake 旧标定轨迹不是 runtime 的
   custom fp32 kernel/chunk tail 路径；B7 的 runtime fake acc 与旧标定有
   小幅差异，旧标定只用于策略参数。FP 旧 strategy_grid 与旧 FP trace 也
   不是同一套 full acc。
8. **策略选优目标**：离线协议选 valid 步数最小，不是时延最小；部署时应
   根据时延目标重选或接受“步数最优≠时延最优”。

---

## 8. 文件索引

| 类别 | 文件 |
|---|---|
| FP payload/模型 | `fast_exit/convert.py`、`fast_exit/model.py`、`fast_exit/bucket.py` |
| FP graph/策略 | `fast_exit/graph.py`、`fast_exit/policy.py`、`fast_exit/batch_graph.py` |
| quant-fake fast | `fast_exit/quant_model.py`、`fast_exit/quant_convert.py` |
| quant-true backend | `quant/int_backend.py`、`quant/int_kernel.py`、`quant/int_kernel.cu` |
| quant 模型/校准 | `quant/model.py`、`quant/calibrate.py`、`quant/fake_quant.py`、`quant/true_quant.py` |
| chunk 策略 | `policies/conf_step_exit.py`、`policies/chunk_exit.py` |
| 评估脚本 | `scripts/quant/quant_exit_matrix.py`、`b6_*.py`、`b7_*.py` |
| 结果/说明 | `docs/b5_*`、`docs/b6_*`、`docs/b7_*`、`docs/true_quant.md`、`docs/int_kernel_b01.md` |
