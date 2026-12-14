# S4D 网络流量分类

基于 **S4D（Diagonal Structured State Space Model，对角结构化状态空间模型）** 的网络流量分类实现：把流量样本渲染成 40×40 的灰度图像，按不同 tokenizer 展开为序列，用 S4D 层（FFT 卷积核 / 循环核）建模，最后接线性分类头。

仓库同时包含一条**掩码重建预训练**支线，以及一份 state-spaces/s4 上游代码快照（`src/`、`extensions/`、`example*.py`、`models/layers/s4.py`），用于复用其中的 `DropoutNd` 等基础模块与对照参考。

---

## 目录

- [环境](#环境)
- [数据组织](#数据组织)
- [快速开始](#快速开始)
- [模型结构](#模型结构)
- [Tokenizer](#tokenizer)
- [训练机制与产物](#训练机制与产物)
- [评估](#评估)
- [早退（Early Exit）](#早退early-exit)
- [代码结构](#代码结构)
- [已知限制](#已知限制)
- [上游代码与引用](#上游代码与引用)

---

## 环境

- WSL2 Ubuntu（代码与 `.venv` 均为 Linux 环境，需在 WSL 内运行）
- Python 3.10（见 `.python-version`；`pyproject.toml` 约束 `>=3.10,<3.11`）
- PyTorch 1.13.1 + cu116 / torchvision 0.14.1
- 依赖由 [uv](https://docs.astral.sh/uv/) 管理，虚拟环境位于 `.venv/`

```bash
cd /mnt/c/Users/Fsadness/Desktop/models/research/s4d

# 首次搭建（.venv 已存在时可跳过前两行）
uv venv --python 3.10
source .venv/bin/activate
uv pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 torchaudio==0.13.1 \
    --extra-index-url https://download.pytorch.org/whl/cu116
uv pip install -r requirements.txt
```

说明：

- `requirements.txt` 由 `uv export --format requirements-txt` 生成，**不包含 torch**，PyTorch 需按上面的命令单独安装。
- `pykeops` 仅服务于上游 legacy 的 `models/layers/s4.py`（完整版 S4 的 Cauchy / Vandermonde 核），当前 S4D 主路径不依赖它。
- `CUDA extension for structured kernels ... not found` 这条警告来自上游 `models/layers/s4.py` 的可选 CUDA 扩展探测；Phase 3 合并后主路径已不再 import 它，训练/评估启动时不会再出现（只有直接使用上游 S4 层时才会触发），也无需编译 `extensions/kernels`。

---

## 数据组织

数据以 `torchvision.datasets.ImageFolder` 的目录约定组织：

```text
<data_dir>/
└── <dataset>/
    ├── dataset_sampled/
    │   ├── train/<class>/*.png
    │   ├── valid/<class>/*.png
    │   └── test/<class>/*.png
    └── train/<class>/*.png          # 仅预训练模式使用
```

- `--data_dir` 是数据集根目录，脚本默认值 `/mnt/e/datasets/NetMamba`，请按实际位置覆盖。
  当前机器上可直接使用的是 `/home/fsadness/datasets/NetMamba`（`/mnt/e` 那份只有 `images_sampled_new`，没有划分好的 `dataset_sampled`）。
- 图像在 `datasets/transforms.py` 中被强制转为单通道灰度、归一化到 `[-1, 1]`；尺寸由图片本身决定（`--img_size` 是保留参数，当前流程不参与缩放）。
- 除 `pixel` 之外的 tokenizer 依赖 40×40 输入，见下一节。
- 预训练模式（`--mode pretrain`）只读取 `<data_dir>/<dataset>/train`，不使用 `dataset_sampled`。

本机已验证的数据集规模（类别数 / train / valid / test，来自 `dataset_sampled`）：

| 数据集 | 类别数 | train | valid | test |
| --- | ---: | ---: | ---: | ---: |
| CICIoT2022 | 6 | 15597 | 1949 | 1951 |
| CrossPlatform-Android | 181 | 37244 | 4655 | 4656 |
| CrossPlatform-iOS | 124 | 33630 | 4203 | 4205 |
| ISCXVPN2016 | 7 | 11065 | 1383 | 1384 |
| ISCXTor2016 | 8 | 11655 | 1456 | 1458 |
| USTC-TFC2016 | 19 | 25902 | 3237 | 3239 |

> `datasets/dataloader.py` 中的 `SafeImageFolder` 会在启动时用 `PIL.Image.verify()` 过滤损坏文件，因此首次进入训练前会有一段时间的样本校验开销。

---

## 快速开始

```bash
export S4D_DATA=/home/fsadness/datasets/NetMamba   # 按实际数据根目录修改
source .venv/bin/activate
```

### 1. 训练（微调）

```bash
python train_log_patch.py -c finetune.yaml \
    --dataset CICIoT2022 \
    --tokenizer pixel \
    --data_dir "$S4D_DATA" \
    --save_dir ./experiments/new
```

`-c finetune.yaml` 读取配置，命令行参数优先级更高（见 [配置优先级](#配置优先级)）。产物写入
`<save_dir>/<model>/<YYYYmmdd_HHMMSS>/`。

加 `--max_samples N` 可让每个 split 随机抽样至多 N 个样本（固定 seed），用于几秒钟跑完的冒烟测试（例如 `--max_samples 96 --epochs 1`）。

### 2. 断点续训

```bash
python train_log_patch.py --resume experiments/new/s4d_classification/<timestamp>/latest.pth
```

`--resume` 会定位 checkpoint 所属的实验目录（若路径位于 `checkpoints/` 子目录，则取其上一级），自动读取其中的 `config.yaml`，并恢复模型、优化器、调度器、最佳精度、early-stop 计数器与起始 epoch。

### 3. 评估

```bash
python test.py <save_dir>/<model>/<timestamp>
```

结果写入 `<exp_dir>/evaluation/`。加 `--kernel recurrent` 会用循环核重算一遍，写入 `evaluation_recurrent/`：

```bash
python test.py <save_dir>/<model>/<timestamp> --kernel recurrent
```

逐步递推（流式）评估，写入 `evaluation_stream/`：

```bash
python test.py <save_dir>/<model>/<timestamp> --mode stream
```

`--mode stream` 使用分类网络的流式分支（`streaming=True` + 循环核）逐时间步推理，可接入
参数化早退策略（`conf-static` / `margin-static` / `combo-static` / `conf-annealed` /
`conf-3stage`）。完整标定、打包、加载见 [docs/early_exit.md](docs/early_exit.md)。
除常规指标外，`metrics.json` 会多一个 `streaming` 段：

```json
"streaming": {"policy": "conf-static(tau=0.999, n=1, rho=[0.6,1.0])",
              "total_steps": 1600, "avg_steps": 1024.8,
              "p95_steps": 1600.0, "work_pct": 64.05,
              "early_exit_ratio": 0.82, "exit_accuracy": 98.22}
```

也可以直接用 `test.py` 指定策略：

```bash
python test.py <exp_dir> --mode stream --split valid \
    --exit-policy conf-static --tau 0.999 --patience 1 --rho-min 0.6
```

注意流式推理是 Python 逐时间步循环，延迟远高于整段 FFT 卷积，CPU 上尤其明显。

同样支持 `--max_samples N`（随机抽样至多 N 个测试样本，固定 seed）与 `--device cpu`。

### 4. 预训练（掩码重建）

```bash
python train_log_patch.py -c pretrain.yaml --mode pretrain \
    --data_dir "$S4D_DATA" \
    --save_dir ./experiments/pretrain
```

预训练用 50% 随机掩码，只在被掩码位置计算 MSE 损失，产物为 `best.pth` / `latest.pth`（不含分类头）。

### 5. 用预训练权重初始化分类模型

```bash
python train_log_patch.py -c finetune.yaml \
    --dataset CICIoT2022 --tokenizer pixel \
    --data_dir "$S4D_DATA" \
    --pretrained_path experiments/pretrain/s4d_reconstruction/<timestamp>/best.pth \
    --save_dir ./experiments/new
```

加载时会丢弃 `head` / `decoder` / `reconstruction_head` 相关权重。

---

## 模型结构

```text
输入 (B, L, d_input)
  └─ Linear(d_input → d_model)                          # S4DBackbone.encoder
     └─ × n_layers:                                     # 残差 + LayerNorm
          S4DLayer(d_model)
            ├─ kernel: S4DConvKernel 或 S4DRecurrentKernel
            ├─ D 项（跳连）
            ├─ GELU + DropoutNd
            └─ Conv1d(h → 2h, k=1) + GLU                # 逐点特征混合
     └─ mask 分支（预训练）/ mean-pool（分类）
        └─ Linear(d_model → d_output)
```

**S4D 卷积核**（训练与默认推理路径）：

- 参数：`log_dt`、`log_A_real`、`A_imag`、`C`
- `A = -exp(log_A_real) + j·A_imag`，`dt = exp(log_dt)`
- 由 Vandermonde 乘法得到卷积核 `K`，再用 `rfft` 做 FFT 卷积
- `S4D-Lin` 初始化：`A_real = -0.5`，`A_imag = πn`

**S4D 循环核**（流式/逐步推理）：ZOH 离散化 `Ā = exp(A·dt)`、`B̄ = (exp(A·dt) − 1)/A`，按 `x_t = Ā·x_{t−1} + B̄·u_t` 递推，输出 `y_t = 2·Re{Σ C·x_t}`。两种核在数学上等价，仅实现与耗时不同。

模型变体（`models/networks/`，训练脚本按 `--model` 动态导入同名模块的 `Model` 类）：

| 模块 | 用途 | 输出 |
| --- | --- | --- |
| `s4d_classification` | 主分类模型：`kernel_type` 可选 conv/recurrent；`streaming=True` 时逐步推理（可接早退策略） | 整段 `(B, d_output)`；流式 `(logits, info)` |
| `s4d_reconstruction` | 掩码重建预训练 | `(B, L, d_input)` 重建序列 |
| `s4d_recurrent_classification` | 兼容别名，等价于 `s4d_classification(streaming=True, kernel_type='recurrent')` | 同流式输出 |

默认规模 `d_model=128, n_layers=4`，在 6 类任务上约 20 万参数。

---

## Tokenizer

`datasets/tokenizer.py` 定义序列化方式，`datasets/transforms.py` 按 `--tokenizer` 组装。以 40×40 输入为例：

| `--tokenizer` | 序列长度 L | `d_input` | 说明 |
| --- | ---: | ---: | --- |
| `pixel` | 1600 | 1 | 逐像素展平，默认方式 |
| `patch` | 100（p=4） | p² = 16 | 按 `patch_size` 不重叠切块 |
| `compressed_patch` | 100（p=4） | c² = 9 | 切块后 `adaptive_avg_pool1d` 压到 `compressed_size²` |
| `packet` | 320 | 5 | 按 5 个包 × 320 字节重排（`packet_count=5, packet_size=320` 固定） |
| `log_compressed_packet` | 146（segment=64） | 5 | 分段落池化压缩，段长按序号递减 |

约束：

- `patch` 需让 `patch_size` 整除图像边长，否则边缘像素会被丢弃；
- `compressed_patch` 建议 `compressed_size ≤ patch_size`；
- `packet` / `log_compressed_packet` 要求图像像素数恰为 `5 × 320 = 1600`，即 40×40；
- 训练脚本根据 tokenizer 自动推导 `d_input`（`pixel→1`、`patch→p²`、`compressed_patch→c²`、packet 系→5）。

---

## 训练机制与产物

### 训练脚本

训练逻辑只有一份实现：`scripts/train.py` + `engine/trainer.py`。根目录三个历史文件名都是它的薄壳：

| 脚本 | 说明 |
| --- | --- |
| `scripts/train.py` | **唯一实现**：参数解析、配置覆盖、日志、`meta.json`、调用 Trainer |
| `train_log_patch.py` | 当前常用入口（薄壳），参数与 `scripts/train.py` 完全一致 |
| `train_log.py` | 旧入口（薄壳），原只支持 pixel，现在可选任意 tokenizer |
| `train.py` | 最早入口（薄壳），现在同样会写 `train.log` 并支持早停 |

### 复现性

| 参数 | 作用 |
| --- | --- |
| `--seed`（默认 0） | 固定初始化 / shuffle / dropout 的随机流；同一 seed + 同一环境可复现 |
| `--deterministic` | 关闭 cudnn benchmark、开启确定性算法（更慢，但尽量逐位复现） |
| `--kernel_type conv\|recurrent` | 训练时选择核；推理时可用 `test.py --kernel` 换成另一种 |

每次运行都会写 `meta.json`（git commit、`argv`、数据集规模、设备与版本），配合 `config.yaml` 可以完整还原一次实验。
注意：单 seed 只适合复现；比较不同输入方案时建议 3 个 seed 报 `mean ± std`。

### 配置优先级

1. `--resume` 指定的实验目录中的 `config.yaml`（续训时自动加载）；
2. `-c <file>` 指定的配置文件；
3. 命令行参数。

配置**只会覆盖仍处于 parser 默认值的参数**，因此命令行显式给出的值始终优先。例：

```bash
python train_log_patch.py -c finetune.yaml --dataset CICIoT2022 --tokenizer patch --patch_size 4
```

### 优化器与调度

- `AdamW`，默认 `lr=1e-3`、`weight_decay=0.01`；
- S4D 的 SSM 参数（`log_dt` / `log_A_real` / `A_imag` / `C`）单独成组：`weight_decay=0`，`lr=min(1e-3, --lr)`；
- 学习率：`CosineAnnealingLR(T_max=epochs)`，按 epoch 步进；
- 损失：分类用 `CrossEntropyLoss`，预训练用 `MSELoss`（仅掩码位置）。

### 输出目录

```text
<save_dir>/<model>/<YYYYmmdd_HHMMSS>/
├── config.yaml            # 本次运行的完整参数快照
├── meta.json              # git commit / argv / 数据集规模 / 环境版本
├── train.log              # 结构化训练日志（时间戳 | 指标）
├── best.pth               # 验证集最优（预训练为训练损失最优）
├── latest.pth             # 每个 epoch 覆盖
└── checkpoints/
    └── epoch_XXX.pth      # 每 --save_freq 个 epoch 的备份
```

checkpoint 字典字段：`model`、`optimizer`、`scheduler`、`acc`、`epoch`，并额外保存 `early_stop_counter`；预训练阶段的 checkpoint 只保存 `model` 与 `epoch`。

### 早停

`--use_early_stop` 开启，`--early_stop_patience`（默认 10）、`--early_stop_delta`（默认 0.001）控制。指标为验证集准确率；连续 `patience` 个 epoch 未提升 `delta` 即停止，并保留 `best.pth`。

### 参考耗时

GTX 1650（4 GB）上，CICIoT2022 + `pixel`：单 epoch（15597 训练样本、batch 64）约 1.5 分钟，验证/测试各数秒；进程启动时另有约 1 分钟的样本校验开销（见 `SafeImageFolder`）。

---

## 评估

```bash
python test.py <exp_dir> [--batch_size N] [--num_workers N] [--device cuda|cpu] [--kernel conv|recurrent]
```

`test.py` 只加载测试集（跳过 train/valid，避免重复校验），输出：

```text
<exp_dir>/evaluation/            # full + conv（或 evaluation_recurrent/、evaluation_stream/）
├── metrics.json                 # 总体 + 逐类指标、延迟、吞吐、平均置信度/margin（stream 另有 streaming 段）
├── classification_report.csv    # 逐类 P/R/F1 + macro/weighted 平均
└── confusion_matrix.png         # 行归一化混淆矩阵（类别多时自动降低标注密度）
```

指标包含：Accuracy、Macro/Weighted Precision/Recall/F1、平均交叉熵、平均置信度、置信度 margin、单样本平均延迟（ms/sample）与吞吐（samples/s）。延迟为单次前向的实测值，首次运行含预热影响。

---

## 早退（Early Exit）

给定一个训练好的 `exp_dir`、精度损失预算 `ε`（百分点）和 early-exit 方案，
`early_exit/` 会自动在 valid 上抽取逐样本轨迹、搜索参数、打包成可部署的 bundle：

```bash
# 标定 + 打包（--family auto 搜索全部 5 族；也可显式指定）
python scripts/early_exit.py calibrate \
    --exp-dir experiments/new/s4d_classification/20261029_034347 \
    --epsilon 0.5 --family auto --out exports/ciciot_pixel_eps0.5

# 查看 / test 单次评估 / 推理
python scripts/early_exit.py show --bundle exports/ciciot_pixel_eps0.5
python scripts/early_exit.py evaluate --bundle exports/ciciot_pixel_eps0.5 --split test
python scripts/early_exit.py infer --bundle exports/ciciot_pixel_eps0.5 \
    --input sample.npy --out preds.npz
```

Python API：

```python
from early_exit import ExitSpec, calibrate, load_exit_model

res = calibrate("experiments/.../20261029_034347",
                ExitSpec(epsilon=0.5, family="auto"),
                "exports/ciciot_pixel_eps0.5")
model = load_exit_model(res.bundle_path)
logits, info = model.predict(x)
```

- bundle = `best.pth + config.yaml + exit_policy.json + calibration.csv + manifest.json`；
- `load_exit_model()` 默认校验文件 SHA256；
- 也支持单文件导出：`python scripts/early_exit.py export --bundle ... --out exit_model.pth`；
- **延迟注意**：early exit 相对 recurrent 全段在 batch=1 约 1.1–2.0×，batch>1 可能更慢；
  相对 conv 全段通常没有收益。详见 [docs/early_exit.md](docs/early_exit.md)。

### 路径命名约定

后续时延表与报告统一使用下面的**路径名**（指运行路径，不改变模型本身）：

| 路径名 | 含义 | 对应实现 |
|---|---|---|
| **FP-native** | 原始 FP + 原始 ragged 早退（B5） | `Model.forward_stream_ragged` |
| **FP-fast** | 原始 FP + 折叠 chunk/bucket CUDA Graph（B6；batch=1 旧 fast 为其前置版本） | `fast_exit/model.py`、`bucket.py` |
| **FP-custom** | 原始 FP 的自定义 kernel（预留） | — |
| **quant-fp32-state** | 量化 dequant 权重 + FP32 状态（B2 的 `fp32`） | `mode="fp32_state"`（旧 `fp32` 兼容别名） |
| **quant-fake** | 量化 dequant 权重 + 状态 fake-quant | `mode="fp32_fake"` |
| **quant-true** | int8 码/折叠有效权重 + 整数递推 | `mode="int8"` |

注意：`quant-fp32-state` **不是**原始 FP；它仍使用量化权重/量化 tail/激活量化，
只把递推状态换成 FP32。原始 FP 的端到端路径是 FP-native / FP-fast。

### Batch=1 fast 模型（折叠 + CUDA Graph）

`fast_exit/` 把 checkpoint（或已有 bundle）转成一个单文件 `fast.pth`：
扁平参数、batch=1 专用、GPU 侧早退策略、可选 CUDA Graph。权重不变，early-exit 接口保留。
这是 **FP-fast** 的 batch=1 版本；B6 的 `FastBucketExitModel` 将其推广到 batch/bucket。

```bash
# 从 exp_dir 或 early_exit bundle 转换；bundle 会自动带上 exit_policy
python scripts/fast_exit.py convert \
    --source exports/ciciot_pixel_eps0.5 \
    --out exports/fast/ciciot_pixel_e0.5.pth \
    --backend cuda_graph --verify

# 逐 step 等价性（默认 atol=2e-5；L≤320 可用 1e-5）
python scripts/fast_exit.py parity \
    --source exports/ciciot_pixel_eps0.5 \
    --fast exports/fast/ciciot_pixel_e0.5.pth \
    --split valid --max-samples 8 --device cuda

# batch=1 延迟：conv 全段 / eager recurrent / fast
python scripts/fast_exit.py bench \
    --source exports/ciciot_pixel_eps0.5 \
    --fast exports/fast/ciciot_pixel_e0.5.pth \
    --max-samples 8 --device cuda
```

RTX 3080 实测（ε=0.5，batch=1）：

| 结构 | conv 全段 | eager recurrent | fast（CUDA Graph） | fast vs eager | fast vs conv |
|---|---:|---:|---:|---:|---:|
| CICIoT pixel | 3.25 ms | 1254 ms | 132 ms | **9.47×** | 0.025×（慢 40×） |
| CICIoT packet | 3.37 ms | 164 ms | 17.6 ms | **9.29×** | 0.191×（慢 5.2×） |

- fast 主要省掉 launch/同步开销；每步仍约 0.14 ms，`break_even_steps` 只有 3.5–3.9 步，
  所以 pixel 仍追不上 conv；packet 已接近，但还差约 5×。
- 详细格式、GPU 侧策略、parity 容差与限制见 [docs/fast_exit.md](docs/fast_exit.md)。

### Quant batch=1 fast（quant-fake + CUDA Graph）

同一套 `fast_exit` 运行时已扩展到 **PTQ / QAT 量化模型**：复用
`QuantS4DClassification` 的量化模块与量化器，状态/池化改为固定 buffer，
支持 `early-exit` 与 `no-early-exit` 两种模式（与 FP-fast 版相同的 payload/CLI 约定）。

```bash
# QAT：no early exit / early exit
python scripts/quant/quant_fast_exit.py convert \
    --source <exp> --quant-ckpt <quant_best.pth> \
    --out exports/fast/qat_packet_noexit.pth --no-early-exit --backend cuda_graph --device cuda
python scripts/quant/quant_fast_exit.py convert \
    --source <exp> --quant-ckpt <quant_best.pth> --early-exit \
    --policy-family conf-static --policy-params '{"tau":0.999,"patience":2,"rho_min":0.2}' \
    --out exports/fast/qat_packet_e.pth --backend cuda_graph --device cuda --verify

# PTQ：从 FP best.pth + ptq_eval JSON 重建（需 valid 校准数据）
python scripts/quant/quant_fast_exit.py convert \
    --source <exp> --ptq-json <exp>/quant_gelu/ptq_paper_w4a6.json --ptq-label paper_w4a6 \
    --data-dir <dataset_root> --early-exit --policy-json exit_policy.json \
    --out exports/fast/ptq_packet_e.pth --backend cuda_graph --device cuda

python scripts/quant/quant_fast_exit.py parity --fast fast.pth --split valid --max-samples 8 --device cuda
python scripts/quant/quant_fast_exit.py bench  --fast fast.pth --split valid --max-samples 4 --device cuda
```

- RTX 3080 / CIC packet QAT-w4a6：fast early-exit **77.6 ms**（132 步）vs eager streaming
  674.8 ms（**8.7×**）、eager full 1449 ms（**18.7×**）；no-exit 179.9 ms（8.1×/8.8×）。
- parity：逐 step max\|Δ\| ≈ 1e-6，`stop_step`/预测完全一致。
- 每步约 0.56 ms（FP-fast 约 0.14 ms），差额来自每步状态/激活量化器；详见
  [docs/quant_fast_exit.md](docs/quant_fast_exit.md)。

### quant-true 推理（Phase A）

PTQ/QAT 仍用 quant-fake；推理时可用 `to_true_quant(model)` 把 SSM 递推核切到
INT8 整数参考路径（A/B/state/C + Q28 requant），支持 GELU/qGELU、早退与
CUDA Graph：

```python
from quant.true_quant import to_true_quant
to_true_quant(model)     # 仅推理；train() 会拒绝
```

```bash
python scripts/quant/true_quant_eval.py --datasets cic_packet \
    --variants ptq_a8,ptq_w4a6,qat_w4a6 --split test --device cuda
```

CIC/Android × packet/compressed × PTQ-INT8/PTQ-W4A6/QAT-W4A6 共 12 个模型，
quant-true vs quant-fake test acc 最大 |Δ|=0.31pp。详见 [docs/true_quant.md](docs/true_quant.md)。

### Batch CUDA Graph（no early exit，B=8/32）

`fast_exit/batch_graph.py` 对固定 `(B,L)` 的全段前向（FP（原始 FP）conv /
FP（原始 FP）recurrent / quant-fake（QAT/PTQ））做整段 CUDA Graph 捕获；
不涉及早退，用于 batch 化吞吐基线：

```bash
python scripts/batch_graph_eval.py --source <exp> --kind qat \
    --quant-ckpt <quant_best.pth> --batch-sizes 1,8,32 \
    --split valid --max-batches 4 --device cuda
```

RTX 3080 实测（packet L=320）：FP 全段 batch graph（recurrent，原始 FP）B=32
**0.633 ms/样本**（4.96×）；quant-fake（QAT）B=32 **2.30 ms/样本**（6.8×）；
FP 全段 batch graph（conv，原始 FP）B=32 已接近必要计算（1.19×）。
详见 [docs/batch_graph.md](docs/batch_graph.md)。

### Phase B B0/B1：quant-fp32-state / quant-fake vs quant-true 递推 kernel

`quant/int_kernel.cu` 用同骨架（warp-per-(batch,head)、状态寄存器、warp 归约）
实现 B0（quant-fp32-state / quant-fake）与 B1（quant-true：int8 码 + int32 累加 +
QF requant）。RTX 3080、CIC packet QAT：**B32 quant-true/quant-fp32-state = 1.07×**、
pixel B32 **1.02×**；B1 为 1.42—1.54×（延迟受限）；quant-true kernel 与同 F
整数参考逐元素 0.0 误差。

```bash
bash quant/build_int_kernel.sh
python scripts/quant/int_kernel_eval.py --source <exp> --quant-ckpt <quant_best.pth> \
    --data-dir <data> --batch-sizes 1,8,32 --device cuda
```

详见 [docs/int_kernel_b01.md](docs/int_kernel_b01.md)。

### Phase B2：B0/B1 接入整模型

`CudaRecurrenceBackend` 把每层 SSM 递推替换为 B0/B1 kernel（层尾仍 PyTorch）；
支持 `--clip`（quant-true kernel per-head clip，0=关闭）。CIC packet 全量 test：
**quant-true vs quant-fake +0.41pp（QAT）/+0.31pp（PTQ）**；B=32 整模型
**quant-true/quant-fp32-state = 1.04×**（QAT）/1.13×（PTQ），相对 quant-fake
整段 CUDA Graph 约 12.6×。

```bash
python scripts/quant/b2_eval.py --source <exp> --quant-ckpt <quant_best.pth> \
    --data-dir <data> --split test --batch-sizes 1,8,32 --device cuda
```

详见 [docs/b2_full_model.md](docs/b2_full_model.md)。

### Phase B3：CUDA Graph + chunked early-exit

- B2 整模型 CUDA Graph（B=1/8/32）：B=1 **0.58 ms/批**、B=8 1.20 ms/批、
  B=32 5.37 ms/批；quant-true graph ≈ quant-fake graph（1.03—1.06×）。
- chunked early-exit 原型（test 全量，chunk=16）：quant-true exit_acc 93.90%、Δ−0.36pp、
  mean steps 166.4、work 52.0%；功能可用，但墙钟（6.5 ms/样本）仍慢于整模型
  graph（0.168 ms/样本），bucket/warp 级 GPU 策略尚未实现。

详见 [docs/b3_graph_early_exit.md](docs/b3_graph_early_exit.md)。

### Phase B4：bucket CUDA Graph 早退

- chunked early-exit 改为 **bucket graph（1..32）+ 向量化 conf-static 策略**：
  chunk32 墙钟 **6.37 → 0.404 ms/样本（15.8×）**；
- 与 quant-true 整模型 graph（0.168 ms/样本，B=32）相比：chunk160 0.202 ms（1.20× 慢）、
  chunk128 0.222 ms、chunk64 0.270 ms；**可行精度下整模型 graph 仍最快**；
  tau=0.9 可到 0.159 ms 但 acc 崩到 59.4%。

详见 [docs/b4_bucket_graph.md](docs/b4_bucket_graph.md)。

### Phase B5：packet 早退 ε=0.5（重新标定 + batch 1/8/32）

- 预热门控前缀不分 chunk（gate=ceil(rho_min·L)-1），只对门控后做 chunk；
- valid 上对 FP-native / quant-fake / quant-true 分别重搜 conf-static（ε=0.5）；
  CIC：FP-native 98.82%，PTQ-INT8 97.80%，PTQ-W4A6 95.13→95.59
  （quant-fake→quant-true），QAT-W4A6 94.26→94.46；早退 Δ：FP-native 0.10、
  PTQ-INT8 quant-fake/quant-true 0.26/0.67、PTQ-W4A6 0.00/0.05、QAT 0.26/0.51pp；
- batch 1/8/32 时延（CIC，ms/样本）：FP-native 188.5/44.7/13.4；
  quant-true B32 约 0.27—0.31 ms；Android 类似。

详见 [docs/b5_packet_early_exit.md](docs/b5_packet_early_exit.md)。

### FP-fast batch / bucket CUDA Graph

- `FastExitPolicy`/`FastS4DExitModel` 支持 batch；新增 `FastBucketExitModel`
  （chunk=32 的 mask-free chunk 图 + 向量化 conf-static + active-bucket 切换），
  复用 `FastS4DExitModel` 的 `_step_core`；
- CIC packet：B=1 bucket **13.66 ms/样本**（FP-native 188.5，**13.8×**）；
  B=32 bucket **1.417 ms**（FP-native 13.37，**9.4×**）；B=32 全量 test
  **1.170 ms/样本**，acc 98.719%；
- Android B=32 全量 **1.358 ms/样本**，acc 83.527%；B=8 vs B=1 逐样本差 3.8e-6；
- 早退在 B=1 有效（13.66 vs 25.81），B=8/32 收益很小；packet 上 FP 最优仍是
  无早退全段 graph（FP 全段 graph：conv B32 0.070 ms / recurrent 0.633 ms，原始 FP）。

详见 [docs/fp_fast_bucket.md](docs/fp_fast_bucket.md)。

### Phase B6：bucket chunk 全策略与固定截断（CIC + Android）

- 5 类自适应（`conf-static / margin-static / combo-static / conf-annealed /
  conf-3stage`）统一接入共享 chunk 策略引擎；自适应均带预热门控前缀图；
  默认 `chunk=32`；FP-fast 与 quant-fake/quant-true 均支持；
- 固定截断按“截断到 T + `family=none`”走 noearly bucket chunk：FP/quant-true
  全量 noearly 与标定期望 0.00pp 偏差，quant-fake 功能全兼容但有 3 个
  0.6–0.8pp 的 kernel 路径差异；quant pixel 只做特殊固定截断（`T*`）；
- 复用：FP 5 类/quant-fake 5 类与截断用旧标定；FP 截断由旧 FP trace 补 T；
  quant-true 全部按 B32 chunk 轨迹重标定（TF32 下 true 轨迹有 batch 相关内容，
  选用 B32 与运行时 full 对齐）；
- 最终只报两组延迟（test 子集，3 次重复中位数，B=1/8/32）：标定最优自适应
  vs full；conf-static + 固定截断 vs full。完整数值和注意点见
  [docs/b6_bucket_chunk_all.md](docs/b6_bucket_chunk_all.md) 与
  [docs/b6_results.md](docs/b6_results.md)。

### Phase B7：全量 test 的 noearly / conf-static 与 quant 时延比

- 范围：CIC + Android × {packet, compressed} × FP-fast + (PTQ-W4A6, PTQ-INT8,
  QAT-W4A6) × {fakequant, truequant}，B=1/8/32，**test 全量**；
- FP 使用 **FP-fast（CUDA Graph bucket/chunk）**，不是默认 FP；noearly 为满 L；
- 给出每组 acc / 平均退出步数 / 平均单样本时延（3 次全量 pass 中位数），
  以及 noearly 下 fake/FP、true/FP、true/fake 时延比；
- PTQ-INT8 true 的 conf-static 为新增 B32 重标定；完整表见
  [docs/b7_full_test_all_models.md](docs/b7_full_test_all_models.md) 与
  [docs/b7_full_test.md](docs/b7_full_test.md)。

### Phase B8：CIC packet 三 seed 的 PTQ 单变量位宽扫描

- 基线为全参数组 **INT16**；分别只改变 A、B、C、D、state x、activation act、
  other 非 SSM 权重之一，扫描 INT8/6/4/2，其余参数组保持 INT16；
- 三个训练 seed（0/1/2），同一 512 样本 test 子集、同一 128 样本 valid 校准集；
  PTQ：per-head、asymmetric、static、percentile=99.999、GELU；
- 结果给出每组的 3 seed 准确率、均值、min/max（上下限）、均值±std 与相对
  INT16 基线的配对 Δ；完整表见 [docs/b8_ptq_seed_sweep.md](docs/b8_ptq_seed_sweep.md)。

---

## 量化（可选）

量化代码（论文 *Quantizing Small-Scale State-Space Models for Edge AI*）已合并进本仓库，
入口在 `scripts/quant/`，详细说明见 [docs/quantization.md](docs/quantization.md)。

```bash
# PTQ：论文异构方案（W4A6，Ā 与状态 8-bit）
python scripts/quant/ptq_eval.py --ckpt-dir <exp_dir> --preset paper --max-samples 256

# 按序列位置的混合精度：前 800 token 8-bit，其余 4-bit
python scripts/quant/ptq_eval.py --ckpt-dir <exp_dir> \
    --quant-config configs/quant/segment_8_4.yaml

# QAT 微调（每个策略都从同一份 FP 权重独立出发）
python scripts/quant/qat_train.py --ckpt-dir <exp_dir> \
    --quant-config configs/quant/segment_8_4.yaml --tag seg84 --epochs 2
```

- 支持两类混合精度：**按参数分组**（Ā/B̄/C/D/状态/激活/权重各自位宽）与
  **按序列位置分段**（`segment_bits`，例如 `0:800:8,800::4`）；
- 量化只走递推模式（卷积/FFT 路径未量化）；
- 产物：PTQ 的 `--out result.json`、QAT 的 `<exp>/quant_qat_<tag>/{quant_best.pth,qat_report.json}`。

---

## 代码结构

```text
.
├── scripts/train.py         # 训练唯一实现（根目录三个 train*.py 是它的薄壳）
├── train_log_patch.py       # 训练入口（薄壳）
├── train_log.py             # 训练入口（薄壳）
├── train.py                 # 训练入口（薄壳）
├── test.py                  # 评估入口
├── finetune.yaml            # 微调配置（ISCXVPN2016，含早停）
├── finetune_no_earlystop.yaml  # 微调配置（关闭早停）
├── pretrain.yaml            # 预训练配置
├── datasets/
│   ├── specs.py             # InputSpec + tokenizer 注册表 + d_input/序列长度推导
│   ├── dataloader.py        # SafeImageFolder + build_dataset/build_loaders
│   ├── manifest.py          # 样本校验结果缓存（.cache/manifests）
│   ├── transforms.py        # 灰度/归一化 + tokenizer 组装
│   └── tokenizer.py         # 五种序列化方式（含 d_input / seq_len 元数据）
├── models/
│   ├── kernels/             # S4D 参数初始化、离散化、卷积核/循环核
│   ├── layers/              # S4DLayer；s4.py / s4d.py 为上游参考实现
│   ├── backbones/           # S4DBackbone（forward / forward_step / reset_state）
│   └── networks/            # 分类（含流式）、重建两个 Model（+ recurrent 别名）
├── optim/optimizer.py       # AdamW + SSM 参数分组 + CosineAnnealing
├── policies/
│   ├── base.py              # 策略注册表 + 默认不早退
│   └── conf_step_exit.py    # 固定 conf / margin / combo / 动态 / 三段阈值
├── early_exit/              # 自动标定 + bundle + 运行时 API
│   ├── config.py            # ExitSpec + policy_from_params
│   ├── traces.py            # 逐样本轨迹 + 内容指纹缓存
│   ├── search.py            # 网格 / 回放 / 受约束选择
│   ├── calibrate.py         # 编排：trace -> search -> bundle
│   ├── bundle.py            # 保存/加载/校验/单文件导出
│   ├── runtime.py           # ExitModel + load_exit_model + evaluate
│   ├── cli.py               # calibrate / show / evaluate / infer / export
├── fast_exit/               # batch=1 折叠模型 + CUDA Graph
│   ├── graph.py             # GraphStepper（FP-fast/quant-fake 共用的 graph 运行时）
│   ├── model.py             # FastS4DExitModel + load_fast_exit_model
│   ├── bucket.py            # FastBucketExitModel（FP-fast batch/bucket chunk graph）
│   ├── policy.py            # GPU 侧阈值/停止条件
│   ├── convert.py           # checkpoint/bundle -> 单文件 fast.pth
│   ├── parity.py            # 逐 step 等价性
│   ├── bench.py             # conv vs eager vs fast
│   ├── quant_model.py       # QuantFastS4DExitModel（quant-fake fast）
│   ├── quant_convert.py     # PTQ/QAT -> fast_quant.pth
│   ├── quant_parity.py      # quant fast vs streaming 等价性
│   ├── quant_bench.py       # eager full / eager stream / quant fast
│   ├── batch_graph.py       # 固定 (B,L) 整段 CUDA Graph（no early exit）
│   └── batch_bench.py       # eager vs batch graph 延迟/吞吐
├── quant/                   # 量化库（伪量化 / 量化核 / 校准 / QAT / 显存估算）
├── scripts/quant/           # 量化入口：ptq_eval / qat_train / diag_components
├── scripts/early_exit.py    # 早退标定/打包/评估/推理 CLI
├── scripts/fast_exit.py  # batch=1 fast 转换/等价性/延迟 CLI
├── scripts/fp_fast_bucket_eval.py    # FP-fast batch/bucket CUDA Graph 实测 CLI
├── scripts/quant/quant_fast_exit.py  # quant-fake batch=1 fast CLI
├── scripts/batch_graph_eval.py       # FP（原始 FP）/quant-fake batch graph 实测 CLI
├── configs/quant/           # 量化策略文件（含按序列位置分段）
├── docs/quantization.md     # 量化实验说明
├── docs/early_exit.md       # 早退工程化说明
├── docs/fast_exit.md  # batch=1 折叠 + CUDA Graph（FP-fast batch=1）说明
├── docs/quant_fast_exit.md  # quant-fake batch=1 fast 说明
├── docs/batch_graph.md      # batch CUDA Graph（no early exit）说明
├── docs/true_quant.md       # quant-true 推理（Phase A）说明
├── docs/int_kernel_b01.md   # Phase B B0/B1 persistent kernel
├── docs/b2_full_model.md    # Phase B2 整模型接入
├── docs/b3_graph_early_exit.md  # Phase B3 CUDA Graph + chunked early-exit
├── docs/b4_bucket_graph.md  # Phase B4 bucket CUDA Graph 早退
├── docs/b5_packet_early_exit.md  # Phase B5 packet ε=0.5 早退与 batch 1/8/32
├── docs/b6_bucket_chunk_all.md  # Phase B6 全策略 bucket chunk 与固定截断
├── docs/b6_results.md  # Phase B6 两组延迟对比结果表（自动生成）
├── docs/b7_full_test_all_models.md  # Phase B7 全量 test / FP-fast / quant 时延比
├── docs/b7_full_test.md  # Phase B7 逐模型逐 batch 结果表（自动生成）
├── docs/accelerated_inference_report.md  # 加速推理技术报告（FP graph / true quant / bucket early exit）
├── docs/b8_ptq_seed_sweep.md  # Phase B8 三 seed PTQ 单变量位宽扫描
├── docs/fp_fast_bucket.md  # FP-fast batch / bucket CUDA Graph
├── engine/
│   ├── trainer.py           # 唯一训练循环（train/eval/早停/保存）
│   ├── checkpoint.py        # 加载/保存/恢复 + prepare_for_inference 顺序
│   ├── logging.py           # train.log + meta.json
│   └── metrics.py           # 指标、分类报告、混淆矩阵（评估入口共用）
├── tests/                   # 护栏测试（kernel parity / checkpoint 兼容 / early-exit API）
├── src/                     # 上游 state-spaces/s4 代码快照（运行时只用 src.models.nn）
├── extensions/kernels/      # 上游可选 CUDA 扩展（当前 S4D 路径不需要）
├── archive/                 # 已归档的上游 demo / train_full / 旧 README
├── pyproject.toml / uv.lock / requirements.txt
└── experiments/             # 训练产物（未纳入版本控制）
```

> `.cache/manifests/` 存放数据集样本校验缓存，`.cache/exit_traces/` 存放 early-exit 逐样本轨迹
> （均已被 `.gitignore` 忽略）：缓存键包含权重/配置哈希，换权重或改配置会自动失效。

---

## 已知限制

- **单卡、小显存**：本仓库在 4 GB 显卡上验证；显存不足时优先降 `--batch_size` 或 `--d_model`。
- **循环核训练很慢**：`--kernel_type recurrent` 已可用，但它是逐步 Python 循环（L=1600 时训练代价远高于 FFT 卷积核）；常规训练仍建议 conv，循环核主要用于推理/量化实验。
- **`img_size` 不参与缩放**：序列长度由图片实际尺寸与 tokenizer 决定，`--img_size` 目前仅为兼容保留。
- **预训练数据缺位**：`pretrain.yaml` 指向 `pretrain_dataset`，需自行准备 `<data_dir>/pretrain_dataset/train/<class>/*.png`。
- **循环核推理开销**：长序列（如 L=1600）逐步推理明显慢于 FFT 卷积核，仅适合流式/早退场景。
- **流式模式要求循环核**：`streaming=True` 只接受 `kernel_type='recurrent'`；conv 训练的权重可以直接加载（键名一致），但流式前向会走递推实现。
- **早退的延迟收益有限**：相对 recurrent 全段，batch=1 约 1.1–2.0×；batch>1 由于 ragged
  batch 缩小、GPU 利用率下降，可能只有 0.64–1.17×；相对 conv 全段通常为负（每步 Python
  开销约 0.9 ms，盈亏平衡点仅 4–5 步）。详见 [docs/early_exit.md](docs/early_exit.md)。
- **早退参数必须按结构标定**：warm-up 不能全局用 10%（CICIoT pixel 需要 0.6）；阈值与
  `n` 也随 dataset/tokenizer 变化。`early_exit/` 会用 valid 自动标定，但 test 只应评一次。
- **量化只覆盖递推模式**：`quant/` 的伪量化作用在循环核上，FFT 卷积路径未量化；
  按序列位置的分段位宽只影响运行时量（状态与激活），权重仍按参数分组设位宽。
- **`SafeImageFolder` 启动校验**：首次会做一次 `PIL.Image.verify()`，之后走 `.cache/manifests/` 缓存；数据变动会自动失效。

---

## 上游代码与引用

`src/`、`extensions/`、`example*.py`、`train_full.py`、`models/layers/s4.py`、`models/layers/s4d.py` 来自
[state-spaces/s4](https://github.com/state-spaces/s4)（S4 / S4D / SaShiMi / S4ND 官方实现），保留用于参考与复用。
本仓库的 S4D 主路径（`models/kernels/`、`models/layers/s4d_layer.py`）是在其基础上拆分、重写得到的。

如果使用本仓库或上游代码，请引用：

```bibtex
@inproceedings{gu2022efficiently,
  title={Efficiently Modeling Long Sequences with Structured State Spaces},
  author={Gu, Albert and Goel, Karan and R\'e, Christopher},
  booktitle={The International Conference on Learning Representations ({ICLR})},
  year={2022}
}

@inproceedings{gu2022s4d,
  title={On the Parameterization and Initialization of Diagonal State Space Models},
  author={Gu, Albert and Gupta, Ankit and Goel, Karan and R\'e, Christopher},
  booktitle={Advances in Neural Information Processing Systems ({NeurIPS})},
  year={2022}
}
```
