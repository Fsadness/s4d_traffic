# Batch CUDA Graph（no early exit）

`fast_exit/batch_graph.py` 为**不需要提前退出**的全序列前向提供固定 `(B, L)`
CUDA Graph：把一次 `model(x)` 捕获后反复 replay。支持：

- FP（原始 FP）`kernel_type="conv"`（部署最快的全段前向）；
- FP（原始 FP）`kernel_type="recurrent"`（逐步递推整段）；
- quant-fake（QAT / PTQ）的整段前向（`QuantS4DClassification(streaming=False)`）。

> 命名：本表的 FP conv / FP recurrent 是**原始 FP 全段 batch graph**（无早退），
> 不是 FP-native（ragged）也不是 FP-fast（折叠 chunk/bucket graph）；quant-fake
> 即量化模型的 fake-quant 路径。

不涉及策略/状态/早退；batch 桶必须与捕获时一致（`B=8/32` 分别捕获）。
capture 失败自动 fallback 到 eager，并将原因写入 `graph_error`。

## 1. 用法

```bash
# FP conv / FP recurrent / QAT / PTQ（packet 示例）
python scripts/batch_graph_eval.py --source <exp> --kind fp_conv \
    --batch-sizes 1,8,32 --split valid --max-batches 4 --device cuda

python scripts/batch_graph_eval.py --source <exp> --kind fp_recurrent ...
python scripts/batch_graph_eval.py --source <exp> --kind qat \
    --quant-ckpt <quant_best.pth> ...
python scripts/batch_graph_eval.py --source <exp> --kind ptq \
    --ptq-json <exp>/quant_gelu/ptq_paper_w4a6.json --ptq-label paper_w4a6 \
    --data-dir <dataset_root> ...
```

Python API：

```python
from fast_exit.batch_graph import BatchGraphModel
bg = BatchGraphModel(model, batch_size=32, seq_len=320, d_input=5,
                     device="cuda", backend="cuda_graph")
logits = bg.predict(x)      # x: (32,320,5)，全段前向、无早退
```

## 2. 实测（RTX 3080，CICIoT2022，valid，median）

`eager` = 直接 `model(x)`；`graph` = `BatchGraphModel.predict(x)`；所有列均为
**no early exit**（跑满 L）。所有配置 `max_abs_diff=0.0`、预测 100% 一致。

### 2.1 Packet（L=320，d_input=5）

| 模型 | B | eager ms/样本 | graph ms/样本 | graph 加速 | eager 吞吐 | graph 吞吐 |
|---|---:|---:|---:|---:|---:|---:|
| FP conv（原始 FP） | 1 | 2.955 | 0.515 | 5.74× | 338/s | 1943/s |
| FP conv（原始 FP） | 8 | 0.348 | 0.107 | 3.26× | 2873/s | 9353/s |
| FP conv（原始 FP） | 32 | 0.083 | **0.070** | 1.19× | 12098/s | **14355/s** |
| FP recurrent（原始 FP） | 1 | 103.222 | 12.472 | 8.28× | 10/s | 80/s |
| FP recurrent（原始 FP） | 8 | 12.979 | 1.930 | 6.73× | 77/s | 518/s |
| FP recurrent（原始 FP） | 32 | 3.135 | **0.633** | 4.96× | 319/s | **1581/s** |
| quant-fake（QAT） | 1 | 539.942 | 46.457 | 11.62× | 1.9/s | 21.5/s |
| quant-fake（QAT） | 8 | 62.520 | 6.535 | 9.57× | 16.0/s | 153/s |
| quant-fake（QAT） | 32 | 15.605 | **2.296** | 6.80× | 64.1/s | **436/s** |
| quant-fake（PTQ） | 1 | 511.511 | 46.536 | 10.99× | 2.0/s | 21.5/s |
| quant-fake（PTQ） | 8 | 61.668 | 6.539 | 9.43× | 16.2/s | 153/s |
| quant-fake（PTQ） | 32 | 15.512 | **2.294** | 6.76× | 64.5/s | **436/s** |

### 2.2 Pixel（L=1600，d_input=1）

| 模型 | B | eager ms/样本 | graph ms/样本 | graph 加速 | eager 吞吐 | graph 吞吐 |
|---|---:|---:|---:|---:|---:|---:|
| FP conv（原始 FP） | 8 | 0.562 | 0.538 | 1.04× | 1780/s | 1858/s |
| FP conv（原始 FP） | 32 | 0.360 | 0.355 | 1.01× | 2778/s | 2818/s |
| FP recurrent（原始 FP） | 8 | 63.399 | 9.529 | 6.65× | 15.8/s | 105/s |
| FP recurrent（原始 FP） | 32 | 16.794 | **3.125** | 5.37× | 59.5/s | 320/s |
| quant-fake（QAT） | 8 | 300.414 | 33.127 | 9.07× | 3.3/s | 30.2/s |
| quant-fake（QAT） | 32 | 75.845 | **11.470** | 6.61× | 13.2/s | 87.2/s |

## 3. 解读

1. **graph 对 launch 受限的路径收益最大**：B=1 FP recurrent 8.3×、quant-fake 11.6×；
   batch 越大，eager 本身的 GPU 利用率越高，graph 的“相对加速”反而下降
   （纯 launch 优化被摊薄），但**绝对吞吐仍在 B=32 最高**。
2. **FP conv 已经接近“必要计算”**：packet B=32 只有 1.19×，pixel B≥8 约 1.0×；
对 conv 前向继续做 graph 收益有限，应把优化预算放在 recurrent/quant-fake 上。
3. **quant-fake 整段前向**：B=32 时 packet 2.30 ms/样本、pixel 11.47 ms/样本；
   相对 B=1 的 46.5 / 300 ms 是 ~20× / 26× 的每样本提升（吞吐视角）。
4. **这是 no-early-exit 基线**：它回答的是“整段前向 + batch + graph 能到多少”，
   不包含 early exit 的样本节省；下一步 bucket graphs 的目标是在此基础上让
   batch 内样本仍能提前退出，从而兼顾吞吐与平均步数。
5. 当前 batch fast（早退）仍以 `fast_exit/quant_model.py` 的 batch=1 路径实现；
   batch graph 与早退路径是两套执行模式，后续 bucket runner 需要把二者合并。

## 4. 限制

- 固定 `(B, L)`；换 bucket/长度需重新捕获；
- no early exit（policy=none）；早退仍走 `QuantFastS4DExitModel`（batch=1）；
- 单文件/自定义 kernel 未接入；本模块只包装现有 PyTorch 前向；
- 测量为 valid split 小 batch 数（packet 4 batch、pixel 2 batch）的中位数，用于
  相对比较；绝对吞吐随数据加载、clock 有波动。
