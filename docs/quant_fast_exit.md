# Quant Batch=1 Fast Early-Exit 模型（quant-fake + CUDA Graph）

> 命名：`quant-fake` = fake-quant 路径；`FP-fast` = 原始 FP 的折叠 batch=1 fast
> （`docs/fast_exit.md`；B6 已扩展到 batch/bucket）；原始 FP 的 ragged 路径为 FP-native。

本文说明 `fast_exit/` 的 quant-fake 扩展：把 **PTQ / QAT 的量化分类模型**转换成
**batch=1 单文件 fast 模型**，保留与 FP-fast 版相同的 `early-exit / no-early-exit` 接口，
并用 CUDA Graph 消除每步 Python/launch 开销。

> 与 FP-fast 版（`docs/fast_exit.md`）共用同一套 graph/策略/CLI 约定；区别是量化版
> **不折叠成扁平参数**，而是直接复用 `QuantS4DClassification` 的量化模块与量化器，
> 只把状态/池化/final 换成固定 buffer，保证数值与普通 streaming 路径一致。

---

## 1. 快速开始

```bash
# QAT：no early exit（family=none，跑满 L）
python scripts/quant/quant_fast_exit.py convert \
    --source <exp> --quant-ckpt <quant_best.pth> \
    --out exports/fast/qat_packet_noexit.pth --no-early-exit \
    --backend cuda_graph --device cuda

# QAT：early exit（policy 与 FP-fast 版同格式）
python scripts/quant/quant_fast_exit.py convert \
    --source <exp> --quant-ckpt <quant_best.pth> \
    --early-exit --policy-family conf-static \
    --policy-params '{"tau":0.999,"patience":2,"rho_min":0.2,"rho_max":1.0}' \
    --out exports/fast/qat_packet_e.pth --backend cuda_graph --device cuda --verify

# PTQ：从 FP best.pth + ptq_eval JSON 重建并校准
python scripts/quant/quant_fast_exit.py convert \
    --source <exp> --ptq-json <exp>/quant_gelu/ptq_paper_w4a6.json \
    --ptq-label paper_w4a6 --data-dir <dataset_root> \
    --early-exit --policy-json exit_policy.json \
    --out exports/fast/ptq_packet_e.pth --backend cuda_graph --device cuda

# 等价性 / 延迟
python scripts/quant/quant_fast_exit.py parity --fast fast.pth --split valid --max-samples 8 --device cuda --data-dir <dataset_root>
python scripts/quant/quant_fast_exit.py bench  --fast fast.pth --split valid --max-samples 4 --device cuda --data-dir <dataset_root>
```

Python API：

```python
from fast_exit.quant_convert import convert_quant_fast_model, load_quant_fast_model

payload, path = convert_quant_fast_model(
    source="<exp>", quant_ckpt="<quant_best.pth>",
    out_path="exports/fast/qat_packet_e.pth",
    family="conf-static", params={"tau": 0.999, "patience": 2, "rho_min": 0.2},
    backend="cuda_graph", device="cuda",
)
fast = load_quant_fast_model(path, device="cuda")
logits, info = fast.predict(x)       # x: (1,L,d_input)
print(info["stop_step"], info["steps"], info["backend"])
```

`--no-early-exit` 等价于 payload 的 `exit_policy={"family":"none","params":{}}`，
会跑满 L，用于与 early-exit 版本做同 checkpoint 的延迟/精度对照。

---

## 2. 单文件 payload（与 FP-fast 版字段统一）

```text
fast_quant.pth
├── format: "s4d-fast-exit-v2-quant"
├── config: {d_input, d_model, d_output, n_layers, prenorm, seq_len, tokenizer, dataset, img_size}
├── exit_policy: {family, params}       # "none" = no early exit
├── backend: "pytorch" | "cuda_graph" | "auto"
├── quant:
│   ├── model_config                   # 重建 QuantS4DClassification
│   ├── quant_config                   # QuantConfig.to_dict()
│   └── state_dict                     # 含权重量化器 scale/zero_point
├── source / source_checkpoint_sha256 / created_at / git_commit
└── parity: {...}                      # convert --verify 时写入
```

与 FP-fast 版一致：`config` 键、`exit_policy` 格式、`backend` 选择（auto/pytorch/cuda_graph）
完全相同；量化信息放在独立的 `quant` 子字段，加载时不需要外部 checkpoint 路径。

---

## 3. 实现要点（复用而非重写）

| 组件 | 复用方式 |
|---|---|
| `fast_exit/graph.py::GraphStepper` | **FP-fast/quant-fake 共用**：fixed buffer 的 CUDA Graph 捕获/回放、fallback、sync_every |
| `fast_exit/policy.py::FastExitPolicy` | **原样复用**：阈值/count/stopped/stop_step 全在 GPU，可被 graph 捕获 |
| `QuantS4DClassification.backbone.forward_step` | **直接调用**：encoder/q_in/各层/q_block 的全部量化算子 |
| `q_head` / `decoder` | **直接调用**：池化后激活量化 + 分类头 |
| `QuantS4DRecurrentKernel.forward_step(u, state=...)` | 新增固定 buffer 原地更新模式，普通 streaming 语义不变 |
| `QuantExitModel` / `load_ptq_exit_model` | PTQ 构建与校准复用（`quant/runtime.py`） |

`QuantFastS4DExitModel._step_core()` 与 FP-fast 版同构：`x_buf → 量化骨干单步 → 冻结
已退出样本的状态/池化 → q_head → decoder → 冻结 final → policy.step`；所有中间状态
都是预分配 buffer，满足 CUDA Graph 回放要求。停止样本的状态用实/虚部分别
`torch.where` 冻结（兼容旧版 torch 的 complex 支持）。

---

## 4. 等价性验收

同一 payload 下，将 fast 模型与“原量化 streaming 模型 + host 策略”比较：
逐 step logits、最终 logits、`stop_step`、预测类别。

RTX 3080 实测（`--atol 1e-4`；实际远低于）：

| 模型 | 模式 | split/samples | max step \|Δ\| | max final \|Δ\| | stop/pred |
|---|---|---|---:|---:|---|
| CIC packet QAT-w4a6 | early-exit | valid / 8 | 9.5e-7 | 0.0 | 完全一致 |
| CIC packet QAT-w4a6 | no early exit | valid / 8 | 9.5e-7 | 0.0 | 完全一致 |
| CIC packet PTQ-w4a6 | early-exit | valid / 8 | 9.5e-7 | 0.0 | 完全一致 |
| CIC packet PTQ-w4a6 | no early exit | valid / 8 | 9.5e-7 | 0.0 | 完全一致 |
| CIC pixel QAT-w4a6 | early-exit | valid / 4 | 4.8e-7 | 2.4e-7 | 完全一致 |

结论：fast 路径与普通 streaming 路径数值等价（差异仅 float32 运算顺序的 ~1e-7），
`stop_step`/预测完全一致；CUDA Graph 捕获后 `graph_error=None`。

---

## 5. 延迟结果（batch=1，RTX 3080）

| 模型 | 模式 | L | mean steps | eager full (ms) | eager stream (ms) | **fast graph (ms)** | vs eager full | vs eager stream |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CIC packet QAT-w4a6 | early-exit | 320 | 132.3 | 1449.2 | 674.8 | **77.6** | **18.7×** | **8.7×** |
| CIC packet QAT-w4a6 | no early exit | 320 | 320.0 | 1452.0 | 1587.6 | **179.9** | 8.1× | 8.8× |
| CIC packet PTQ-w4a6 | early-exit | 320 | 145.0 | 1653.9 | 746.7 | **82.5** | 20.0× | 9.0× |
| CIC packet PTQ-w4a6 | no early exit | 320 | 320.0 | 1435.8 | 1553.1 | **179.9** | 8.0× | 8.6× |
| CIC pixel QAT-w4a6 | early-exit (tau=0.9) | 1600 | 194.5 | 7256.9 | 976.6 | **109.9** | **66.0×** | 8.9× |
| CIC pixel QAT-w4a6 | early-exit (tau=0.999) | 1600 | 1600.0 | 7354.1 | 8369.0 | **897.6** | 8.2× | 9.3× |

- `eager full` = 原模型逐步递推全段（无早退）；`eager stream` = 原模型 streaming + host 策略；
- fast 每步约 **0.56—0.59 ms**；FP-fast 版约 0.14 ms/步，量化版多出的开销来自每步
  状态/激活量化器（多次 `div/round/clamp/mul` 小 kernel），graph 只消除了 launch 开销；
- 相对 eager streaming 稳定 **8.7—9.3×**；early-exit 越早，相对 eager full 的收益越大
  （pixel 例子 66×）。样本数 n=2—4（eager batch1 太慢），每步时间在样本间很稳定。

---

## 6. 文件与命令

```text
fast_exit/
├── graph.py            # GraphStepper（FP-fast/quant-fake 共用）
├── model.py            # FP-fast（继承 GraphStepper）
├── quant_model.py      # QuantFastS4DExitModel
├── quant_convert.py    # QAT/PTQ -> fast_quant.pth；load_quant_fast_model
├── quant_parity.py     # fast vs quant streaming 等价性
├── quant_bench.py      # eager full / eager stream / fast
└── policy.py           # FastExitPolicy（共用）
scripts/quant/quant_fast_exit.py   # convert / parity / bench
tests/test_quant_fast_exit.py
```

---

## 7. 已知限制

- fast 路径只支持 **batch=1**；batch>1 请用 `quant/runtime.py` 的 streaming/prefix 评估；
- 仅支持静态校准（`calibration="static"`）；`segment_bits` 会明确报错；
- CUDA Graph 捕获失败会自动 fallback 到 `pytorch`，`info["graph_error"]` 记录原因；
- 单文件不是 TorchScript；加载需要本仓库代码；
- 每步 ~0.56 ms 主要被量化器小 kernel 占据；若要继续压低，下一步应把
  state update + 状态量化 + C 读出 + D/qGELU + Conv1x1/GLU + 激活量化融合成一个
  Triton kernel（目标 ~0.1—0.2 ms/步），当前未实现。
