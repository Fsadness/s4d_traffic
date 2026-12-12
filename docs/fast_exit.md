# Batch=1 Fast Early-Exit 模型（折叠 + CUDA Graph）

本文说明 `fast_exit/`：把任意训练好的 S4D 分类 checkpoint（**有/无 early-exit**）
转换成一个**单文件 batch=1 模型**，保留早退接口，并测出它与 conv 全段的真实延迟差。

> 权重不变；fast 模型只是把 batch=1 递推的常量折叠、状态固定、策略放到 GPU 上，
> 并用 CUDA Graph 消除 Python/launch 开销。

---

## 1. 快速开始

```bash
# 从原始 exp_dir 转换（无 policy）；或从 early_exit bundle 转换（自动带 policy）
python scripts/fast_exit.py convert \
    --source exports/ciciot_pixel_eps0.5 \
    --out exports/fast/ciciot_pixel_e0.5.pth \
    --backend cuda_graph --verify

# 逐 step 等价性
python scripts/fast_exit.py parity \
    --source exports/ciciot_pixel_eps0.5 \
    --fast exports/fast/ciciot_pixel_e0.5.pth \
    --split valid --max-samples 8 --device cuda

# 延迟三对照
python scripts/fast_exit.py bench \
    --source exports/ciciot_pixel_eps0.5 \
    --fast exports/fast/ciciot_pixel_e0.5.pth \
    --max-samples 8 --device cuda
```

Python API：

```python
from early_exit.fast import convert_fast_model, load_fast_exit_model

payload, path = convert_fast_model(
    "exports/ciciot_pixel_eps0.5",
    "exports/fast/ciciot_pixel_e0.5.pth",
    backend="cuda_graph",
)
model = load_fast_exit_model(path, device="cuda")
logits, info = model.predict(x)     # x: (1,L,d_input)
print(info["stop_step"], info["steps"], info["backend"])
```

`--source` 可以是：

- 原始训练目录（`best.pth` + `config.yaml`）：默认 policy=`none`，可用
  `--policy-json` 附加一个 `exit_policy.json`；
- `early_exit` bundle（含 `exit_policy.json`）：自动带入策略。

---

## 2. 单文件格式

```text
fast.pth
├── format: "s4d-fast-exit-v1"
├── config: {d_input, d_model, d_output, n_layers, prenorm, seq_len, tokenizer, dataset}
├── params:
│   ├── encoder_w / encoder_b
│   ├── layers[i]: A_bar, B_bar, C, D, W, b, ln_w, ln_b
│   └── decoder_w / decoder_b
├── exit_policy: {family, params} | {family:"none", params:{}}
├── backend: "pytorch" | "cuda_graph"
├── source / source_checkpoint_sha256 / created_at / git_commit
└── parity: {...}   # convert --verify 时写入
```

折叠内容：

- 每层 `A_bar/B_bar/C` 从 `prepare_for_inference()` 的缓存导出；
- `output_linear` 的 `Conv1d(k=1)` 折成 `W (2H,H) + b`，用 `F.linear`；
- `D` 跳连、`GELU`、`GLU`、`LayerNorm` 保持原顺序；
- decoder/encoder 的 `Linear` 保持。
- `C` 保留 `(1,H,N/2)` 形状（不 broadcast）——这能让 GPU 上的 float32 结果与原模型
  逐 step 完全一致；去掉 leading dim 会引入 ~1e-5 的累计漂移。

单文件仍需要本仓库代码加载；它不是 TorchScript（复数 state / 自定义 kernel 不适合）。

---

## 3. Batch=1 专用运行时

`FastS4DExitModel`：

- 每层一个固定 `state` `(1,H,N/2)`；没有 active mask / ragged 索引；
- `pool`、`final`、`x_buf`、`step_t` 都是固定 buffer；
- 早退策略 `FastExitPolicy` 的 `count/stopped/stop_step/prev_pred` 也是 GPU tensor；
- 阈值由 `step_t` / `L` 张量计算（`conf-annealed` 的幂律、`conf-3stage` 的分段）；
- 停止后：
  - `state`、`pool` 的更新被 `torch.where(active, new, old)` 屏蔽；
  - `final` 冻结在退出时刻；
  - `stop_step` 在首次停止时写入（0-based）。
- 每 `sync_every`（默认 8）步才读一次 `stopped`，避免每步 host sync；
- 全部固定 buffer 使 CUDA Graph 可以捕获整个 step（含策略）。

`predict()` 返回：

```python
final_logits, {
    "stop_step": 479,     # 0-based
    "steps": 480,         # 1-based
    "backend": "cuda_graph",
    "graph_error": None,
    "policy": "fast(conf-static, rho=[0.6,1.0], ...)",
}
```

> 注意：`batch=1` 是硬约束；batch>1 请继续用 `early_exit` 的 ragged 路径。

---

## 4. 等价性验收

`parity` 同时比较：

- 原始 `Model(streaming=True, kernel_type="recurrent", policy)`；
- fast 模型（同一 policy）。

检查：

| 项 | 标准 |
|---|---|
| 逐 step logits | `max_abs <= atol`（默认 2e-5；L≤320 可用 1e-5） |
| 最终 logits | 同上 |
| `stop_step` | 完全一致 |
| 预测类别 | 完全一致 |

### 实测

| 场景 | 结果 |
|---|---|
| CPU，CICIoT pixel，L=1600 | **0.0**（逐 step 完全一致） |
| RTX 3080，CICIoT packet，L=320 | max step 6.7e-6，stop/pred 一致 |
| RTX 3080，CICIoT pixel，L=1600 | max step **1.67e-5**，final 1.53e-5，stop/pred 一致 |
| GTX 1650，CICIoT pixel，L=1600 | 同上量级 |

**1.67e-5 在默认 `atol=2e-5` 下通过**：差异来自 float32 复数递推 1600 步的累计
舍入，不是策略/停止语义错误；`stop_step` 与预测类别完全一致。工程建议：

- L ≤ 320：可用 `atol=1e-5`；
- L = 1600：用默认 `atol=2e-5`，并把 1.67e-5 写入验收记录；
- 若业务要求 bit-exact，必须在目标 GPU 上使用同一 kernel 实现（当前 fast 是
  PyTorch 折叠 + CUDA Graph，不保证跨 GPU bit-exact）。

---

## 5. 延迟结果（batch=1）

RTX 3080，ε=0.5，同一 checkpoint：

| 结构 | L | mean steps | conv 全段 | eager recurrent | fast（CUDA Graph） | fast vs eager | fast vs conv |
|---|---:|---:|---:|---:|---:|---:|---:|
| CICIoT pixel | 1600 | 960 | 3.25 ms | 1254 ms | **132 ms** | **9.47×** | 0.025×（慢 40.7×） |
| CICIoT packet | 320 | 122 | 3.37 ms | 164 ms | **17.6 ms** | **9.29×** | 0.191×（慢 5.2×） |

GTX 1650 参考（pixel，L=1600，960 步）：

| conv | eager | fast | fast vs eager | fast vs conv |
|---:|---:|---:|---:|---:|
| 8.60 ms | 1608 ms | 184.5 ms | 8.7× | 0.047×（慢 21×） |

关键量：

- fast 每步约 **0.138–0.144 ms**（含策略与 graph replay）；
- eager recurrent 每步约 0.86–1.3 ms；
- `break_even_steps` 约 **3.5–3.9 步**；
- pixel 要追上 conv 需要 ~3 µs/step，当前 0.14 ms，差 ~40×；
- packet 要追上 conv 需要 ~25 µs/step，当前 0.14 ms，差 ~5.2×。

**结论**：CUDA Graph + batch=1 折叠把 early exit 相对 eager 提升约 **9–10×**，
相对 recurrent 全段约 **11–15×**；但 pixel 仍远慢于 conv，packet 已接近但仍差 5×。
要真正追上 conv，需要下一步的 **Triton 融合 SSM step**（每步 20–40 µs）。

---

## 6. 代码结构

```text
fast_exit/
├── model.py      # FastS4DExitModel / load_fast_exit_model
├── policy.py     # FastExitPolicy：GPU 侧阈值/count/stopped/stop_step
├── convert.py    # checkpoint/bundle -> 单文件 fast.pth
├── parity.py     # 随机/数据集逐 step 等价性
└── bench.py      # conv / eager / fast 延迟

scripts/fast_exit.py  # convert / parity / bench
tests/test_fast_exit.py
```

转换依赖原模型新增的只读钩子：

- `S4DRecurrentKernel.export_folded()`
- `S4DLayer.export_folded()`
- `S4DBackbone.export_folded()`
- `Model.export_folded()`

它们不改变 `forward` 行为。

---

## 7. 已知限制

- 只支持 batch=1；
- CUDA Graph 捕获失败会自动 fallback 到 `pytorch`，`info["graph_error"]` 记录原因；
- `conf-3stage` 的 GPU 策略已实现，但若 graph 捕获因动态 mask 失败，会 fallback；
- 严格 bit-exact 不跨 GPU 保证；L=1600 建议 `atol=2e-5`；
- 单文件不是 TorchScript；加载需要本仓库代码；
- `bench` 的 conv 是同一 checkpoint 的 `kernel_type="conv"` 全段，batch=1；
  比较时不要把它和 batch=64 的吞吐混用。

---

## 8. 下一步（可选）

若要 packet 追上 conv：

1. 用 Triton 融合每层 `state update + C readout + D + GELU/GLU/LayerNorm`；
2. 目标每步 20–40 µs；
3. 用同一套 `parity`/`bench` 验收，容差可放宽到 1e-4，但 `stop_step` 需一致。

pixel（L=1600）不建议继续投入融合 kernel：3 µs/step 的目标不现实，conv 才是部署路径。
