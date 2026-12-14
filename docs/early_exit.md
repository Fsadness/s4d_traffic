# Early Exit：从 checkpoint 到可部署的早退模型

本文说明 `early_exit/` 包的设计与用法：给定一个**已完成训练**的 S4D 分类 checkpoint、
一个精度损失预算 `ε` 和一个 early-exit 方案，自动完成轨迹抽取、参数搜索、打包与加载。

> 命名：本文的原始 FP 模型 + ragged 早退即 **FP-native**；conv 全段是原始 FP 的
> 全段前向（无早退）；FP-fast / quant-fake / quant-true 见 README 命名约定。

> 核心事实：early exit 是**推理期策略**，不改变权重。所谓“新模型”是一个
> **bundle**：原 `best.pth` + `config.yaml` + `exit_policy.json` + 标定证据 + manifest。
> `load_exit_model()` 把权重和策略一起加载，得到一个可早退的 `ExitModel`。

---

## 1. 它解决什么问题

训练产物只有权重和配置；推理时“第几步可以停”需要按模型、数据集、结构分别标定。
手工调 `tau / patience / warmup` 容易在 valid 上过拟合，也容易把“均值置信度高”
误当成“每个样本都该早退”。

`early_exit` 提供一条固定流水线：

```text
exp_dir (best.pth + config.yaml)
   │
   ├─ 1. 逐样本轨迹（valid，缓存）
   │     conf / margin / pred / correct / y
   │
   ├─ 2. 受约束搜索
   │     family × params → Δacc ≤ ε → min mean_steps（或 p95）
   │
   ├─ 3. bundle
   │     best.pth + config + exit_policy + calibration + manifest
   │
   └─ 4. load_exit_model(bundle).predict(x)
```

它不是：

- 不是重新训练，不修改权重；
- 不是量化；不改变 S4D kernel；
- 不保证相对 conv 全段的端到端延迟收益（见 §7）。

---

## 2. 快速开始

```bash
cd /mnt/c/Users/Fsadness/Desktop/models/research/s4d
source .venv/bin/activate

# 1) 标定 + 打包（默认 valid 全量；--quick 用于冒烟）
python scripts/early_exit.py calibrate \
    --exp-dir experiments/new/s4d_classification/20261029_034347 \
    --epsilon 0.5 \
    --family auto \
    --out exports/ciciot_pixel_eps0.5

# 2) 查看
python scripts/early_exit.py show --bundle exports/ciciot_pixel_eps0.5

# 3) 冻结后评估（test 只评一次）
python scripts/early_exit.py evaluate \
    --bundle exports/ciciot_pixel_eps0.5 --split test

# 4) 推理
python scripts/early_exit.py infer \
    --bundle exports/ciciot_pixel_eps0.5 \
    --input sample.npy --out preds.npz
```

`--family` 是**必填**的：可以是 `auto`（搜索全部 5 族）或具体族。选 `auto` 时按
`Δacc ≤ ε` 过滤，再按 `(mean_steps, p95_steps, 复杂度)` 选最优。

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--epsilon` | 必填 | 允许的精度损失，**百分点**（0.5 = 0.5 pt） |
| `--family` | 必填 | `auto` / `conf-static` / `margin-static` / `combo-static` / `conf-annealed` / `conf-3stage` |
| `--objective` | `mean_steps` | 或 `p95_steps` |
| `--tail-ratio` | 无 | 硬约束 `p95_steps <= ratio * L` |
| `--max-samples` | 0（全量） | 冒烟时限制 valid 样本数 |
| `--quick` | 关 | 缩小搜索网格（约 1/4） |
| `--no-refine` | 关 | 关闭最优点附近的局部细化 |
| `--no-fallback` | 关 | 无可行解时报错，而不是回退 `none` |
| `--single-file` | 关 | 额外导出 `<out>.pth` |
| `--cache-dir` | `.cache/exit_traces` | 轨迹缓存 |
| `--refresh-cache` | 关 | 强制重算轨迹 |
| `--overwrite` | 关 | 允许覆盖非空输出目录 |

`calibrate` 的退出码：`0` 可行；`2` 无可行策略但已回退 `none`；`1` 参数/数据错误。

---

## 3. 标定算法

### 3.1 轨迹

- 用 `Model.forward_step_logits`（精确逐步路径）在 **valid** 上跑一遍；
- 每条样本、每一步记录 `conf/margin/pred/correct`；
- `full_acc` 取最后一步的 accuracy；`Δacc = full_acc - acc_at_exit`（百分点）。

缓存键：

```text
sha256(best.pth) + sha256(config.yaml) + split + max_samples
+ trace_mode(exact/approx) + "trace-v1"
```

权重/配置变化会自动失效；同一权重重复标定不会重跑模型。缓存默认在
`.cache/exit_traces/`（已被 `.gitignore` 忽略）。

### 3.2 搜索

| family | 参数 | 标准网格 |
|---|---|---:|
| `conf-static` | τ, n, ρ_min | 280 |
| `margin-static` | τ_margin, n, ρ_min | 240 |
| `combo-static` | τ_conf, τ_margin, n, ρ_min, stable | 108 |
| `conf-annealed` | τ_hi, τ_lo, γ, n, ρ_min | 216 |
| `conf-3stage` | τ1..3, n1..3, b1/b2, ρ_min | 72 |

- `auto` 全搜约 916 个配置；单结构、N≈2000–14000，GPU 上通常几十秒到几分钟；
- `quick` 约 140 个，用于冒烟；
- 选中后再在邻域做最多 40 个局部细化（`--no-refine` 关闭）。

### 3.3 选择规则

```text
feasible = { c : Δacc(c) <= ε }
if tail_ratio: feasible = { c : p95_steps(c) <= tail_ratio * L }

if feasible:
    best = min(feasible,
               key=(mean_steps, p95_steps, complexity)  # objective=mean_steps
               或 (p95_steps, mean_steps, complexity))  # objective=p95_steps
else:
    best = none（跑满 L），feasible=False
```

- “永不退出”在数学上满足 `Δacc=0`，但它不是 early exit；搜索会排除
  `mean_steps == L` 的策略，无可行解时显式回退 `none`。
- 所有候选写入 `calibration.csv`，不只保留最优点。
- **test 不参与搜索**；`evaluate` 只评估冻结后的 bundle。

---

## 4. Bundle 格式

```text
exports/ciciot_pixel_eps0.5/
├── best.pth                 # 原权重副本（保持训练产物文件名）
├── config.yaml              # 原配置副本
├── exit_policy.json         # family + params + ε + valid 指标
├── calibration.json         # spec / trace 指纹 / baseline / 选中项
├── calibration.csv          # 所有候选（可审计）
├── manifest.json            # 版本、git commit、文件 SHA256
└── README.md                # 该 bundle 的用法
```

### `exit_policy.json`

```json
{
  "schema_version": 1,
  "family": "conf-static",
  "params": {
    "tau": 0.999,
    "patience": 1,
    "rho_min": 0.6,
    "rho_max": 1.0,
    "require_stable_pred": false
  },
  "policy": "conf-static(tau=0.999, n=1, rho=[0.6,1.0], stable=False)",
  "epsilon": 0.5,
  "epsilon_unit": "pt",
  "objective": "mean_steps",
  "tail_ratio": null,
  "feasible": true,
  "valid_metrics": {
    "full_acc": 98.73,
    "acc": 98.34,
    "delta_acc": 0.39,
    "mean_steps": 1023.72,
    "p95_steps": 1600.0,
    "work_pct": 63.98
  }
}
```

### `manifest.json`

```json
{
  "schema_version": 1,
  "created_at": "2026-10-29T21:30:00+08:00",
  "git_commit": "2a57d63...",
  "python": "3.10.13",
  "torch": "1.13.1+cu116",
  "source_exp_dir": "/root/autodl-tmp/experiments/...",
  "trace_fingerprint": "....",
  "files": {
    "best.pth": {"sha256": "...", "bytes": 2449243},
    "config.yaml": {"sha256": "..."},
    "exit_policy.json": {"sha256": "..."},
    "calibration.csv": {"sha256": "..."}
  }
}
```

`load_exit_model(..., verify=True)` 默认校验所有文件哈希；篡改会抛
`BundleIntegrityError`。

### 单文件

```bash
python scripts/early_exit.py export --bundle exports/... --out exit_model.pth
```

单文件包含 `state_dict + exit_policy + config`，但加载仍需要本仓库代码
（模型含复数状态与自定义 kernel，不适合 TorchScript）。

---

## 5. Python API

```python
from early_exit import ExitSpec, calibrate, load_exit_model

spec = ExitSpec(
    epsilon=0.5,
    family="auto",          # 或具体族
    objective="mean_steps",
    tail_ratio=None,
    calibration_split="valid",
    max_samples=None,
    allow_fallback=True,
    refine=True,
    quick=False,
)
res = calibrate(
    exp_dir="experiments/.../20261029_034347",
    spec=spec,
    out_dir="exports/ciciot_pixel_eps0.5",
    device="cuda",
    cache_dir=".cache/exit_traces",
)
print(res.feasible, res.policy.describe(), res.metrics)

model = load_exit_model(res.bundle_path, device="cuda")
logits, info = model.predict(x, mode="ragged", sync_every=8)
steps = info["stop_step"] + 1
```

`ExitModel`：

| 方法 | 说明 |
|---|---|
| `predict(x, mode="ragged", sync_every=8)` | 返回 `(logits, info)`；`logits` 是退出时刻 logits |
| `predict_dense(x)` | 保持 batch 形状的逐步路径，用于对齐/诊断 |
| `evaluate(split_data, split, out_dir=...)` | 真实模型评估；同时跑 full recurrent 基线 |
| `describe()` | 策略、source、feasible、ε、dataset/tokenizer |

`x` 支持 `(B,L,d_input)` 或 `(L,d_input)`。

---

## 6. 运行时与延迟

- `mode="ragged"` 会把已退出样本移出 active batch（真实省算力）；
- `sync_every=8` 每 8 步同步/压缩一次，减少 device->host 开销；`1` 为严格逐步；
- `mode="dense"` 保持 batch 形状，步数会减少但**不会**减少计算，只用于诊断。

v3 实测（RTX 3080，Python 逐步递推，ε=0.5）：

| 结构 | batch=1 vs recurrent | batch=8 vs recurrent | vs conv |
|---|---:|---:|---:|
| CICIoT pixel | 1.13× | 1.17× | 慢 ~380× |
| CICIoT packet | 1.70× | 1.00× | 慢 ~50× |
| Android pixel | 1.99× | 0.64× | 慢 ~210–410× |
| Android packet | 1.49× | 0.64× | 慢 ~50–100× |

- `break_even_steps` 只有 4–5 步；相对 **conv 全段**没有端到端收益；
- batch>1 时 ragged batch 缩小、GPU 利用率下降，Android 结构甚至更慢；
- 策略本身约 0.31 ms/step，ragged 压缩约 0.15 ms/step；要兑现步数收益需要
  CUDA Graph / 融合 kernel 或 per-sample serving。

**部署建议**：若基线是流式 recurrent，batch=1 使用；若基线是 conv，先不要用 early exit
做延迟优化，或先把递推 kernel 做融合。

---

## 7. 常见问题

**Q：没有可行解怎么办？**
默认回退 `none`（跑满 L），bundle 标记 `feasible=false`，`calibrate` 返回码 2。
要强制报错用 `--no-fallback`。可以放宽 ε、增加 `--tail-ratio`、或换 family。

**Q：`--family auto` 选出的族和论文里的固定 conf 不一样？**
auto 按当前 checkpoint 的 valid 轨迹选；单 seed/小样本下可能波动。正式实验建议
显式 `--family` 或在 3 seed 上确认。

**Q：轨迹缓存会命中旧权重吗？**
不会。缓存键包含 `best.pth` 与 `config.yaml` 的 SHA256；换权重/改配置会自动失效。
`--refresh-cache` 可强制重算。

**Q：加载时没有数据集可以吗？**
可以。`load_exit_model` 从 `decoder.weight.shape[0]` 推断类别数，`predict(x)` 只依赖张量；
只有 `evaluate` 需要 `data_dir` 下的 split。

**Q：`evaluate` 为什么跑两遍？**
一遍 early exit，一遍 full recurrent baseline，用于报告真实 `Δacc`。test 只评一次，
不要用它调参。

**Q：bundle 可以改吗？**
`evaluation/` 是附加输出；`best.pth/config.yaml/exit_policy.json` 改动会使 manifest
校验失败。要改策略请重新 `calibrate`，不要手改 `exit_policy.json`。

**Q：和 `scripts/tune_exit_policy.py` 的关系？**
`tune_exit_policy.py` 是批量研究工具（6 结构 × 3 seed × 9 轮、Pareto/报告）；
`early_exit/` 是单 checkpoint 的生产路径。两者共用 `policies/conf_step_exit.py`
的决策函数。

---

## 8. 文件索引

```text
early_exit/
├── config.py      # ExitSpec + policy_from_params
├── traces.py      # 轨迹抽取 + 缓存
├── search.py      # 网格、回放、受约束选择、局部细化
├── calibrate.py   # 高层编排
├── bundle.py      # bundle 保存/加载/校验/单文件
├── runtime.py     # ExitModel + load_exit_model + evaluate
└── cli.py         # argparse 子命令

scripts/early_exit.py       # CLI 薄壳
tests/test_early_exit_api.py
docs/early_exit.md           # 本文
```

实验结果与 9 轮调参见工作区的
`research/early_exit_v3_report.md` 与 `research/early_exit_rule_design_v3.md`。
