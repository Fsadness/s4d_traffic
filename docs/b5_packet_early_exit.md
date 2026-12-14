# Phase B5：packet 早退 ε=0.5（conf-static）最终评估

> 本轮内容：
> 1. **预热门控前缀不分 chunk**：`t < t_min` 的前缀整段一次处理，只有 `t >= t_min`
>    之后才按 chunk 分段（`ChunkGraphEarlyExit(gate_len=ceil(rho_min*L)-1)`）；
> 2. **quant-true 重新标定**：valid 上分别对 FP-native / quant-fake / quant-true
>    重新搜索 `conf-static`（ε=0.5），不再沿用 quant-fake 的阈值；
> 3. 在 **CIC packet / Android packet** 上测 FP-native（原始 FP + ragged）、
>    PTQ-INT8、PTQ-W4A6、QAT-W4A6 的 quant-fake 与 quant-true，batch=1/8/32。

## 1. 实现

- **预热门控前缀**：`ChunkGraphEarlyExit` 新增 `gate_len`，每个 bucket 同时捕获
  前缀图 `(B, gate_len)` 与 chunk 图 `(B, chunk)`；`forward_early` 先把
  `0..gate_len-1` 前缀一次跑完（不判退），再从 `gate_len` 开始 chunk；
  `computed_steps = gate_len + ceil((steps-gate_len)/chunk)*chunk`。
  本轮 `chunk=64`，候选策略 `rho_min∈[0.1,0.8]`，故 gate_len 为 31/63/79/95/127。
- **quant-true 重新标定**：对每个模型在 valid 上收集 prefix logits
  （FP-native：原始 FP 模型；quant-fake：fake quant；quant-true：
  `to_true_quant(F=22)` 真实整数递推），用
  `simulate_exit_fast` 枚举 `tau∈{0.90,0.95,0.98,0.99,0.995,0.999,0.9995} ×
  patience∈{1,2,3,5} × rho_min∈{0.10,0.15,0.20,0.25,0.30,0.40,0.50,0.60,0.70,0.80}`，
  选取 valid Δ≤0.5 且 mean steps 最小者；test 只评一次。
- **运行时**：quant-fake/quant-true 用 bucket CUDA Graph（buckets 1/2/4/8/16/32，
  chunk=64，gate 前缀）；FP-native 用原生 `forward_stream_ragged`（PyTorch，`sync_every=8`）。
  时延在 test 的 512 个样本子集上测量（预热后计时）；精度/步数为 test 全量离线
  replay（CIC n=1951，Android n=4656）。
- 说明：本实现的 quant-true 权重/scale 直接由 quant-fake 的整数码与 scale 得到，
  **没有改变量化 scale**；这里“重新标定”指在 quant-true 模型 valid 轨迹上重搜早退策略。

## 2. 标定与 test 精度（ε=0.5，conf-static）

### CIC packet（n=1951）

| 模型 | 策略 (tau,n,rho_min) | valid Δpp | full_acc | exit_acc | test Δpp | mean steps | work |
|---|---|---:|---:|---:|---:|---:|---:|
| FP-native | .9995,1,.25 | 0.462 | 98.821 | 98.719 | 0.103 | 138.46 | 43.27% |
| PTQ-INT8 quant-fake | .9995,1,.30 | 0.257 | 97.796 | 97.540 | 0.256 | 166.79 | 52.12% |
| PTQ-INT8 quant-true | .999,1,.30 | 0.359 | 97.796 | 97.130 | **0.666** | 156.33 | 48.85% |
| PTQ-W4A6 quant-fake | .995,1,.40 | 0.154 | 95.131 | 95.131 | 0.000 | 180.39 | 56.37% |
| PTQ-W4A6 quant-true | .995,1,.40 | 0.462 | 95.592 | 95.541 | 0.051 | 180.96 | 56.55% |
| QAT-W4A6 quant-fake | .999,1,.20 | 0.411 | 94.259 | 94.003 | 0.256 | 164.64 | 51.45% |
| QAT-W4A6 quant-true | .999,1,.20 | 0.308 | 94.464 | 93.952 | **0.513** | 164.61 | 51.44% |

### Android packet（n=4656）

| 模型 | 策略 (tau,n,rho_min) | valid Δpp | full_acc | exit_acc | test Δpp | mean steps | work |
|---|---|---:|---:|---:|---:|---:|---:|
| FP-native | .9,1,.10 | 0.365 | 84.021 | 83.527 | 0.494 | 150.06 | 46.90% |
| PTQ-INT8 quant-fake | .9,1,.10 | 0.086 | 78.565 | 78.372 | 0.193 | 160.20 | 50.06% |
| PTQ-INT8 quant-true | .9,1,.10 | 0.022 | 78.630 | 78.522 | 0.107 | 160.08 | 50.03% |
| PTQ-W4A6 quant-fake | .9,1,.10 | −0.022 | 72.638 | 72.659 | −0.022 | 190.76 | 59.61% |
| PTQ-W4A6 quant-true | .9,1,.10 | 0.086 | 72.680 | 72.659 | 0.022 | 189.86 | 59.33% |
| QAT-W4A6 quant-fake | .9,1,.10 | −0.043 | 72.981 | 73.003 | −0.022 | 228.21 | 71.32% |
| QAT-W4A6 quant-true | .9,1,.10 | −0.086 | 72.831 | 72.938 | −0.107 | 228.66 | 71.46% |

**观察**：

- quant-true 的 full_acc 与 quant-fake 接近：CIC PTQ-W4A6 quant-true 95.592 vs
  quant-fake 95.131 (+0.46pp)、QAT quant-true 94.464 vs quant-fake 94.259 (+0.20pp)、
  PTQ-INT8 持平 97.796；Android PTQ-INT8 +0.06、PTQ-W4A6 +0.04、QAT quant-true −0.15pp。
- quant-true 重新标定后，多数策略与 quant-fake 相同；CIC PTQ-INT8 quant-true 选了更松的 tau=0.999
  （vs quant-fake .9995），test Δ 扩到 0.666pp（valid 0.359），**略超 ε=0.5**；QAT quant-true
  test Δ=0.513pp 也略超（valid 0.308）。其余模型 test Δ≤0.5；若要求 test 严格
  ≤0.5，需把 valid 预算收紧（如 0.4）或重新搜索。
- 早退精度变化方向与策略有关：Android PTQ-W4A6/QAT 的 exit_acc 与 full 基本持平
  甚至略高；FP-native CIC Δ0.10；Android FP-native Δ0.49（贴近预算）。

## 3. batch=1/8/32 时延（test 512 样本子集，ms/样本）

### CIC packet

| 模型 | B=1 | B=8 | B=32 |
|---|---:|---:|---:|
| FP-native | 188.49 | 44.74 | 13.37 |
| PTQ-INT8 quant-fake | 2.83 | 0.748 | 0.273 |
| PTQ-INT8 quant-true | 2.82 | 0.747 | 0.270 |
| PTQ-W4A6 quant-fake | 2.80 | 0.717 | 0.260 |
| PTQ-W4A6 quant-true | 2.80 | 0.741 | 0.273 |
| QAT-W4A6 quant-fake | 3.29 | 0.955 | 0.311 |
| QAT-W4A6 quant-true | 3.26 | 0.917 | 0.307 |

### Android packet

| 模型 | B=1 | B=8 | B=32 |
|---|---:|---:|---:|
| FP-native | 212.56 | 53.93 | 14.71 |
| PTQ-INT8 quant-fake | 3.39 | 0.890 | 0.305 |
| PTQ-INT8 quant-true | 4.67 | 1.153 | 0.360 |
| PTQ-W4A6 quant-fake | 3.87 | 0.956 | 0.320 |
| PTQ-W4A6 quant-true | 4.04 | 0.988 | 0.337 |
| QAT-W4A6 quant-fake | 4.62 | 0.990 | 0.353 |
| QAT-W4A6 quant-true | 4.61 | 1.021 | 0.359 |

**观察**：

1. quant 早退 bucket graph 随 batch 增大显著摊薄：B1→B32 约 **10—14×**；
   FP-native 约 14—16×，但绝对时延仍比 quant 慢 20—50×（PyTorch 逐 step，
   未做 custom kernel/graph；仅作为“无量化全精度”参考基线）。
2. quant-true vs quant-fake 时延接近（B=32 差 ≤10%）；Android PTQ-INT8 quant-true 在 B=1/8 较慢
   （4.67/1.15 vs 3.39/0.89），与策略/压缩路径有关。
3. quant 早退 B=32 约 0.26—0.36 ms/样本；**仍慢于 quant-true 整模型 CUDA Graph
   （0.168 ms/样本，B=32，无早退）**。早退目前省的是步数/work（43—71%），
   未在墙钟上超过整模型 graph；仅当策略更激进或 batch=1/小 batch 才可能体现优势
   （此处 B=1 早退 bucket graph 约 2.8—4.7 ms/样本，也远慢于 B=1 整模型 graph
   0.577 ms/样本）。
4. 预热门控前缀（`gate_len`）已实现；在 chunk=64 下同策略对比（CIC，B=32）：
   QAT quant-true 0.3265→0.3180 ms（−2.6%）、PTQ quant-true 0.2965→0.2817 ms（−5.0%）、
   QAT quant-fake 0.3035→0.3338 ms（**+10%**）。前缀只有在 `gate_len` 与 chunk 对齐
   （如 gate=127 > chunk=64）时才减少 chunk 数；当 gate<chunk 时新增前缀图反而
   增加开销。当前结果按严格“前缀不分 chunk”实现；若要稳定收益，应让 chunk 对齐
   gate 或仅当 `gate_len ≥ chunk` 时启用前缀。

## 4. 复现

```bash
bash quant/build_int_kernel.sh
# CIC packet（FP-native + PTQ-W4A6 + QAT-W4A6）
python scripts/quant/b5_packet_eval.py --dataset cic_packet \
    --data-dir /root/autodl-tmp/datasets/NetMamba --device cuda \
    --variants ptq_w4a6,qat_w4a6 --eps 0.5 --batch-sizes 1,8,32 \
    --chunk-size 64 --latency-samples 512
# PTQ-INT8（已有 FP-native/其余模型结果时加 --skip-fp）
python scripts/quant/b5_packet_eval.py --dataset cic_packet --skip-fp \
    --variants ptq_int8 --eps 0.5 --batch-sizes 1,8,32 --chunk-size 64
# Android packet 同理换 --dataset and_packet
```

## 5. 限制

- 真值标定仅在 valid 上做；test Δ 可能略超 ε（见 §2）；
- 时延子集 512 样本；runtime 子集准确率与全量离线不一致（受子集/数值路径影响），
  精度以全量离线 replay 为准；
- quant-true 未重做量化 scale 标定（沿用 quant-fake 的整数码/scale）；如需要的是
  “量化 scale 重标定”而非早退策略标定，需要另做；
- FP-native 时延为原生 PyTorch ragged，未优化；quant 早退仍未超过 quant-true 整模型 CUDA Graph；
- 仅 packet；compressed/pixel 未测 B5。
