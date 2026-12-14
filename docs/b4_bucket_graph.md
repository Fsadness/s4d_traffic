# Phase B4：chunked early-exit 的 bucket CUDA Graph

> B3 的 chunked early-exit 墙钟受每 chunk 的 tail/逐 token 策略/decoder 拖累
> （6.5 ms/样本，远慢于 quant-true 整模型 graph 0.168 ms/样本）。B4 做两件事：
> ① 把每 chunk 的 **chunk forward + pool/q_head/decoder(logits_all)** 捕获为按
> batch 分桶的 CUDA Graph；② `conf-static` 策略改为 **GPU 向量化**（每 chunk 一次
> 计算所有 token 的 stop/计数），去掉逐 token 策略/解码器调用。
>
> 命名：内部 mode `fp32_fake` = **quant-fake**，`int8` = **quant-true**。

## 1. 实现

- `quant/int_backend.py::ChunkGraphEarlyExit`：
  - bucket = `[1,2,4,8,16,32]`；每个 bucket 捕获一个 chunk graph（固定 B、chunk T）；
  - 图内：`chunked forward（4 层递推 + tail）→ feats → pool_all=cumsum → q_head →
    decoder → logits_all (B,T,dout) → pool_buf 更新`；
  - `t0` 通过 1 元素 buffer 输入图（动态 step 起点）；
  - active batch 按 `ceil` 选最小 bucket 并 padding；chunk 末压缩 states/pool；
  - `conf-static`（非 require_stable_pred）用向量化 run-length 计算：`hit → fail →
    cummax → run → soft/hard → first stop`，每 chunk 约 10 个张量算子；
    其他策略/稳定预测回退逐 token 循环。
- `quant/int_kernel.py`：chunk kernel 支持 `state_out`（固定 state buffer 原地写），
  供 graph 捕获；`quant/int_kernel.cu` 对应 chunk kernel。
- `scripts/quant/b4_eval.py`：eager chunked vs bucket graph（quant-true / quant-fake）。

## 2. 结果（CIC packet QAT，test 全量 n=1951，L=320）

full_acc（quant-fake eager）= **94.26%**；policy `conf-static(tau=0.999, patience=2,
rho=[0.2,1.0])`；chunk=32，early batch=32，buckets 1..32。

| 模式 | 变体 | exit_acc | Δpp | mean steps | computed steps | work(computed) | latency |
|---|---|---:|---:|---:|---:|---:|---:|
| quant-fake | eager | 93.39 | −0.87 | 166.14 | 181.01 | 56.57% | 6.20 ms/样本 |
| quant-fake | **graph** | 93.39 | −0.87 | 166.15 | 181.03 | 56.57% | **0.399 ms/样本** |
| quant-true | eager | 93.85 | −0.41 | 166.39 | 181.50 | 56.72% | 6.37 ms/样本 |
| quant-true | **graph** | 93.85 | −0.41 | 166.31 | 181.42 | 56.69% | **0.404 ms/样本** |

- bucket graph 把 chunked early-exit 从 **6.37 → 0.404 ms/样本（15.8×）**；
- graph 与 eager 的 exit_acc/步数一致（向量化策略与逐 token 语义对齐）；
- bucket graph 捕获耗时 0.65—0.70 s；`graph_errors={}`。

### chunk 大小（quant-true，graph，同 policy）

| chunk | exit_acc | Δpp | computed steps | work(computed) | latency |
|---:|---:|---:|---:|---:|---:|
| 32 | 93.85 | −0.41 | 181.42 | 56.69% | 0.404 ms/样本 |
| 64 | 94.05 | −0.21 | 196.43 | 61.38% | 0.270 ms/样本 |
| 128 | 94.11 | −0.15 | 205.75 | 64.30% | 0.222 ms/样本 |
| 160 | 94.16 | −0.10 | 221.26 | 69.14% | 0.202 ms/样本 |

## 3. 与整模型 CUDA Graph 对比（关键）

B3 的 quant-true 整模型 CUDA Graph（no early exit，B=32，full_acc 94.26%）：
**5.37 ms/批 = 0.168 ms/样本**。

| 方案（B=32，quant-true） | exit/full acc | work | latency |
|---|---:|---:|---:|
| 整模型 graph（no early exit） | 94.26% | 100% | **0.168 ms/样本** |
| 早退 bucket graph，chunk=160 | 94.16% | 69.1% | 0.202 ms/样本（**1.20× 慢**） |
| 早退 bucket graph，chunk=128 | 94.11% | 64.3% | 0.222 ms/样本（1.32× 慢） |
| 早退 bucket graph，chunk=64 | 94.05% | 61.4% | 0.270 ms/样本（1.61× 慢） |
| 早退 bucket graph，chunk=32 | 93.85% | 56.7% | 0.404 ms/样本（2.40× 慢） |
| 早退 bucket graph，chunk=64，**tau=0.9** | 59.41% | 23.8% | **0.159 ms/样本**（0.95×，但精度崩溃） |

**结论**：

1. B4 把早退墙钟从 6.4 ms/样本 压到 **0.40 ms/样本（chunk32）**，接近但仍未超过
   **quant-true 整模型 graph 的 0.168 ms/样本**；chunk 越大越接近（chunk160 1.20×）。
2. 原因：chunk 化把一次 L=320 的完整图拆成多次小图，tail/策略/状态拷贝/bucket
   padding 的固定开销叠加；早退虽省 ~43% 计算（chunk32 实际 56.7% work），但
   省下的计算不足以抵消 chunk 开销。chunk160 省 ~31%，开销也小，仍差 20%。
3. 只有在策略更激进（tau=0.9，work 23.8%）时早退 graph 才略快（0.159 ms/样本），
   但 exit_acc 崩到 59.4%，不可用；**当前 B=32 下“跑满整模型 CUDA Graph”仍是
   精度/时延的最优选择**。
4. 早退的潜在收益场景：B=1/小 batch（整模型 graph 每样本 0.56 ms，早退 bucket
   graph 未测）、或更严格预算下 + 重标定策略；以及把 tail 融合/整段策略 GPU 化
   后减少 chunk 固定开销。

## 4. 复现

```bash
bash quant/build_int_kernel.sh
python scripts/quant/b4_eval.py --source <exp> --quant-ckpt <quant_best.pth> \
    --data-dir <data> --split test --modes fp32_fake,int8 \
    --chunk-size 32 --early-batch-size 32 --buckets 1,2,4,8,16,32 \
    --policy-family conf-static \
    --policy-params '{"tau":0.999,"patience":2,"rho_min":0.2,"rho_max":1.0}' \
    --device cuda
```

## 5. 限制 / 未完成

- 向量化策略目前只对 `conf-static`（非 stable）实现；margin/combo/annealed/
  3-stage 仍逐 token 回退；
- 仅测 CIC packet QAT、B=32；B=1/8 早退、PTQ/pixel 未测；
- 早退 graph 仍需 tail（D/qGELU/Conv/GLU/LN）未融合；bucket padding 有浪费；
- 策略阈值沿用 quant-fake 标定，未按 ε 预算重新搜索。
