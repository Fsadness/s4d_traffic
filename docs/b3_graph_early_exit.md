# Phase B3：CUDA Graph + chunked early-exit

> 本轮交付：① B2 整模型 forward 的固定 `(B,L)` CUDA Graph；② chunked kernel
> （状态输入/输出）+ 逐 token 策略 + active batch 压缩的早退原型。
> **bucket graphs 尚未实现**（见 §5）；early-exit 仍是 chunk 粒度、未上 CUDA Graph。
> 命名：内部 mode `fp32_fake` = **quant-fake**，`int8` = **quant-true**；
> `fp32_state`/旧 `fp32` = **quant-fp32-state**；CLI 仍用内部短名。

## 1. CUDA Graph（整模型，no early exit）

`quant/int_backend.py::CudaGraphBackend` 把 B2 的 `CudaRecurrenceBackend.forward_logits`
（自定义递推 kernel + PyTorch tail）捕获成固定 `(B,L)` 图。CIC packet QAT，L=320，
valid，2 个 batch，median：

| B | quant-fake eager ms/批 | quant-fake eager | quant-fake graph | quant-true eager | quant-true graph | **quant-true graph/quant-fake graph** | graph_error |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 482.1 | 4.224 | **0.561** | 5.052 | **0.577** | 1.027× | null |
| 8 | 485.6 | 4.037 | **1.140** | 4.567 | **1.205** | 1.057× | null |
| 32 | 486.6 | 5.623 | **5.076** | 5.744 | **5.373** | 1.058× | null |

- graph 相对 eager：B=1 **7.5—8.8×**，B=8 **3.5—3.8×**，B=32 **1.07—1.11×**；
- 相对 quant-fake eager（PyTorch 逐 step）约 **96—860×**（主要来自 persistent kernel）；
- quant-true graph 与 quant-fake graph 接近：**1.03—1.06×**；B=32 时 5.37 ms/批 =
  **0.168 ms/样本**（B2 eager 0.182 ms/样本）。

## 2. Chunked early-exit（原型）

`ChunkedRecurrenceBackend.forward_early`：每 chunk 处理 16 个 token，4 层各一次
chunk kernel（状态通过 buffer 传递），层尾 PyTorch；chunk 内逐 token 更新 pool、
算 logits、跑策略；chunk 末把已退出样本从 active batch 压缩。

CIC packet QAT，**test 全量 n=1951**，policy `conf-static(tau=0.999, patience=2,
rho=[0.2,1.0])`，chunk=16，early batch=32，full_acc（quant-fake eager）=94.26%：

| 口径 | exit_acc | Δpp | agree_fake | mean steps | computed steps | work(policy) | work(computed) | latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| quant-fake chunked | 93.39 | −0.87 | 96.77% | 166.15 | 173.16 | 51.92% | 54.11% | 6.47 ms/样本 |
| quant-true chunked | 93.90 | −0.36 | 95.85% | 166.36 | 173.44 | 51.99% | 54.20% | 6.53 ms/样本 |

- 早退功能正常：退出步数/精度与 quant-fake 接近（quant-true 略高，因为 full acc 高 0.41pp）；
- 策略按 quant-fake 轨迹标定；未重新标定，因此 Δ 不代表最优早退；
- **latency 比整模型 CUDA Graph（B=32 0.168 ms/样本）慢约 39×**：chunked 路径
  未上 CUDA Graph，chunk 内逐 token 策略/池化/decoder（每 chunk 16 次）与 tail
  小批量开销主导；它只比 quant-fake eager（~15 ms/样本）快约 2.3×。

### chunk 大小扫描（quant-true，test 全量）

| chunk | exit_acc | Δpp | mean computed steps | work(computed) | latency |
|---:|---:|---:|---:|---:|---:|
| 8 | 93.85 | −0.41 | 169.67 | 53.02% | 10.40 ms/样本 |
| 16 | 93.90 | −0.36 | 173.44 | 54.20% | 7.15 ms/样本 |
| 32 | 93.85 | −0.41 | 181.50 | 56.72% | 5.68 ms/样本 |
| 64 | 94.05 | −0.21 | 196.43 | 61.38% | 4.90 ms/样本 |
| 128 | 94.05 | −0.21 | 205.75 | 64.30% | 4.61 ms/样本 |

chunk 越大：策略步数几乎不变，但“实际计算步数”升到 64%，延迟降到 4.61 ms/样本；
仍远慢于整模型 graph。

## 3. 结论

1. **CUDA Graph 对 B2 整模型有效**：B=1/8 有 3.5—8.8× 提升，B=32 已接近饱和；
   int8 graph 与 fake graph 基本同速（1.03—1.06×）。
2. **chunked early-exit 当前是“能跑、精度对、但不够快”的原型**（quant-true）：它证明流程可行
   （chunk kernel 状态传递、active 压缩、逐 token 策略、精度/步数可测），但墙钟
   受 chunk 内 Python/逐 token 开销拖累，**远慢于整模型 CUDA Graph**；要让它真正
   有收益，需要：
   - 把 chunk 流程（含 tail/pool/decoder/策略）做 **CUDA Graph / bucket graph**；
   - 策略与池化/decoder 放到 GPU 端（避免每 token 的 host 同步/逐 token 调用）；
   - 融合 tail（D/qGELU/Conv/GLU/LN）或增大 batch/chunk；
   - 重新按目标策略标定阈值（当前沿用 quant-fake 的 tau=0.999）。
3. 目前早退的“收益”在步数/work（~52%），不在墙钟；与整模型 graph 相比，
   早退必须把每 chunk 开销压到与整段 graph 同量级，否则不如直接跑满。

## 4. 复现

```bash
bash quant/build_int_kernel.sh
python scripts/quant/b3_eval.py --source <exp> --quant-ckpt <quant_best.pth> \
    --data-dir <data> --split test --task both --modes fp32_fake,int8 \
    --chunk-size 16 --early-batch-size 32 --device cuda
```

## 5. 限制 / 未完成

- **bucket graphs 未实现**（B3 计划中的 bucket 部分留到下一轮）；
- early-exit 仅 chunk 粒度、无 CUDA Graph；B=1/8 未测早退；PTQ/pixel 未测 B3；
- 早退 chunk 计算按 chunk 取整（`computed_steps`），策略 stop 仍是逐 token；
- 精度/时延为 CIC packet QAT 实测；其他模型需复跑。
