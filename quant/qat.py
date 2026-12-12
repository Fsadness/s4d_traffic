"""qat.py —— 量化感知训练（QAT / QAFT）。

论文做法（V 节）：
    - 从 PTQ 后的模型出发，在 **递推模式** 下继续训练 10 个 epoch
    - 学习率 1e-4（比预训练的 1e-3 小一个数量级）
    - 前向用伪量化模拟整数运算，反向用 STE 直通
    - 梯度逐元素裁剪到 [-1000, 1000]，防止递推中的梯度爆炸
    - 三种参数化：continuous / discrete / frozen

本模块只负责训练循环本身；模型构建与校准在 model.py / calibrate.py。
"""

import torch
import torch.nn.functional as F


def clamp_gradients(model, grad_clip: float):
    """逐元素裁剪梯度（论文的 [-1000, +1000]）。

    注意：不是按范数裁剪。递推展开后个别维度梯度可能极大，
    逐元素裁剪更贴近论文描述，也更适合定点硬件的训练模拟。
    """
    if grad_clip <= 0:
        return
    for p in model.parameters():
        if p.grad is not None:
            p.grad.clamp_(-grad_clip, grad_clip)


def build_qat_optimizer(model, lr: float = 1e-4):
    """QAT 的 Adam 优化器（只更新 requires_grad 的参数，无 weight decay）。

    单独暴露是为了断点续训：调用方持有同一个 optimizer 实例，
    既能在逐 epoch 保存时拿到 `state_dict()`，也能在恢复时把动量装回去。
    """
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.Adam(params, lr=lr, weight_decay=0.0)


def capture_rng_state() -> dict:
    """记录 torch（以及 CUDA）RNG 状态，供断点续训精确接续随机性。"""
    state = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict) -> bool:
    """恢复 `capture_rng_state()` 保存的 RNG 状态；失败只告警不中断。"""
    if not state:
        return False
    try:
        if state.get("torch") is not None:
            torch.set_rng_state(state["torch"])
        if state.get("cuda") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[QAT] 警告：RNG 状态无法恢复（{exc}），继续使用当前随机状态")
        return False


def restore_optimizer_state(optimizer, state: dict) -> bool:
    """把 `optimizer.state_dict()` 装回优化器；参数组不匹配时只告警不中断。"""
    if not state:
        return False
    try:
        optimizer.load_state_dict(state)
        return True
    except (ValueError, RuntimeError) as exc:
        print(f"[QAT] 警告：优化器状态无法恢复（{exc}），Adam 动量将从零开始")
        return False


def train_qat(
    model,
    train_loader,
    device: str = "cuda",
    epochs: int = 10,
    lr: float = 1e-4,
    grad_clip: float = 1000.0,
    max_batches_per_epoch: int = None,
    val_loader=None,
    max_val_batches: int = None,
    log_fn=print,
    epoch_callback=None,
    start_epoch: int = 0,
    optimizer=None,
    optimizer_state: dict = None,
    rng_state: dict = None,
) -> list:
    """递推模式下的 QAT 微调（支持断点续训）。

    Args:
        model: 已校准的 QuantS4DClassification（量化开关已打开）
        train_loader: 训练集 DataLoader
        epochs: 本次运行训练的 epoch 数（续训时在 `start_epoch` 之后累加）
        lr: 论文用 1e-4
        grad_clip: 论文用 1000
        max_batches_per_epoch: 限制每个 epoch 的 batch 数（快速验证用）
        val_loader: 可选，每个 epoch 结束后评估
        log_fn: 日志函数
        epoch_callback: 可选，每个 epoch 结束后调用 `(model, epoch, record)`；
            `epoch` 是**全局**序号（0-based，已含 `start_epoch` 偏移），
            用于按 epoch 保存 checkpoint，续训时不会覆盖旧文件
        start_epoch: 已完成的 epoch 数（断点续训时由 checkpoint 的 `epoch` 提供）
        optimizer: 可选，外部创建并复用的优化器（便于保存/恢复 Adam 动量）
        optimizer_state: 可选，`optimizer.state_dict()`，训练开始前装入
        rng_state: 可选，`capture_rng_state()` 的返回值，训练开始前恢复

    Returns:
        history: 本次运行每个 epoch 的 dict 列表（`record["epoch"]` 为全局序号）
    """
    model.train()
    model.set_quantization(True)     # 训练时也必须伪量化，否则不是 QAT
    model.set_observing(False)       # 静态校准已固定，不再更新范围

    if optimizer is None:
        optimizer = build_qat_optimizer(model, lr)
    if optimizer_state:
        restore_optimizer_state(optimizer, optimizer_state)
    if rng_state:
        restore_rng_state(rng_state)

    total_epochs = start_epoch + epochs

    # 递推 QAT 每个 batch 都很慢，给一个进度条（含 ETA）便于观察
    try:
        from tqdm.auto import tqdm
    except ImportError:  # pragma: no cover
        tqdm = None

    history = []

    for offset in range(epochs):
        epoch = start_epoch + offset        # 全局 epoch 序号（0-based）
        total = 0
        correct = 0
        loss_sum = 0.0
        n_batches = 0

        iterator = train_loader
        if tqdm is not None:
            iterator = tqdm(
                train_loader,
                desc=f"QAT epoch {epoch + 1}/{total_epochs}",
                leave=False,
                total=(max_batches_per_epoch or len(train_loader)),
            )

        for inputs, targets in iterator:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(inputs)
            loss = F.cross_entropy(logits, targets)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clamp_gradients(model, grad_clip)   # 论文的梯度裁剪
            optimizer.step()

            loss_sum += loss.item() * targets.numel()
            correct += (logits.argmax(1) == targets).sum().item()
            total += targets.numel()
            n_batches += 1

            if tqdm is not None:
                iterator.set_postfix(
                    loss=f"{loss_sum / total:.4f}",
                    acc=f"{100.0 * correct / total:.2f}%",
                )

            if max_batches_per_epoch is not None and n_batches >= max_batches_per_epoch:
                break

        record = {
            "epoch": epoch,
            "train_loss": loss_sum / total,
            "train_acc": 100.0 * correct / total,
            "n_samples": total,
        }

        if val_loader is not None:
            from .evaluate import evaluate

            val = evaluate(model, val_loader, device=device, max_batches=max_val_batches)
            record.update({"val_acc": val["acc"], "val_loss": val["loss"]})
            model.train()

        history.append(record)
        log_fn(
            f"[QAT] epoch {epoch + 1}/{total_epochs} | "
            f"loss {record['train_loss']:.4f} | acc {record['train_acc']:.2f}%"
            + (f" | val {record['val_acc']:.2f}%" if "val_acc" in record else "")
        )

        if epoch_callback is not None:
            epoch_callback(model, epoch, record)

        # 长任务 + 小显存：每个 epoch 后回收缓存，降低碎片导致的 cuDNN 错误概率
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return history
