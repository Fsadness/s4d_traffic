"""Chunk 级早退策略引擎（5 类自适应策略 + 前缀门控）。

与逐步 `policies.conf_step_exit` 语义一致，但一次处理一个 chunk 的
`logits_all (B,T,d_out)`，供 FP-fast / quant 的 bucket chunk graph 共用。

状态只有：
- `count (B,)`：连续命中计数（跨 chunk 延续）；
- `prev_pred (B,)`：上一步预测（用于 require_stable_pred）。

`plan_chunk` 返回 chunk 内每个样本的首次退出位置（相对 chunk 的 0-based
`j_stop`）及更新后的状态；不修改输入 logits。
"""

import math

import torch

FAMILIES = ("conf-static", "margin-static", "combo-static",
            "conf-annealed", "conf-3stage")


def is_adaptive(family):
    return family in FAMILIES


def _patience(params, default=1):
    return int(params.get("patience", params.get("n", default)))


def _stable(params):
    return bool(params.get("require_stable_pred", params.get("stable", False)))


def budget(L, rho):
    return max(1, int(math.ceil(float(rho) * int(L))))


def gate_len_for(family, params, L):
    if not is_adaptive(family):
        return 0
    t_min = budget(L, params.get("rho_min", 0.10))
    return max(0, t_min - 1)


def init_state(batch, device):
    return {
        "count": torch.zeros(int(batch), dtype=torch.long, device=device),
        "prev_pred": torch.full((int(batch),), -1, dtype=torch.long,
                                device=device),
    }


def _conf_pred(logits):
    probs = torch.softmax(logits.float(), dim=-1)
    conf, pred = probs.max(dim=-1)
    return probs, conf, pred


def _margin(probs):
    top2 = probs.topk(2, dim=-1).values
    return top2[..., 0] - top2[..., 1]


def plan_chunk(logits, t0, L, family, params, state):
    """计算一个 chunk 的停止位置与状态更新。

    logits: (B,T,d_out)，T 为该 chunk 的真实 token 数（不是 padded chunk）。
    返回 dict:
      - any_stop: (B,) bool
      - j_stop: (B,) long，首次停止相对 chunk 的 0-based 下标（无停止为 0）
      - count: (B,) long，chunk 末连续命中计数
      - prev_pred: (B,) long，chunk 末预测（stable 策略用）
    """
    B, T, _ = logits.shape
    device = logits.device
    params = params or {}
    if family in (None, "none"):
        return {
            "any_stop": torch.zeros(B, dtype=torch.bool, device=device),
            "j_stop": torch.zeros(B, dtype=torch.long, device=device),
            "count": state["count"],
            "prev_pred": state["prev_pred"],
        }
    if family not in FAMILIES:
        raise ValueError(f"unsupported chunk policy family: {family!r}")

    t_min = budget(L, params.get("rho_min", 0.10))
    t_max = max(t_min, budget(L, params.get("rho_max", 1.0)))
    steps = torch.arange(t0 + 1, t0 + T + 1, device=device)
    mature = steps >= t_min
    hard = steps >= t_max

    probs, conf, pred = _conf_pred(logits)
    stable = _stable(params)
    prev_pred_next = state["prev_pred"]
    if stable:
        prev = torch.cat([state["prev_pred"].view(B, 1), pred[:, :-1]], dim=1)
        same = (prev < 0) | (pred == prev)
        prev_pred_next = pred[:, -1]
    else:
        same = None

    if family == "conf-static":
        hit = conf >= float(params.get("tau", 0.99))
    elif family == "margin-static":
        hit = _margin(probs) >= float(params.get("tau_margin", 0.8))
    elif family == "combo-static":
        hit = ((conf >= float(params.get("tau_conf", 0.98)))
               & (_margin(probs) >= float(params.get("tau_margin", 0.8))))
    elif family == "conf-annealed":
        tau_hi = float(params.get("tau_hi", 0.999))
        tau_lo = float(params.get("tau_lo", 0.95))
        gamma = float(params.get("gamma", 1.0))
        u = steps.float() / float(L)
        th = tau_hi - (tau_hi - tau_lo) * u.pow(gamma)
        hit = conf >= th.view(1, T)
    else:  # conf-3stage
        tau1 = float(params.get("tau1", 0.999))
        tau2 = float(params.get("tau2", 0.99))
        tau3 = float(params.get("tau3", 0.95))
        n1 = int(params.get("n1", 5))
        n2 = int(params.get("n2", 3))
        n3 = int(params.get("n3", 2))
        b1 = float(params.get("b1", 0.35))
        b2 = float(params.get("b2", 0.70))
        u = steps.float() / float(L)
        stage = torch.where(u < b1, 0,
                            torch.where(u < b2, 1, 2))
        th = torch.where(stage == 0, tau1,
                         torch.where(stage == 1, tau2, tau3))
        hit = conf >= th.view(1, T)

    if stable:
        hit = hit & same

    if family != "conf-3stage":
        need = _patience(params)
        ok = hit & mature.view(1, T)
        idxs = torch.arange(1, T + 1, device=device, dtype=torch.long).view(1, T)
        fail = (~ok).to(torch.int32)
        last_fail = torch.cummax(fail * idxs, dim=1).values
        run = idxs - last_fail + torch.where(
            last_fail == 0, state["count"].view(B, 1), 0)
        stop = (mature.view(1, T) & (run >= need)) | hard.view(1, T)
        any_stop = stop.any(dim=1)
        j_stop = stop.to(torch.long).argmax(dim=1)
        count_next = run[:, -1]
    else:
        need = torch.where(stage == 0, n1,
                           torch.where(stage == 1, n2, n3)).view(1, T)
        count = state["count"].clone()
        stops = []
        for j in range(T):
            ok_j = hit[:, j] & mature[j]
            count = torch.where(ok_j, count + 1, torch.zeros_like(count))
            stop_j = (mature[j] & (count >= need[:, j])) | hard[j]
            stops.append(stop_j)
        stop = torch.stack(stops, dim=1)
        any_stop = stop.any(dim=1)
        j_stop = stop.to(torch.long).argmax(dim=1)
        count_next = count

    return {
        "any_stop": any_stop,
        "j_stop": j_stop,
        "count": count_next,
        "prev_pred": prev_pred_next,
    }


def family_grids():
    """与 quant_exit_matrix 同网格的 5 类自适应策略候选。"""
    from policies.conf_step_exit import (
        AnnealedConfidenceStepExit, ComboStepExit, MarginStepExit,
        StaticConfidenceStepExit, ThreeStageExit,
    )
    rho_grid = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
    conf, margin, combo, anneal, three = [], [], [], [], []
    for tau in (0.90, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9995):
        for n in (1, 2, 3, 5):
            for r in rho_grid:
                conf.append(StaticConfidenceStepExit(tau=tau, patience=n,
                                                     rho_min=r))
    for tm in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        for n in (1, 2, 3, 5):
            for r in rho_grid:
                margin.append(MarginStepExit(tau_margin=tm, patience=n,
                                             rho_min=r))
    for tc in (0.98, 0.99):
        for tm in (0.7, 0.8, 0.9):
            for n in (2, 3, 5):
                for r in (0.20, 0.40, 0.60):
                    for s in (False, True):
                        combo.append(ComboStepExit(tau_conf=tc,
                                                   tau_margin=tm,
                                                   patience=n, rho_min=r,
                                                   require_stable_pred=s))
    for hi in (0.99, 0.999, 0.9995):
        for lo in (0.90, 0.95, 0.98):
            for g in (0.5, 1.0, 2.0):
                for n in (2, 3):
                    for r in (0.20, 0.40, 0.60, 0.70):
                        anneal.append(AnnealedConfidenceStepExit(
                            tau_hi=hi, tau_lo=lo, gamma=g, patience=n,
                            rho_min=r))
    for tau in ((0.999, 0.99, 0.95), (0.999, 0.98, 0.90),
                (0.995, 0.98, 0.90)):
        for ns in ((5, 3, 2), (5, 3, 1), (3, 2, 1)):
            for b in ((0.30, 0.60), (0.40, 0.75)):
                for r in (0.20, 0.40, 0.50, 0.60):
                    three.append(ThreeStageExit(
                        tau1=tau[0], tau2=tau[1], tau3=tau[2],
                        n1=ns[0], n2=ns[1], n3=ns[2],
                        b1=b[0], b2=b[1], rho_min=r))
    return {"conf-static": conf, "margin-static": margin,
            "combo-static": combo, "conf-annealed": anneal,
            "conf-3stage": three}
