#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""tune_exit_policy.py — 在逐样本轨迹上做受约束的早退策略搜索。

设计原则
--------
1. **只读 valid**：`--split valid` 用于所有轮次；`--final-eval` 才读 test，且只评一次。
2. **不重复跑模型**：轨迹由 `scripts/dump_exit_traces.py` 一次性生成。
3. **与运行时同源**：策略对象来自 `policies.conf_step_exit`，回放走
   `simulate_exit_fast` / `simulate_exit`，与 `test.py --mode stream` 的决策一致。
4. **约束优先**：在 `Δacc <= eps` 的可行域内最小化平均退出步数；同时报告 p95/p99。

轮次
----
r0  基线 + oracle（最早预测正确的步）
r1  固定 conf 网格
r2  固定 margin 网格
r3  combo + 预测稳定性消融
r4  动态阈值（幂律退火）网格
r5  三段阈值/窗口网格
r6  在 r1-r5 的 Pareto 最优点附近局部细化
r7  逐结构最优 + 每数据集单一参数折中（不新增配置）
final 冻结参数，在 test 上评一次

用法
----
    python scripts/tune_exit_policy.py --trace-root /root/autodl-tmp/exit_v3/traces \
        --out-dir /root/autodl-tmp/exit_v3/tune --rounds r0 r1 r2 r3 r4 r5 r6 r7
    python scripts/tune_exit_policy.py ... --final-eval
"""

import argparse
import csv
import glob
import json
import os
import sys
from dataclasses import dataclass

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from policies import build_exit_policy  # noqa: E402
from policies.conf_step_exit import (  # noqa: E402
    AnnealedConfidenceStepExit,
    ComboStepExit,
    MarginStepExit,
    StaticConfidenceStepExit,
    ThreeStageExit,
    _budget,
    simulate_exit_fast,
)

EPS_LIST = (0.1, 0.3, 0.5, 1.0)


# ----------------------------------------------------------------------
# 轨迹
# ----------------------------------------------------------------------
@dataclass
class Trace:
    dataset: str
    tokenizer: str
    seed: int
    conf: torch.Tensor
    margin: torch.Tensor
    pred: torch.Tensor
    correct: torch.Tensor
    y: torch.Tensor
    meta: dict

    @property
    def n(self):
        return int(self.conf.shape[0])

    @property
    def L(self):
        return int(self.conf.shape[1])


def load_traces(root, split, device, datasets=None, tokenizers=None, seeds=None):
    paths = sorted(glob.glob(os.path.join(root, "**", f"{split}.npz"), recursive=True))
    out = {}
    index = []
    for path in paths:
        parts = path.replace("\\", "/").split("/")
        if len(parts) < 4:
            continue
        seed_dir, tokenizer, dataset = parts[-2], parts[-3], parts[-4]
        try:
            seed = int(seed_dir.replace("seed", ""))
        except ValueError:
            continue
        if datasets and dataset not in datasets:
            continue
        if tokenizers and tokenizer not in tokenizers:
            continue
        if seeds and seed not in seeds:
            continue
        data = np.load(path)
        meta_path = os.path.join(os.path.dirname(path), f"{split}_meta.json")
        meta = json.load(open(meta_path, encoding="utf-8")) if os.path.isfile(meta_path) else {}
        tr = Trace(
            dataset=dataset,
            tokenizer=tokenizer,
            seed=seed,
            conf=torch.from_numpy(data["conf"]).float().to(device),
            margin=torch.from_numpy(data["margin"]).float().to(device),
            pred=torch.from_numpy(data["pred"]).long().to(device),
            correct=torch.from_numpy(data["correct"]).bool().to(device),
            y=torch.from_numpy(data["y"]).long().to(device),
            meta=meta,
        )
        out.setdefault((dataset, tokenizer), []).append(tr)
        index.append(dict(path=path, dataset=dataset, tokenizer=tokenizer, seed=seed,
                          n=tr.n, L=tr.L, full_acc=float(tr.correct[:, -1].float().mean() * 100)))
    for k in out:
        out[k] = sorted(out[k], key=lambda t: t.seed)
    print(f"[traces] {len(index)} files, {len(out)} structures")
    for k, v in sorted(out.items()):
        print(f"  {k[0]}/{k[1]}: {len(v)} seed(s), n={sum(t.n for t in v)}, L={v[0].L}")
    return out, index


# ----------------------------------------------------------------------
# 策略工厂
# ----------------------------------------------------------------------
def make_policy(family, p):
    if family == "none":
        return build_exit_policy("none")
    common = dict(
        patience=int(p.get("n", 3)),
        rho_min=float(p.get("rho_min", 0.10)),
        rho_max=float(p.get("rho_max", 1.0)),
        require_stable_pred=bool(p.get("stable", False)),
    )
    if family == "conf-static":
        return StaticConfidenceStepExit(tau=float(p["tau"]), **common)
    if family == "margin-static":
        return MarginStepExit(tau_margin=float(p["tau_margin"]), **common)
    if family == "combo-static":
        return ComboStepExit(tau_conf=float(p["tau_conf"]),
                             tau_margin=float(p["tau_margin"]), **common)
    if family == "conf-annealed":
        return AnnealedConfidenceStepExit(
            tau_hi=float(p["tau_hi"]), tau_lo=float(p["tau_lo"]),
            gamma=float(p["gamma"]), **common,
        )
    if family == "conf-3stage":
        return ThreeStageExit(
            tau1=float(p["tau1"]), tau2=float(p["tau2"]), tau3=float(p["tau3"]),
            n1=int(p["n1"]), n2=int(p["n2"]), n3=int(p["n3"]),
            b1=float(p["b1"]), b2=float(p["b2"]),
            rho_min=float(p.get("rho_min", 0.10)),
            rho_max=float(p.get("rho_max", 1.0)),
            require_stable_pred=bool(p.get("stable", False)),
        )
    raise ValueError(f"unknown family: {family}")


# ----------------------------------------------------------------------
# 指标
# ----------------------------------------------------------------------
def _pct(x, q):
    if x.numel() == 0:
        return float("nan")
    return float(torch.quantile(x.float(), q).item())


@torch.no_grad()
def evaluate(policy, traces):
    """在多 seed 轨迹上计算一个策略的指标。"""
    step_parts, correct_exit_parts, correct_full_parts, work_parts = [], [], [], []
    n_total = 0
    exit_count = 0
    no_exit = getattr(policy, "name", "") == "none"
    for tr in traces:
        if no_exit:
            exits = torch.full((tr.n,), tr.L, dtype=torch.long, device=tr.conf.device)
            ok = tr.correct[:, -1]
        else:
            exits, _ = simulate_exit_fast(policy, tr.conf, tr.margin, tr.pred, tr.L)
            idx = (exits - 1).clamp(0, tr.L - 1)
            ar = torch.arange(tr.n, device=tr.conf.device)
            ok = tr.correct[ar, idx]
        step_parts.append(exits)
        correct_exit_parts.append(ok)
        correct_full_parts.append(tr.correct[:, -1])
        work_parts.append(exits.float() / max(tr.L, 1))
        exit_count += int((exits < tr.L).sum().item())
        n_total += tr.n

    steps = torch.cat(step_parts)
    work = torch.cat(work_parts)
    ok = torch.cat(correct_exit_parts)
    full_ok = torch.cat(correct_full_parts)
    acc = float(ok.float().mean().item() * 100)
    full_acc = float(full_ok.float().mean().item() * 100)
    delta = full_acc - acc
    mean_steps = float(steps.float().mean().item())
    L = int(traces[0].L)
    premature = float(((~ok) & full_ok).float().sum().item()
                      / max(int(full_ok.sum().item()), 1) * 100)
    return dict(
        n=n_total, L=L,
        full_acc=full_acc, acc=acc, delta_acc=delta,
        mean_steps=mean_steps,
        p50_steps=_pct(steps, 0.50), p90_steps=_pct(steps, 0.90),
        p95_steps=_pct(steps, 0.95), p99_steps=_pct(steps, 0.99),
        # 混合 L 时不能再用 mean_steps / 单一 L；用逐样本 work 的平均
        work_pct=100.0 * float(work.mean().item()),
        p95_work_pct=100.0 * _pct(work, 0.95),
        exit_ratio=100.0 * exit_count / max(n_total, 1),
        exit_error=float((~ok).float().mean().item() * 100),
        premature_rate=premature,
    )


def row_for(round_name, family, params, key, eps, m):
    return dict(
        round=round_name, family=family,
        params=json.dumps(params, sort_keys=True, ensure_ascii=False),
        dataset=key[0], tokenizer=key[1], eps=eps,
        n=m["n"], L=m["L"],
        full_acc=round(m["full_acc"], 6), acc=round(m["acc"], 6),
        delta_acc=round(m["delta_acc"], 6),
        mean_steps=round(m["mean_steps"], 4),
        p50_steps=round(m["p50_steps"], 2), p90_steps=round(m["p90_steps"], 2),
        p95_steps=round(m["p95_steps"], 2), p99_steps=round(m["p99_steps"], 2),
        work_pct=round(m["work_pct"], 3),
        p95_work_pct=round(m["p95_work_pct"], 3),
        exit_ratio=round(m["exit_ratio"], 3),
        exit_error=round(m["exit_error"], 4),
        premature_rate=round(m["premature_rate"], 4),
        feasible=int(m["delta_acc"] <= eps + 1e-9),
    )


def evaluate_and_rows(round_name, family, params, traces, eps_list):
    policy = make_policy(family, params)
    rows = []
    for key, trs in traces.items():
        m = evaluate(policy, trs)
        for eps in eps_list:
            rows.append(row_for(round_name, family, params, key, eps, m))
    return rows


# ----------------------------------------------------------------------
# 网格
# ----------------------------------------------------------------------
RHO_GRID = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
RHO_GRID_DYN = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70)


def grid_conf():
    out = []
    for tau in (0.90, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9995):
        for n in (1, 2, 3, 5):
            for rho in RHO_GRID:
                out.append(("conf-static", dict(tau=tau, n=n, rho_min=rho,
                                                rho_max=1.0, stable=False)))
    return out


def grid_margin():
    out = []
    for tm in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        for n in (1, 2, 3, 5):
            for rho in RHO_GRID:
                out.append(("margin-static", dict(tau_margin=tm, n=n, rho_min=rho,
                                                  rho_max=1.0, stable=False)))
    return out


def grid_combo():
    out = []
    for tc in (0.98, 0.99):
        for tm in (0.7, 0.8, 0.9):
            for n in (2, 3, 5):
                for rho in (0.20, 0.40, 0.60):
                    for stable in (False, True):
                        out.append(("combo-static", dict(
                            tau_conf=tc, tau_margin=tm, n=n, rho_min=rho,
                            rho_max=1.0, stable=stable)))
    return out


def grid_annealed():
    out = []
    for hi in (0.99, 0.999, 0.9995):
        for lo in (0.90, 0.95, 0.98):
            for gamma in (0.5, 1.0, 2.0):
                for n in (2, 3):
                    for rho in (0.20, 0.40, 0.60, 0.70):
                        out.append(("conf-annealed", dict(
                            tau_hi=hi, tau_lo=lo, gamma=gamma, n=n,
                            rho_min=rho, rho_max=1.0, stable=False)))
    return out


def grid_three_stage():
    out = []
    for tau in ((0.999, 0.99, 0.95), (0.999, 0.98, 0.90),
                (0.995, 0.98, 0.90)):
        for ns in ((5, 3, 2), (5, 3, 1), (3, 2, 1)):
            for b in ((0.30, 0.60), (0.40, 0.75)):
                for rho in (0.20, 0.40, 0.50, 0.60):
                    out.append(("conf-3stage", dict(
                        tau1=tau[0], tau2=tau[1], tau3=tau[2],
                        n1=ns[0], n2=ns[1], n3=ns[2],
                        b1=b[0], b2=b[1], rho_min=rho, rho_max=1.0, stable=False)))
    return out


def grid_deadline():
    """尾延迟约束：固定 conf，扫 rho_max（硬截止），看 p95 与精度的折中。"""
    out = []
    for tau in (0.95, 0.99, 0.995, 0.999):
        for n in (1, 2, 3):
            for rho_min in (0.10, 0.30, 0.50):
                for rho_max in (0.60, 0.70, 0.80, 0.90, 0.95):
                    if rho_max <= rho_min:
                        continue
                    out.append(("conf-static", dict(
                        tau=tau, n=n, rho_min=rho_min, rho_max=rho_max,
                        stable=False)))
    return out


ROUND_GRIDS = {"r1": grid_conf, "r2": grid_margin, "r3": grid_combo,
               "r4": grid_annealed, "r5": grid_three_stage,
               "r8": grid_deadline}


# ----------------------------------------------------------------------
# 轮次执行
# ----------------------------------------------------------------------
def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"[saved] {path} ({len(rows)} rows)")


def run_grid(round_name, configs, traces, eps_list, out_dir):
    rows = []
    skipped = 0
    for i, (family, params) in enumerate(configs):
        try:
            rows.extend(evaluate_and_rows(round_name, family, params, traces, eps_list))
        except ValueError as exc:
            skipped += 1
            print(f"  [skip] {family} {params}: {exc}")
        if (i + 1) % 20 == 0:
            print(f"  {round_name}: {i+1}/{len(configs)} configs")
    if skipped:
        print(f"  {round_name}: skipped {skipped} invalid configs")
    write_csv(os.path.join(out_dir, "rounds", f"{round_name}.csv"), rows)
    return rows


def run_baseline(traces, out_dir):
    rows = []
    for key, trs in traces.items():
        for tr in trs:
            early = tr.correct.to(torch.int8)
            first = early.to(torch.int64).argmax(dim=1) + 1
            any_ok = early.any(dim=1)
            oracle = torch.where(any_ok, first,
                                 torch.full_like(first, tr.L))
            idx = (oracle - 1).clamp(0, tr.L - 1)
            ar = torch.arange(tr.n, device=tr.conf.device)
            oracle_ok = tr.correct[ar, idx]
            L = tr.L
            w = max(int(round(0.10 * L)), 1)
            conf = tr.conf.float()
            rows.append(dict(
                dataset=key[0], tokenizer=key[1], seed=tr.seed, n=tr.n, L=L,
                full_acc=round(float(tr.correct[:, -1].float().mean() * 100), 4),
                oracle_steps=round(float(oracle.float().mean()), 3),
                oracle_work_pct=round(float(oracle.float().mean()) / L * 100, 3),
                oracle_acc=round(float(oracle_ok.float().mean() * 100), 4),
                conf_at_warmup=round(float(conf[:, w - 1].mean()), 5),
                acc_at_warmup=round(float(tr.correct[:, w - 1].float().mean() * 100), 4),
                conf_final=round(float(conf[:, -1].mean()), 5),
                conf_saturated_at_warmup=int(
                    float(conf[:, w - 1].mean()) >= 0.95 * float(conf[:, -1].mean())),
                mean_first_correct=round(float(first[any_ok].float().mean()), 3)
                if bool(any_ok.any()) else float("nan"),
            ))
    write_csv(os.path.join(out_dir, "baseline.csv"), rows)
    return rows


def read_all_rounds(out_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "rounds", "r*.csv"))):
        with open(path, encoding="utf-8") as f:
            rows.extend(list(csv.DictReader(f)))
    return rows


def _float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def build_frontier(out_dir, eps_list):
    rows = read_all_rounds(out_dir)
    if not rows:
        return []
    # (dataset, tokenizer, eps) 下每个 family 的可行最优点
    groups = {}
    for r in rows:
        key = (r["dataset"], r["tokenizer"], _float(r["eps"]), r["family"])
        groups.setdefault(key, []).append(r)
    front = []
    for (ds, tok, eps, fam), rs in sorted(groups.items()):
        feasible = [r for r in rs if int(r["feasible"]) == 1]
        pool = feasible or rs
        if feasible:
            best = min(pool, key=lambda r: (_float(r["mean_steps"]), _float(r["p95_steps"])))
        else:
            best = min(pool, key=lambda r: _float(r["delta_acc"]))
        front.append(dict(
            dataset=ds, tokenizer=tok, eps=eps, family=fam,
            feasible=int(bool(feasible)),
            params=best["params"], acc=best["acc"], delta_acc=best["delta_acc"],
            mean_steps=best["mean_steps"], p95_steps=best["p95_steps"],
            work_pct=best["work_pct"], round=best["round"],
        ))
    # 显式加入“不早退”基线，避免“该结构无可行策略”被误读
    for (ds, tok, eps), rs in sorted({(r["dataset"], r["tokenizer"], _float(r["eps"])): r
                                      for r in rows}.items()):
        # 取该结构任意一行拿 L/full_acc
        sample = next(r for r in rows
                      if r["dataset"] == ds and r["tokenizer"] == tok)
        front.append(dict(
            dataset=ds, tokenizer=tok, eps=eps, family="none", feasible=1,
            params="{}", acc=sample["full_acc"], delta_acc=0.0,
            mean_steps=float(sample["L"]), p95_steps=float(sample["L"]),
            work_pct=100.0, round="baseline",
        ))
    write_csv(os.path.join(out_dir, "frontier.csv"), front)
    return front


def build_local_refine(out_dir, traces, eps_list):
    """在已评估的 Pareto 最优点附近生成邻域配置。"""
    rows = read_all_rounds(out_dir)
    if not rows:
        return []
    # 每个 (dataset, tokenizer, eps) 取 top-2 可行点
    best = {}
    for r in rows:
        if int(r["feasible"]) != 1:
            continue
        key = (r["dataset"], r["tokenizer"], _float(r["eps"]))
        score = _float(r["mean_steps"])
        best.setdefault(key, []).append((score, r))
    seeds = []
    seen = set()
    for key, rs in best.items():
        for _, r in sorted(rs, key=lambda x: x[0])[:2]:
            fam = r["family"]
            p = json.loads(r["params"])
            for q in _neighbors(fam, p):
                tag = (fam, json.dumps(q, sort_keys=True))
                if tag not in seen:
                    seen.add(tag)
                    seeds.append((fam, q))
    # 限制规模：每个结构/eps 的邻居合并后去重
    if len(seeds) > 160:
        seeds = seeds[:160]
    print(f"[r6] {len(seeds)} neighbor configs")
    return run_grid("r6", seeds, traces, eps_list, out_dir)


def _neighbors(family, p):
    out = []
    if family in ("conf-static",):
        for dt in (-0.005, 0.002, 0.005):
            for dn in (-1, 0, 1):
                q = dict(p)
                q["tau"] = round(max(0.5, min(0.9999, p["tau"] + dt)), 6)
                q["n"] = max(1, int(p["n"] + dn))
                out.append(q)
    elif family == "margin-static":
        for dt in (-0.05, 0.02, 0.05):
            for dn in (-1, 0, 1):
                q = dict(p)
                q["tau_margin"] = round(max(0.1, min(0.99, p["tau_margin"] + dt)), 6)
                q["n"] = max(1, int(p["n"] + dn))
                out.append(q)
    elif family == "combo-static":
        for dc in (-0.005, 0.005):
            for dm in (-0.05, 0.05):
                q = dict(p)
                q["tau_conf"] = round(max(0.5, min(0.999, p["tau_conf"] + dc)), 6)
                q["tau_margin"] = round(max(0.1, min(0.99, p["tau_margin"] + dm)), 6)
                out.append(q)
    elif family == "conf-annealed":
        for dh in (-0.0005, 0.0005):
            for dl in (-0.02, 0.02):
                for dg in (-0.25, 0.25):
                    q = dict(p)
                    q["tau_hi"] = round(max(0.9, min(0.9999, p["tau_hi"] + dh)), 6)
                    q["tau_lo"] = round(max(0.5, min(0.999, p["tau_lo"] + dl)), 6)
                    if q["tau_lo"] > q["tau_hi"]:
                        q["tau_lo"] = q["tau_hi"]
                    q["gamma"] = round(max(0.25, p["gamma"] + dg), 4)
                    out.append(q)
    elif family == "conf-3stage":
        for dt in (-0.005, 0.005):
            for dn in (-1, 1):
                q = dict(p)
                q["tau1"] = round(min(0.9999, p["tau1"] + dt), 6)
                q["tau2"] = round(min(0.9999, p["tau2"] + dt), 6)
                q["tau3"] = round(min(0.9999, p["tau3"] + dt), 6)
                q["n1"] = max(1, int(p["n1"] + dn))
                q["n2"] = max(1, int(p["n2"] + dn))
                q["n3"] = max(1, int(p["n3"] + dn))
                if q["tau1"] >= q["tau2"] >= q["tau3"] and q["n1"] >= q["n2"] >= q["n3"]:
                    out.append(q)
    return out


def build_final(out_dir, eps_list, primary_eps=0.5):
    rows = read_all_rounds(out_dir)
    if not rows:
        raise RuntimeError("no round rows; run r1-r6 first")
    # 逐 (dataset, tokenizer) 的最优点
    per_structure = {}
    for r in rows:
        key = (r["dataset"], r["tokenizer"], _float(r["eps"]))
        if int(r["feasible"]) != 1:
            continue
        cur = per_structure.get(key)
        score = _float(r["mean_steps"])
        if cur is None or score < cur[0]:
            per_structure[key] = (score, r)
    # 每数据集单一参数：同一 (family, params) 在所有结构上 max delta <= eps
    per_dataset = {}
    by_cfg = {}
    for r in rows:
        k = (r["dataset"], _float(r["eps"]), r["family"], r["params"])
        by_cfg.setdefault(k, []).append(r)
    for (ds, eps, fam, params), rs in by_cfg.items():
        max_delta = max(_float(x["delta_acc"]) for x in rs)
        mean_steps = float(np.mean([_float(x["mean_steps"]) for x in rs]))
        if max_delta <= eps + 1e-9:
            key = (ds, eps)
            cur = per_dataset.get(key)
            if cur is None or mean_steps < cur[0]:
                per_dataset[key] = (mean_steps, fam, params, max_delta,
                                    json.loads(rs[0]["params"]))
    final = {"primary_eps": primary_eps, "per_structure": {}, "per_dataset": {}}

    # 无可行策略的结构/预算：显式回退到“不早退”，并记录 full 指标
    structures = sorted({(r["dataset"], r["tokenizer"]) for r in rows})
    all_eps = sorted({_float(r["eps"]) for r in rows})
    for ds, tok in structures:
        sample = next(r for r in rows
                      if r["dataset"] == ds and r["tokenizer"] == tok)
        for eps in all_eps:
            if (ds, tok, eps) in per_structure:
                continue
            per_structure[(ds, tok, eps)] = (float(sample["L"]), dict(
                round="baseline", family="none", params="{}",
                acc=sample["full_acc"], delta_acc="0.0",
                mean_steps=sample["L"], p95_steps=sample["L"], work_pct="100.0",
            ))

    for (ds, tok, eps), (score, r) in sorted(per_structure.items()):
        final["per_structure"].setdefault(f"{ds}/{tok}", {})[str(eps)] = dict(
            family=r["family"], params=json.loads(r["params"]),
            valid_acc=_float(r["acc"]), valid_delta_acc=_float(r["delta_acc"]),
            valid_mean_steps=_float(r["mean_steps"]),
            valid_p95_steps=_float(r["p95_steps"]),
            valid_work_pct=_float(r["work_pct"]),
        )
    for ds in sorted({s[0] for s in structures}):
        ls = [float(next(r for r in rows
                         if r["dataset"] == ds and r["tokenizer"] == tok)["L"])
              for (d, tok) in structures if d == ds]
        for eps in all_eps:
            if (ds, eps) not in per_dataset:
                per_dataset[(ds, eps)] = (float(np.mean(ls)), "none", "{}", 0.0, {})

    for (ds, eps), (score, fam, params, max_delta, _) in sorted(per_dataset.items()):
        final["per_dataset"].setdefault(ds, {})[str(eps)] = dict(
            family=fam, params=json.loads(params), max_valid_delta=max_delta,
            mean_valid_steps=score,
        )
    path = os.path.join(out_dir, "final.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)
    print(f"[saved] {path}")
    return final


def run_final_eval(out_dir, trace_root, split, device, eps_list):
    path = os.path.join(out_dir, "final.json")
    if not os.path.isfile(path):
        raise RuntimeError(f"missing {path}; run r7 first")
    final = json.load(open(path, encoding="utf-8"))
    test_traces, _ = load_traces(trace_root, split, device)
    rows = []
    # 逐结构
    for key, per_eps in final["per_structure"].items():
        ds, tok = key.split("/", 1)
        trs = test_traces.get((ds, tok))
        if not trs:
            print(f"[warn] no test traces for {key}")
            continue
        for eps_s, rec in per_eps.items():
            eps = float(eps_s)
            policy = make_policy(rec["family"], rec["params"])
            m = evaluate(policy, trs)
            rows.append(dict(scope="structure", dataset=ds, tokenizer=tok, eps=eps,
                             family=rec["family"],
                             params=json.dumps(rec["params"], sort_keys=True),
                             **{k: round(v, 6) if isinstance(v, float) else v
                                for k, v in m.items()}))
    # 每数据集折中：同一参数应用到该数据集所有结构，汇总指标
    for ds, per_eps in final["per_dataset"].items():
        tok_keys = [k for k in test_traces if k[0] == ds]
        if not tok_keys:
            continue
        for eps_s, rec in per_eps.items():
            eps = float(eps_s)
            policy = make_policy(rec["family"], rec["params"])
            trs = [t for k in tok_keys for t in test_traces[k]]
            m = evaluate(policy, trs)
            rows.append(dict(scope="dataset", dataset=ds, tokenizer="ALL", eps=eps,
                             family=rec["family"],
                             params=json.dumps(rec["params"], sort_keys=True),
                             **{k: round(v, 6) if isinstance(v, float) else v
                                for k, v in m.items()}))
    write_csv(os.path.join(out_dir, f"test_final_{split}.csv"), rows)
    return rows


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--eps", nargs="+", type=float, default=list(EPS_LIST))
    ap.add_argument("--rounds", nargs="+", default=["r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"],
                    choices=["r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8"])
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--tokenizers", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--primary-eps", type=float, default=0.5)
    ap.add_argument("--final-eval", action="store_true",
                    help="只读 final.json 并在 --split 上评估一次（用于 test）")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[info] device={device} split={args.split} eps={args.eps}")

    if args.final_eval:
        run_final_eval(args.out_dir, args.trace_root, args.split, device, args.eps)
        return 0

    traces, index = load_traces(args.trace_root, args.split, device,
                                args.datasets, args.tokenizers, args.seeds)
    if not traces:
        raise RuntimeError("no traces loaded")

    for rnd in args.rounds:
        print(f"== {rnd} ==")
        if rnd == "r0":
            run_baseline(traces, args.out_dir)
        elif rnd in ROUND_GRIDS:
            run_grid(rnd, ROUND_GRIDS[rnd](), traces, args.eps, args.out_dir)
        elif rnd == "r6":
            build_local_refine(args.out_dir, traces, args.eps)
        elif rnd == "r7":
            build_frontier(args.out_dir, args.eps)
            build_final(args.out_dir, args.eps, args.primary_eps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
