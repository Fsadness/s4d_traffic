"""受约束的策略搜索：在逐样本轨迹上回放候选策略。

输入是一个 checkpoint 的 valid 轨迹；输出是在 `Δacc <= ε` 可行域内
mean steps 最小（或 p95 最小）的策略。
"""

import json
from dataclasses import dataclass

import torch

from early_exit.config import (
    COMPLEXITY_RANK,
    FAMILIES,
    policy_from_params,
)
from policies import build_exit_policy
from policies.conf_step_exit import simulate_exit_fast


@dataclass
class TraceSet:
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

    @classmethod
    def from_dict(cls, d, meta=None):
        return cls(
            conf=torch.as_tensor(d["conf"]).float(),
            margin=torch.as_tensor(d["margin"]).float(),
            pred=torch.as_tensor(d["pred"]).long(),
            correct=torch.as_tensor(d["correct"]).bool(),
            y=torch.as_tensor(d["y"]).long(),
            meta=meta or (d.get("meta") if isinstance(d, dict) else {}) or {},
        )


@torch.no_grad()
def evaluate_policy(policy, ts: TraceSet):
    """返回单个策略在轨迹上的指标。"""
    if getattr(policy, "name", "") == "none":
        exits = torch.full((ts.n,), ts.L, dtype=torch.long, device=ts.conf.device)
        ok = ts.correct[:, -1]
    else:
        exits, _ = simulate_exit_fast(policy, ts.conf, ts.margin, ts.pred, ts.L)
        idx = (exits - 1).clamp(0, ts.L - 1)
        ok = ts.correct[torch.arange(ts.n, device=ts.conf.device), idx]

    full_ok = ts.correct[:, -1]
    acc = float(ok.float().mean().item() * 100.0)
    full_acc = float(full_ok.float().mean().item() * 100.0)
    steps = exits.float()
    return dict(
        n=ts.n, L=ts.L,
        full_acc=full_acc,
        acc=acc,
        delta_acc=full_acc - acc,
        mean_steps=float(steps.mean().item()),
        p50_steps=float(torch.quantile(steps, 0.50).item()),
        p90_steps=float(torch.quantile(steps, 0.90).item()),
        p95_steps=float(torch.quantile(steps, 0.95).item()),
        p99_steps=float(torch.quantile(steps, 0.99).item()),
        work_pct=100.0 * float((steps / max(ts.L, 1)).mean().item()),
        exit_ratio=float((exits < ts.L).float().mean().item() * 100.0),
        exit_error=float((~ok).float().mean().item() * 100.0),
        premature_rate=float(((~ok) & full_ok).float().sum().item()
                             / max(int(full_ok.sum().item()), 1) * 100.0),
    )


def _common(n, rho_min, stable=False):
    return dict(patience=int(n), rho_min=float(rho_min), rho_max=1.0,
                require_stable_pred=bool(stable))


def grids(family, quick=False):
    """返回 canonical 参数字典列表（可直接传给 policy_from_params）。"""
    if family == "conf-static":
        taus = (0.95, 0.99, 0.999) if quick else (0.90, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9995)
        ns = (1, 3) if quick else (1, 2, 3, 5)
        rhos = (0.10, 0.30, 0.50, 0.70) if quick else (
            0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
        return [dict(tau=t, **_common(n, r)) for t in taus for n in ns for r in rhos]

    if family == "margin-static":
        tms = (0.7, 0.9) if quick else (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
        ns = (1, 3) if quick else (1, 2, 3, 5)
        rhos = (0.10, 0.30, 0.50, 0.70) if quick else (
            0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
        return [dict(tau_margin=t, **_common(n, r)) for t in tms for n in ns for r in rhos]

    if family == "combo-static":
        tcs = (0.98, 0.99)
        tms = (0.8,) if quick else (0.7, 0.8, 0.9)
        ns = (2, 3) if quick else (2, 3, 5)
        rhos = (0.20, 0.40) if quick else (0.20, 0.40, 0.60)
        stables = (False, True)
        return [dict(tau_conf=tc, tau_margin=tm, **_common(n, r, s))
                for tc in tcs for tm in tms for n in ns for r in rhos for s in stables]

    if family == "conf-annealed":
        his = (0.99, 0.999) if quick else (0.99, 0.999, 0.9995)
        los = (0.90, 0.95) if quick else (0.90, 0.95, 0.98)
        gammas = (1.0,) if quick else (0.5, 1.0, 2.0)
        ns = (2,) if quick else (2, 3)
        rhos = (0.20, 0.40, 0.60) if quick else (0.20, 0.40, 0.60, 0.70)
        return [dict(tau_hi=hi, tau_lo=lo, gamma=g, **_common(n, r))
                for hi in his for lo in los for g in gammas for n in ns for r in rhos]

    if family == "conf-3stage":
        taus = ((0.999, 0.99, 0.95), (0.999, 0.98, 0.90)) if quick else (
            (0.999, 0.99, 0.95), (0.999, 0.98, 0.90), (0.995, 0.98, 0.90))
        nss = ((5, 3, 2), (3, 2, 1)) if quick else ((5, 3, 2), (5, 3, 1), (3, 2, 1))
        bs = ((0.30, 0.60),) if quick else ((0.30, 0.60), (0.40, 0.75))
        rhos = (0.20, 0.40, 0.60) if quick else (0.20, 0.40, 0.50, 0.60)
        return [dict(tau1=t[0], tau2=t[1], tau3=t[2],
                     n1=n[0], n2=n[1], n3=n[2],
                     b1=b[0], b2=b[1], rho_min=r, rho_max=1.0,
                     require_stable_pred=False)
                for t in taus for n in nss for b in bs for r in rhos]

    raise ValueError(f"unknown family: {family!r}")


def neighbors(family, p):
    """在 canonical 参数附近生成局部邻域（最多 ~40 个）。"""
    out, seen = [], set()

    def add(q):
        key = json.dumps(q, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(q)

    if family == "conf-static":
        for dt in (-0.005, -0.002, 0.002, 0.005):
            for dn in (-1, 0, 1):
                for dr in (-0.02, 0.0, 0.02):
                    q = dict(p)
                    q["tau"] = float(min(0.9999, max(0.5, p["tau"] + dt)))
                    q["patience"] = max(1, int(p["patience"] + dn))
                    q["rho_min"] = float(min(0.85, max(0.05, p["rho_min"] + dr)))
                    add(q)
    elif family == "margin-static":
        for dt in (-0.05, -0.02, 0.02, 0.05):
            for dn in (-1, 0, 1):
                q = dict(p)
                q["tau_margin"] = float(min(0.99, max(0.1, p["tau_margin"] + dt)))
                q["patience"] = max(1, int(p["patience"] + dn))
                add(q)
    elif family == "combo-static":
        for dc in (-0.005, 0.005):
            for dm in (-0.05, 0.02, 0.05):
                q = dict(p)
                q["tau_conf"] = float(min(0.999, max(0.5, p["tau_conf"] + dc)))
                q["tau_margin"] = float(min(0.99, max(0.1, p["tau_margin"] + dm)))
                add(q)
    elif family == "conf-annealed":
        for dh in (-0.0005, 0.0005):
            for dl in (-0.02, 0.01, 0.02):
                for dg in (-0.25, 0.25):
                    q = dict(p)
                    q["tau_hi"] = float(min(0.9999, max(0.9, p["tau_hi"] + dh)))
                    q["tau_lo"] = float(min(q["tau_hi"], max(0.5, p["tau_lo"] + dl)))
                    q["gamma"] = float(max(0.25, p["gamma"] + dg))
                    add(q)
    elif family == "conf-3stage":
        for dt in (-0.005, 0.005):
            for dn in (-1, 1):
                q = dict(p)
                q["tau1"] = float(min(0.9999, max(0.9, p["tau1"] + dt)))
                q["tau2"] = float(min(q["tau1"], max(0.5, p["tau2"] + dt)))
                q["tau3"] = float(min(q["tau2"], max(0.5, p["tau3"] + dt)))
                q["n1"] = max(1, int(p["n1"] + dn))
                q["n2"] = max(1, int(p["n2"] + dn))
                q["n3"] = max(1, int(p["n3"] + dn))
                if q["n1"] >= q["n2"] >= q["n3"]:
                    add(q)
    return out[:40]


def _select(rows, spec, L):
    # “永不退出”在数学上满足 Δacc=0，但它不是 early exit；
    # 这类策略应等价于 none，不能作为候选最优点。
    feasible = [r for r in rows
                if r["feasible"] and r["mean_steps"] < L - 1e-9]
    if spec.tail_ratio is not None:
        feasible = [r for r in feasible
                    if r["p95_steps"] <= float(spec.tail_ratio) * L]
    if not feasible:
        return None
    if spec.objective == "p95_steps":
        key = lambda r: (r["p95_steps"], r["mean_steps"], COMPLEXITY_RANK[r["family"]])
    else:
        key = lambda r: (r["mean_steps"], r["p95_steps"], COMPLEXITY_RANK[r["family"]])
    return min(feasible, key=key)


@dataclass
class SearchResult:
    family: str
    params: dict
    metrics: dict
    feasible: bool
    candidates: list
    baseline: dict
    search_mode: str
    policy: object


def search_best(ts: TraceSet, spec):
    """在轨迹上搜索；返回 SearchResult。"""
    baseline = evaluate_policy(build_exit_policy("none"), ts)
    rows, seen = [], set()

    def add_row(family, params):
        key = (family, json.dumps(params, sort_keys=True))
        if key in seen:
            return None
        seen.add(key)
        try:
            policy = policy_from_params(family, params)
        except ValueError:
            return None
        m = evaluate_policy(policy, ts)
        row = dict(
            family=family,
            params=params,
            metrics=m,
            mean_steps=m["mean_steps"],
            p95_steps=m["p95_steps"],
            delta_acc=m["delta_acc"],
            work_pct=m["work_pct"],
            feasible=bool(m["delta_acc"] <= float(spec.epsilon) + 1e-9),
        )
        rows.append(row)
        return row

    families = FAMILIES if spec.family == "auto" else (spec.family,)
    for fam in families:
        for params in grids(fam, quick=spec.quick):
            add_row(fam, params)

    best = _select(rows, spec, ts.L)
    if best is not None and spec.refine:
        for params in neighbors(best["family"], best["params"]):
            add_row(best["family"], params)
        best = _select(rows, spec, ts.L)

    if best is None:
        if not spec.allow_fallback:
            raise NoFeasiblePolicyError(
                f"no policy satisfies Δacc <= {spec.epsilon} pt "
                f"(tail_ratio={spec.tail_ratio}); best Δacc="
                f"{min((r['delta_acc'] for r in rows), default=float('nan')):.3f}"
            )
        none = build_exit_policy("none")
        metrics = evaluate_policy(none, ts)
        return SearchResult(
            family="none", params={}, metrics=metrics, feasible=False,
            candidates=rows, baseline=baseline, search_mode="quick" if spec.quick else "standard",
            policy=none,
        )

    # 标记 selected（给 CSV 用）
    for r in rows:
        r["selected"] = (r["family"] == best["family"]
                         and json.dumps(r["params"], sort_keys=True)
                         == json.dumps(best["params"], sort_keys=True)
                         and r["feasible"])
    policy = policy_from_params(best["family"], best["params"])
    return SearchResult(
        family=best["family"], params=best["params"], metrics=best["metrics"],
        feasible=True, candidates=rows, baseline=baseline,
        search_mode="quick" if spec.quick else "standard", policy=policy,
    )


class NoFeasiblePolicyError(RuntimeError):
    pass
