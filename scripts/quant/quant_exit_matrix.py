#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""quant_exit_matrix.py — 用新量化流式/早退实现跑完整 18 模型矩阵。

矩阵：{CICIoT2022, CrossPlatform-Android} × {PTQ-int8, PTQ-w4a6, QAT-w4a6}
      × {pixel, packet, compressed}

协议（与 LEGACY `18_quant_early_exit` 对齐，但用新代码的 forward/traces）：
  - 非 pixel：固定截断（0.10–0.99 90 点，valid 按 ε 选最小可行 T）+ 五类自适应
    （conf-static / margin-static / combo-static / conf-annealed / conf-3stage，
    网格同 `scet_replay.family_grids()`），valid 选点、test 只评一次；
  - pixel：不做自适应，只做特殊固定截断：
      PTQ pixel 用 1% 网格（0.10–0.99）找 T* = argmax valid_acc；
      QAT pixel 用逐 step 全扫描找 T*（与旧 `qat_pixel_special.py` 同口径）；
  - traces 用新实现 `QuantExitModel.model.forward_prefix_logits`（fp32 轨迹，
    旧实现落盘为 fp16，本脚本在报告里注明该差异）。

输出（--out-dir）：
  traces/<tag>_{valid,test}.npz   新代码前缀轨迹（fp32）
  results/<tag>.json              单模型结果（可断点续跑）
  quant_summary.csv               18 模型全长精度
  exit_grid.csv                   12 个非 pixel 模型 × (none + 4 trunc + 20 head)
  trunc_scan.csv                  18 × 90 固定截断扫描
  prefix_acc.csv                  18 × 7 前缀精度
  special_pixel_trunc.csv         6 个 pixel 的特殊截断
  table_eps05_final.csv           18 行汇总（pixel 用特例；其余 best of adapt/trunc）

用法（远端）：
  ./.venv/bin/python scripts/quant/quant_exit_matrix.py \
      --out-dir /root/autodl-tmp/quant_exit_matrix_v2 --device cuda
"""

import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from quant.data import load_experiment_config, make_loader  # noqa: E402
from quant.runtime import load_ptq_exit_model, load_quant_exit_model  # noqa: E402
from quant.true_quant import to_true_quant  # noqa: E402
from policies.conf_step_exit import (  # noqa: E402
    AnnealedConfidenceStepExit,
    ComboStepExit,
    MarginStepExit,
    StaticConfidenceStepExit,
    ThreeStageExit,
    simulate_exit_fast,
)

EPS_LIST = (0.1, 0.3, 0.5, 1.0)
FRACS = tuple(round(0.10 + 0.01 * i, 2) for i in range(90))
RHO_GRID = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
PREFIX_POINTS = (0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 1.00)

TOKENIZER = {"pixel": "pixel", "packet": "packet", "compressed": "log_compressed_packet"}
EXPS = {
    ("CICIoT2022", "pixel"): "/root/autodl-tmp/experiments/base/s4d_classification/20261029_034347",
    ("CICIoT2022", "packet"): "/root/autodl-tmp/experiments/packet/s4d_classification/20261029_035428",
    ("CICIoT2022", "compressed"): "/root/autodl-tmp/experiments/compressed_packet/s4d_classification/20261029_091817",
    ("CrossPlatform-Android", "pixel"): "/root/autodl-tmp/experiments/android_pixel/s4d_classification/20261029_054705",
    ("CrossPlatform-Android", "packet"): "/root/autodl-tmp/experiments/android_packet/s4d_classification/20261029_054705",
    ("CrossPlatform-Android", "compressed"): "/root/autodl-tmp/experiments/android_compressed_packet/s4d_classification/20261029_062507",
}
QAT_CKPT = {
    ("CICIoT2022", "pixel"): "quant_qat_paper-w4a6-e10p/quant_best.pth",
    ("CICIoT2022", "packet"): "quant_qat_paper-w4a6/quant_best.pth",
    ("CICIoT2022", "compressed"): "quant_qat_paper-w4a6/quant_best.pth",
    ("CrossPlatform-Android", "pixel"): "quant_qat_paper-w4a6-e10p/quant_epoch1.pth",
    ("CrossPlatform-Android", "packet"): "quant_qat_paper-w4a6/quant_best.pth",
    ("CrossPlatform-Android", "compressed"): "quant_qat_paper-w4a6/quant_best.pth",
}
PTQ_SPECS = {
    "PTQ-int8": ("quant_gelu/ptq_uniform.json", "uniform-A8"),
    "PTQ-w4a6": ("quant_gelu/ptq_paper_w4a6.json", "paper_w4a6"),
}
DATASETS = ("CICIoT2022", "CrossPlatform-Android")
STRUCTS = ("pixel", "packet", "compressed")
QUANTS = ("PTQ-int8", "PTQ-w4a6", "QAT-w4a6")


# ----------------------------------------------------------------------
# 模型矩阵
# ----------------------------------------------------------------------
def build_specs():
    specs = []
    for ds in DATASETS:
        for st in STRUCTS:
            for q in QUANTS:
                exp = EXPS[(ds, st)]
                spec = dict(dataset=ds, structure=st, quant=q,
                            tokenizer=TOKENIZER[st], exp=exp)
                if q == "QAT-w4a6":
                    spec.update(kind="qat", ckpt=os.path.join(exp, QAT_CKPT[(ds, st)]))
                else:
                    fname, label = PTQ_SPECS[q]
                    spec.update(kind="ptq", ptq_json=os.path.join(exp, fname),
                                ptq_label=label)
                spec["tag"] = f"{ds.split('2')[0] if ds=='CICIoT2022' else 'AND'}-{st}-{q}"
                specs.append(spec)
    return specs


def tag_of(spec):
    ds = "CIC" if spec["dataset"] == "CICIoT2022" else "AND"
    return f"{ds}-{spec['structure']}-{spec['quant']}"


def build_qmodel(spec, cfg, device, calib_batches=4, true_quant=False):
    if spec["kind"] == "ptq":
        calib = make_loader(cfg, split="valid", batch_size=32, num_workers=0,
                            max_samples=calib_batches * 32, seed=1)
        qm = load_ptq_exit_model(
            os.path.join(spec["exp"], "best.pth"), spec["ptq_json"],
            label=spec["ptq_label"], calib_loader=calib, device=device,
        )
    else:
        qm = load_quant_exit_model(spec["ckpt"], family="none", device=device)
    if true_quant:
        to_true_quant(qm)
    return qm


# ----------------------------------------------------------------------
# 轨迹
# ----------------------------------------------------------------------
@torch.no_grad()
def dump_traces(qm, loader, device):
    model = qm.model
    confs, margins, preds, corrects, ys = [], [], [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model.forward_prefix_logits(x)          # (B, L, d_output)
        probs = torch.softmax(logits, dim=-1)
        conf, pred = probs.max(dim=-1)
        top2 = probs.topk(2, dim=-1).values
        margin = top2[..., 0] - top2[..., 1]
        confs.append(conf.float().cpu())
        margins.append(margin.float().cpu())
        preds.append(pred.to(torch.int16).cpu())
        corrects.append(pred.eq(y.unsqueeze(1)).cpu())
        ys.append(y.to(torch.int16).cpu())
    return {
        "conf": torch.cat(confs).numpy(),
        "margin": torch.cat(margins).numpy(),
        "pred": torch.cat(preds).numpy(),
        "correct": torch.cat(corrects).numpy(),
        "y": torch.cat(ys).numpy(),
    }


def traces_to_dev(tr, device):
    return {
        "conf": torch.from_numpy(tr["conf"]).to(device),
        "margin": torch.from_numpy(tr["margin"]).to(device),
        "pred": torch.from_numpy(tr["pred"].astype(np.int64)).to(device),
        "correct": torch.from_numpy(tr["correct"]).to(device),
        "y": torch.from_numpy(tr["y"].astype(np.int64)).to(device),
    }


# ----------------------------------------------------------------------
# 指标 / 策略回放
# ----------------------------------------------------------------------
def metrics(exits, tr, L):
    idx = (exits - 1).clamp(0, L - 1)
    ar = torch.arange(exits.numel(), device=exits.device)
    ok = tr["correct"][ar, idx]
    full_ok = tr["correct"][:, -1]
    acc = float(ok.float().mean()) * 100
    full_acc = float(full_ok.float().mean()) * 100
    steps = exits.float()
    q = lambda v, p: float(torch.quantile(v, p))
    return dict(
        acc=acc, full_acc=full_acc, delta=full_acc - acc,
        mean_steps=float(steps.mean()), p50=q(steps, 0.5), p90=q(steps, 0.9),
        p95=q(steps, 0.95), p99=q(steps, 0.99),
        work_pct=100.0 * float((steps / L).mean()),
        exit_ratio=100.0 * float((exits < L).float().mean()),
        premature=float(((~ok) & full_ok).float().sum()
                        / max(int(full_ok.sum()), 1)) * 100.0,
    )


def eval_policy(pol, tr, L):
    exits, _ = simulate_exit_fast(pol, tr["conf"], tr["margin"], tr["pred"], L)
    return metrics(exits, tr, L)


def family_grids():
    conf, margin, combo, anneal, three = [], [], [], [], []
    for tau in (0.90, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9995):
        for n in (1, 2, 3, 5):
            for r in RHO_GRID:
                conf.append(StaticConfidenceStepExit(tau=tau, patience=n, rho_min=r))
    for tm in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        for n in (1, 2, 3, 5):
            for r in RHO_GRID:
                margin.append(MarginStepExit(tau_margin=tm, patience=n, rho_min=r))
    for tc in (0.98, 0.99):
        for tm in (0.7, 0.8, 0.9):
            for n in (2, 3, 5):
                for r in (0.20, 0.40, 0.60):
                    for s in (False, True):
                        combo.append(ComboStepExit(tau_conf=tc, tau_margin=tm,
                                                   patience=n, rho_min=r,
                                                   require_stable_pred=s))
    for hi in (0.99, 0.999, 0.9995):
        for lo in (0.90, 0.95, 0.98):
            for g in (0.5, 1.0, 2.0):
                for n in (2, 3):
                    for r in (0.20, 0.40, 0.60, 0.70):
                        anneal.append(AnnealedConfidenceStepExit(
                            tau_hi=hi, tau_lo=lo, gamma=g, patience=n, rho_min=r))
    for tau in ((0.999, 0.99, 0.95), (0.999, 0.98, 0.90), (0.995, 0.98, 0.90)):
        for ns in ((5, 3, 2), (5, 3, 1), (3, 2, 1)):
            for b in ((0.30, 0.60), (0.40, 0.75)):
                for r in (0.20, 0.40, 0.50, 0.60):
                    three.append(ThreeStageExit(
                        tau1=tau[0], tau2=tau[1], tau3=tau[2],
                        n1=ns[0], n2=ns[1], n3=ns[2],
                        b1=b[0], b2=b[1], rho_min=r))
    return {"conf-static": conf, "margin-static": margin, "combo-static": combo,
            "conf-annealed": anneal, "conf-3stage": three}


# ----------------------------------------------------------------------
# 固定截断 / 五类自适应
# ----------------------------------------------------------------------
def full_exits(tr, L, device):
    return torch.full((tr["conf"].shape[0],), L, dtype=torch.long, device=device)


def trunc_exits(tr, T, device):
    return torch.full((tr["conf"].shape[0],), int(T), dtype=torch.long, device=device)


def trunc_scan(valid, test, L):
    rows = []
    for frac in FRACS:
        T = max(1, min(L, int(math.ceil(frac * L))))
        mv = metrics(trunc_exits(valid, T, valid["conf"].device), valid, L)
        mt = metrics(trunc_exits(test, T, test["conf"].device), test, L)
        rows.append(dict(frac=frac, T=T, valid=mv, test=mt))
    return rows


def select_trunc(scan, eps):
    feas = [r for r in scan if r["valid"]["delta"] <= eps + 1e-9]
    if feas:
        return min(feas, key=lambda r: r["T"]), 1
    return min(scan, key=lambda r: (r["valid"]["delta"], r["T"])), 0


def head_grid(valid, test, L):
    rows = []
    for fam, policies in family_grids().items():
        vm = [(eval_policy(p, valid, L), p) for p in policies]
        for e in EPS_LIST:
            feas = [(m, p) for m, p in vm if m["delta"] <= e + 1e-9]
            if feas:
                mv, pol = min(feas, key=lambda z: (z[0]["mean_steps"], z[0]["p95"]))
                feasible = 1
            else:
                mv, pol = min(vm, key=lambda z: (z[0]["delta"], z[0]["mean_steps"]))
                feasible = 0
            mt = eval_policy(pol, test, L)
            rows.append(dict(family=fam, eps=e, feasible=feasible,
                             params=json.dumps(pol.state_dict(), default=str,
                                               sort_keys=True),
                             valid=mv, test=mt))
    return rows


# ----------------------------------------------------------------------
# Pixel 特例
# ----------------------------------------------------------------------
def curve_acc(correct):
    return correct.mean(axis=0) * 100.0


def pixel_grid(L, grid):
    if grid == "all":
        return list(range(1, L + 1))
    if grid == "frac1pct":
        return sorted({max(1, min(L, int(math.ceil(f * L)))) for f in FRACS})
    raise ValueError(grid)


def pixel_special(valid, test, L, grid):
    va = curve_acc(valid["correct"].cpu().numpy())
    ta = curve_acc(test["correct"].cpu().numpy())
    cands = pixel_grid(L, grid)
    idx = np.asarray(cands) - 1
    T = int(cands[int(np.argmax(va[idx]))])
    return dict(
        L=L, full_valid=float(va[-1]), full_test=float(ta[-1]),
        T_star=T, frac=T / max(L, 1),
        valid_acc_at_Tstar=float(va[T - 1]),
        test_acc_at_Tstar=float(ta[T - 1]),
        delta_acc=float(ta[-1] - ta[T - 1]),
        work_pct=100.0 * T / max(L, 1),
        test_peak_step=int(np.argmax(ta)) + 1,
        test_peak_acc=float(ta.max()),
        grid=grid,
    )


# ----------------------------------------------------------------------
# 每模型主流程
# ----------------------------------------------------------------------
def run_model(spec, cfg, device, out_dir, args):
    tag = tag_of(spec)
    tag_dir = os.path.join(out_dir, "results")
    os.makedirs(tag_dir, exist_ok=True)
    res_path = os.path.join(tag_dir, f"{tag}.json")
    if os.path.isfile(res_path) and not args.force:
        print(f"[skip] {tag} (cached)", flush=True)
        with open(res_path, encoding="utf-8") as f:
            return json.load(f)

    t0 = time.time()
    qm = build_qmodel(spec, cfg, device, true_quant=args.true_quant)
    loaders = {}
    traces = {}
    tdir = os.path.join(out_dir, "traces")
    os.makedirs(tdir, exist_ok=True)
    for split in ("valid", "test"):
        loader = make_loader(
            cfg, split=split, data_dir=args.data_dir,
            batch_size=args.batch_size, num_workers=args.num_workers,
            max_samples=None, seed=0,
        )
        loaders[split] = loader
        npz = os.path.join(tdir, f"{tag}_{split}.npz")
        if os.path.isfile(npz) and not args.force:
            with np.load(npz) as d:
                traces[split] = {k: d[k] for k in d.files}
            print(f"  [{tag}] {split}: trace cached", flush=True)
        else:
            t1 = time.time()
            tr = dump_traces(qm, loader, device)
            np.savez(npz, **tr)
            traces[split] = tr
            print(f"  [{tag}] {split}: n={len(tr['y'])} L={tr['conf'].shape[1]} "
                  f"dump {time.time()-t1:.0f}s", flush=True)

    valid = traces_to_dev(traces["valid"], device)
    test = traces_to_dev(traces["test"], device)
    L = int(valid["conf"].shape[1])
    n_valid = int(valid["y"].numel())
    n_test = int(test["y"].numel())
    full_valid = float(valid["correct"][:, -1].float().mean() * 100)
    full_test = float(test["correct"][:, -1].float().mean() * 100)
    mean_conf = float(test["conf"][:, -1].mean() * 100)

    summary = dict(dataset=spec["dataset"], structure=spec["structure"],
                   quant=spec["quant"], tokenizer=spec["tokenizer"], L=L,
                   valid_n=n_valid, test_n=n_test,
                   valid_acc=full_valid, test_acc=full_test,
                   mean_conf=mean_conf,
                   exp=spec.get("ckpt") or spec.get("ptq_json"))

    # prefix acc（test）
    test_curve = curve_acc(test["correct"].cpu().numpy())
    prefix_rows = []
    for p in PREFIX_POINTS:
        T = max(1, min(L, int(math.ceil(p * L))))
        prefix_rows.append(dict(frac=p, T=T, test_acc=float(test_curve[T - 1])))

    # 固定截断 scan（所有模型都算，供参考/复现）
    scan = trunc_scan(valid, test, L)
    trunc_rows = [dict(frac=r["frac"], T=r["T"],
                       valid_delta=r["valid"]["delta"],
                       valid_acc=r["valid"]["acc"],
                       test_delta=r["test"]["delta"],
                       test_acc=r["test"]["acc"],
                       test_work_pct=r["test"]["work_pct"],
                       **{f"feasible_{str(e).replace('.', '_')}":
                          int(r["valid"]["delta"] <= e + 1e-9) for e in EPS_LIST})
                  for r in scan]

    grid_rows = []
    special = None
    if spec["structure"] == "pixel":
        grid = "frac1pct" if spec["quant"].startswith("PTQ") else "all"
        special = pixel_special(valid, test, L, grid)
        print(f"  [{tag}] pixel special: T*={special['T_star']} "
              f"test={special['test_acc_at_Tstar']:.2f}% delta={special['delta_acc']:+.2f}",
              flush=True)
    else:
        # none
        m = metrics(full_exits(valid, L, device), valid, L)
        mtest = metrics(full_exits(test, L, device), test, L)
        grid_rows.append(dict(strategy="none", eps=0.0, feasible=1, params="{}",
                              valid=m, test=mtest))
        for e in EPS_LIST:
            (r, feas) = select_trunc(scan, e)
            grid_rows.append(dict(strategy="trunc", eps=e, feasible=feas,
                                  params=json.dumps({"frac": r["frac"], "T": r["T"]},
                                                    sort_keys=True),
                                  valid=r["valid"], test=r["test"]))
        for row in head_grid(valid, test, L):
            grid_rows.append(dict(strategy=row["family"], eps=row["eps"],
                                  feasible=row["feasible"], params=row["params"],
                                  valid=row["valid"], test=row["test"]))
        print(f"  [{tag}] grid done: {len(grid_rows)} rows", flush=True)

    out = dict(spec=spec, summary=summary, prefix=prefix_rows,
               trunc_scan=trunc_rows, grid=grid_rows, special=special,
               elapsed_s=time.time() - t0)
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"  [{tag}] saved ({time.time()-t0:.0f}s)", flush=True)
    del qm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


# ----------------------------------------------------------------------
# 汇总表
# ----------------------------------------------------------------------
def fmt_metric_row(spec, strategy, eps, feasible, params, m, split):
    return dict(
        dataset=spec["dataset"], structure=spec["structure"], quant=spec["quant"],
        tokenizer=spec["tokenizer"], L=0, strategy=strategy,
        eps=eps, feasible=feasible, params=params,
        **{f"{split}_acc": round(m["acc"], 6),
           f"{split}_delta": round(m["delta"], 6),
           f"{split}_mean_steps": round(m["mean_steps"], 4),
           f"{split}_p95": round(m["p95"], 4),
           f"{split}_work_pct": round(m["work_pct"], 4),
           f"{split}_premature": round(m["premature"], 6)}
    )


def assemble(results, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    summary_rows, grid_rows, trunc_rows, prefix_rows = [], [], [], []
    special_rows, table_rows = [], []

    for res in results:
        spec = res["spec"]
        sm = res["summary"]
        L = sm["L"]
        summary_rows.append(dict(
            dataset=sm["dataset"], structure=sm["structure"], quant=sm["quant"],
            tokenizer=sm["tokenizer"], L=L,
            valid_n=sm["valid_n"], test_n=sm["test_n"],
            valid_acc=round(sm["valid_acc"], 4),
            test_acc=round(sm["test_acc"], 4),
            mean_conf=round(sm["mean_conf"] / 100.0, 4),
            exp=sm["exp"],
        ))
        for r in res["prefix"]:
            prefix_rows.append(dict(dataset=sm["dataset"], structure=sm["structure"],
                                    quant=sm["quant"], tokenizer=sm["tokenizer"],
                                    L=L, frac=r["frac"], T=r["T"],
                                    test_acc=round(r["test_acc"], 4)))
        for r in res["trunc_scan"]:
            trunc_rows.append(dict(
                dataset=sm["dataset"], structure=sm["structure"], quant=sm["quant"],
                tokenizer=sm["tokenizer"], L=L, frac=r["frac"], T=r["T"],
                valid_delta=round(r["valid_delta"], 6),
                valid_acc=round(r["valid_acc"], 6),
                test_delta=round(r["test_delta"], 6),
                test_acc=round(r["test_acc"], 6),
                test_work_pct=round(r["test_work_pct"], 4),
                feasible_0_1=int(r["feasible_0_1"]), feasible_0_3=int(r["feasible_0_3"]),
                feasible_0_5=int(r["feasible_0_5"]), feasible_1_0=int(r["feasible_1_0"]),
            ))

        if res["special"]:
            sp = res["special"]
            special_rows.append(dict(
                dataset=sm["dataset"], structure=sm["structure"], quant=sm["quant"],
                tokenizer=sm["tokenizer"], L=L,
                full_valid=round(sp["full_valid"], 4),
                full_test=round(sp["full_test"], 4),
                T_star=sp["T_star"], frac=round(sp["frac"], 4),
                valid_acc_at_Tstar=round(sp["valid_acc_at_Tstar"], 4),
                test_acc_at_Tstar=round(sp["test_acc_at_Tstar"], 4),
                delta_acc=round(sp["delta_acc"], 4),
                work_pct=round(sp["work_pct"], 4),
                test_peak_step=sp["test_peak_step"],
                test_peak_acc=round(sp["test_peak_acc"], 4),
                grid=sp["grid"],
            ))
            table_rows.append(dict(
                dataset=sm["dataset"], structure=sm["structure"], quant=sm["quant"],
                L=L, full_valid=round(sm["valid_acc"], 4),
                full_test=round(sm["test_acc"], 4),
                mean_conf=round(sm["mean_conf"] / 100.0, 4),
                adapt_family="—（特例）", adapt_valid_delta="", adapt_test_delta="",
                adapt_steps="", adapt_work="",
                trunc_T=sp["T_star"],
                trunc_valid_delta=round(sp["full_valid"] - sp["valid_acc_at_Tstar"], 4),
                trunc_test_delta=round(sp["delta_acc"], 4),
                trunc_work=round(sp["work_pct"], 4),
                best_strategy="trunc@val_peak",
                best_test_delta=round(sp["delta_acc"], 4),
                best_steps=float(sp["T_star"]), best_work=round(sp["work_pct"], 4),
                over_budget=int(sp["delta_acc"] > 0.5 + 1e-9),
                note=f"special: T*=argmax valid_acc ({sp['frac']*100:.2f}%L, grid={sp['grid']})",
            ))
        else:
            for r in res["grid"]:
                row = fmt_metric_row(spec, r["strategy"], r["eps"], r["feasible"],
                                     r["params"], r["valid"], "valid")
                mtest = r["test"]
                row.update({f"test_acc": round(mtest["acc"], 6),
                            "test_delta": round(mtest["delta"], 6),
                            "test_mean_steps": round(mtest["mean_steps"], 4),
                            "test_p95": round(mtest["p95"], 4),
                            "test_work_pct": round(mtest["work_pct"], 4),
                            "test_premature": round(mtest["premature"], 6)})
                row["L"] = L
                grid_rows.append(row)
            # eps=0.5 final table
            e = 0.5
            fam_rows = [r for r in res["grid"]
                        if r["strategy"] not in ("none", "trunc") and r["eps"] == e]
            feas = [r for r in fam_rows if r["feasible"]]
            if feas:
                adapt = min(feas, key=lambda r: (r["valid"]["mean_steps"], r["valid"]["p95"]))
            else:
                adapt = min(fam_rows, key=lambda r: (r["valid"]["delta"], r["valid"]["mean_steps"]))
            trunc = [r for r in res["grid"]
                     if r["strategy"] == "trunc" and r["eps"] == e][0]
            cand = [x for x in (adapt, trunc) if x["feasible"]] or [adapt, trunc]
            best = min(cand, key=lambda r: (r["valid"]["mean_steps"], r["valid"]["p95"]))
            trunc_T = json.loads(trunc["params"])["T"]
            table_rows.append(dict(
                dataset=sm["dataset"], structure=sm["structure"], quant=sm["quant"],
                L=L, full_valid=round(sm["valid_acc"], 4),
                full_test=round(sm["test_acc"], 4),
                mean_conf=round(sm["mean_conf"] / 100.0, 4),
                adapt_family=adapt["strategy"] if adapt["feasible"] else adapt["strategy"] + "(inf)",
                adapt_valid_delta=round(adapt["valid"]["delta"], 4),
                adapt_test_delta=round(adapt["test"]["delta"], 4),
                adapt_steps=round(adapt["valid"]["mean_steps"], 1),
                adapt_work=round(adapt["valid"]["work_pct"], 1),
                trunc_T=trunc_T,
                trunc_valid_delta=round(trunc["valid"]["delta"], 4),
                trunc_test_delta=round(trunc["test"]["delta"], 4),
                trunc_work=round(trunc["valid"]["work_pct"], 1),
                best_strategy=(best["strategy"] if best["strategy"] != "trunc"
                               else "trunc@eps0.5"),
                best_test_delta=round(best["test"]["delta"], 4),
                best_steps=round(best["valid"]["mean_steps"], 1),
                best_work=round(best["valid"]["work_pct"], 1),
                over_budget=int(best["test"]["delta"] > 0.5 + 1e-9),
                note="",
            ))

    def write(name, rows):
        if not rows:
            return
        with open(os.path.join(out_dir, name), "w", newline="",
                  encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"  [saved] {name} ({len(rows)} rows)", flush=True)

    write("quant_summary.csv", summary_rows)
    write("exit_grid.csv", grid_rows)
    write("trunc_scan.csv", trunc_rows)
    write("prefix_acc.csv", prefix_rows)
    write("special_pixel_trunc.csv", special_rows)
    write("table_eps05_final.csv", table_rows)
    return dict(summary=summary_rows, grid=grid_rows, trunc=trunc_rows,
                prefix=prefix_rows, special=special_rows, table=table_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-dir", default="/root/autodl-tmp/datasets/NetMamba")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--only", default=None, help="按 tag 子串过滤")
    ap.add_argument("--force", action="store_true", help="忽略缓存重跑")
    ap.add_argument("--true-quant", action="store_true",
                    help="推理时切换到 INT8 true-quant（Phase A）")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    specs = build_specs()
    if args.only:
        specs = [s for s in specs if args.only in tag_of(s)]
    print(f"models: {len(specs)} | device={device} | out={args.out_dir}", flush=True)

    results = []
    for i, spec in enumerate(specs, 1):
        print(f"\n[{i}/{len(specs)}] {tag_of(spec)} {spec.get('ckpt') or spec.get('ptq_json')}",
              flush=True)
        cfg = load_experiment_config(spec["exp"])
        try:
            results.append(run_model(spec, cfg, device, args.out_dir, args))
        except Exception as exc:  # noqa: BLE001
            print(f"  [ERROR] {tag_of(spec)}: {type(exc).__name__}: {exc}",
                  flush=True)
            continue

    if not results:
        raise SystemExit("no results")
    assemble(results, args.out_dir)
    print("\n[done]", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
