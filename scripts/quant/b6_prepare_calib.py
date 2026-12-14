#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""B6：汇总 FP / quant-fake 的旧标定结果，补 FP 固定截断 T，并合并 true 新标定。

旧结果来源：
  - FP 5 类自适应：/root/autodl-tmp/exit_v3/strategy_sweep/strategy_grid.csv (eps=0.5)
  - FP 固定截断：由旧 FP traces 按同一协议补 T（不重跑模型）
  - quant-fake 5 类/固定截断：/root/autodl-tmp/quant_exit_matrix_v2/exit_grid.csv (eps=0.5)
  - quant pixel 特殊固定截断（fake）：.../special_pixel_trunc.csv
  - quant-true 新标定：b6_true_calib.json
"""

import argparse
import csv
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from early_exit.config import policy_from_params  # noqa: E402
from policies.conf_step_exit import simulate_exit_fast  # noqa: E402

EPS = 0.5
FRACS = tuple(round(0.10 + 0.01 * i, 2) for i in range(90))
DS_MAP = {"CICIoT2022": "CIC", "CrossPlatform-Android": "AND"}
TOK_MAP = {"pixel": "pixel", "packet": "packet",
           "log_compressed_packet": "compressed"}
FP_TRACE_ROOT = "/root/autodl-tmp/exit_v3/traces"
FP_GRID = "/root/autodl-tmp/exit_v3/strategy_sweep/strategy_grid.csv"
FAKE_GRID = "/root/autodl-tmp/quant_exit_matrix_v2/exit_grid.csv"
FAKE_PIXEL = "/root/autodl-tmp/quant_exit_matrix_v2/special_pixel_trunc.csv"
TRUE_CALIB = "/root/tq_probe/b6_true_calib.json"


def _norm_test(full, acc, delta, steps, p95, work):
    return {
        "full_acc": round(float(full), 4),
        "acc": round(float(acc), 4),
        "delta": round(float(delta), 4),
        "mean_steps": round(float(steps), 4),
        "p95": round(float(p95), 4),
        "work_pct": round(float(work), 4),
    }


def _trunc_fp(ds, structure, L):
    base = os.path.join(FP_TRACE_ROOT,
                        "CICIoT2022" if ds == "CIC" else "CrossPlatform-Android",
                        "pixel" if structure == "pixel" else
                        ("packet" if structure == "packet"
                         else "log_compressed_packet"),
                        "seed0")
    va = np.load(os.path.join(base, "valid.npz"))
    ta = np.load(os.path.join(base, "test.npz"))
    vc = torch.as_tensor(va["correct"])
    tc = torch.as_tensor(ta["correct"])
    full_v = float(vc[:, -1].float().mean() * 100)
    full_t = float(tc[:, -1].float().mean() * 100)
    rows = []
    for frac in FRACS:
        T = max(1, min(L, int(math.ceil(frac * L))))
        v_acc = float(vc[:, T - 1].float().mean() * 100)
        t_acc = float(tc[:, T - 1].float().mean() * 100)
        rows.append({
            "T": T, "frac": frac,
            "valid": {"full_acc": round(full_v, 4), "acc": round(v_acc, 4),
                      "delta": round(full_v - v_acc, 4),
                      "mean_steps": T, "p95": T,
                      "work_pct": round(100.0 * T / L, 4)},
            "test": {"full_acc": round(full_t, 4), "acc": round(t_acc, 4),
                     "delta": round(full_t - t_acc, 4),
                     "mean_steps": T, "p95": T,
                     "work_pct": round(100.0 * T / L, 4)},
        })
    feas = [r for r in rows if r["valid"]["delta"] <= EPS + 1e-9]
    best = min(feas, key=lambda r: r["T"]) if feas else min(
        rows, key=lambda r: (r["valid"]["delta"], r["T"]))
    return {"T": best["T"], "frac": best["frac"], "feasible": bool(feas),
            "valid": best["valid"], "test": best["test"]}


def _fp_valid_metrics(ds, structure, L):
    base = os.path.join(FP_TRACE_ROOT,
                        "CICIoT2022" if ds == "CIC" else "CrossPlatform-Android",
                        "pixel" if structure == "pixel" else
                        ("packet" if structure == "packet"
                         else "log_compressed_packet"), "seed0")
    va = np.load(os.path.join(base, "valid.npz"))
    return {
        "conf": torch.as_tensor(va["conf"]),
        "margin": torch.as_tensor(va["margin"]),
        "pred": torch.as_tensor(va["pred"]),
        "correct": torch.as_tensor(va["correct"]),
    }


def _valid_from_exits(exits, tr, L):
    ar = torch.arange(tr["correct"].shape[0])
    idx = (exits - 1).long()
    full = float(tr["correct"][:, -1].float().mean() * 100)
    acc = float(tr["correct"][ar, idx].float().mean() * 100)
    steps = exits.float()
    return {
        "full_acc": round(full, 4), "acc": round(acc, 4),
        "delta": round(full - acc, 4),
        "mean_steps": round(float(steps.mean()), 4),
        "p95": round(float(torch.quantile(steps, 0.95)), 4),
        "work_pct": round(100.0 * float(steps.mean()) / L, 4),
        "feasible": bool(full - acc <= EPS + 1e-9),
    }


def load_fp():
    rows = list(csv.DictReader(open(FP_GRID, encoding="utf-8-sig")))
    out = {}
    for r in rows:
        if float(r["eps"]) != EPS:
            continue
        ds = DS_MAP[r["dataset"]]
        structure = TOK_MAP[r["tokenizer"]]
        L = int(r["L"])
        d = out.setdefault(ds, {}).setdefault(structure, {
            "L": L, "families": {}})
        d["families"][r["family"]] = {
            "params": json.loads(r["params"]),
            "valid": {"delta": round(float(r["valid_delta_acc"]), 4),
                      "feasible": bool(int(r["valid_feasible"]))},
            "test": _norm_test(r["test_full_acc"], r["test_acc"],
                               r["test_delta_acc"], r["test_mean_steps"],
                               r["test_p95_steps"], r["test_work_pct"]),
        }
    for ds in out:
        for structure in out[ds]:
            L = out[ds][structure]["L"]
            out[ds][structure]["trunc"] = _trunc_fp(ds, structure, L)
            tr = _fp_valid_metrics(ds, structure, L)
            for fam, val in out[ds][structure]["families"].items():
                pol = policy_from_params(fam, val["params"])
                exits, _ = simulate_exit_fast(
                    pol, tr["conf"], tr["margin"], tr["pred"], L)
                vm = _valid_from_exits(exits, tr, L)
                out[ds][structure]["families"][fam]["valid"] = vm
    return out


def _fake_test(r):
    full = float(r["test_acc"]) + float(r["test_delta"])
    return _norm_test(full, r["test_acc"], r["test_delta"],
                      r["test_mean_steps"], r["test_p95"],
                      r["test_work_pct"])


def load_fake():
    rows = list(csv.DictReader(open(FAKE_GRID, encoding="utf-8-sig")))
    out = {}
    for r in rows:
        if float(r["eps"]) != EPS:
            continue
        if r["structure"] == "pixel":
            continue
        if r["quant"] not in ("PTQ-w4a6", "QAT-w4a6"):
            continue
        ds = DS_MAP[r["dataset"]]
        structure = "compressed" if r["structure"] == "compressed" else r["structure"]
        L = int(r["L"])
        kind = "PTQ-w4a6-fake" if r["quant"] == "PTQ-w4a6" else "QAT-w4a6-fake"
        d = out.setdefault(kind, {}).setdefault(ds, {}).setdefault(structure, {
            "L": L, "families": {}, "trunc": None})
        if r["strategy"] == "trunc":
            p = json.loads(r["params"])
            d["trunc"] = {
                "T": int(p["T"]), "frac": float(p.get("frac", 0.0)),
                "feasible": bool(int(r["feasible"])),
                "valid": {"delta": round(float(r["valid_delta"]), 4),
                          "mean_steps": round(float(r["valid_mean_steps"]), 4),
                          "p95": round(float(r["valid_p95"]), 4),
                          "feasible": bool(int(r["feasible"]))},
                "test": _fake_test(r),
            }
        elif r["strategy"] in ("conf-static", "margin-static", "combo-static",
                               "conf-annealed", "conf-3stage"):
            d["families"][r["strategy"]] = {
                "params": json.loads(r["params"]),
                "valid": {"delta": round(float(r["valid_delta"]), 4),
                          "mean_steps": round(float(r["valid_mean_steps"]), 4),
                          "p95": round(float(r["valid_p95"]), 4),
                          "feasible": bool(int(r["feasible"]))},
                "test": _fake_test(r),
            }
    return out


def load_fake_pixel():
    rows = list(csv.DictReader(open(FAKE_PIXEL, encoding="utf-8-sig")))
    out = {}
    for r in rows:
        if r["quant"] not in ("PTQ-w4a6", "QAT-w4a6"):
            continue
        ds = DS_MAP[r["dataset"]]
        kind = "PTQ-w4a6-fake" if r["quant"] == "PTQ-w4a6" else "QAT-w4a6-fake"
        t = int(r["T_star"])
        out.setdefault(kind, {})[ds] = {
            "T_star": t, "frac": round(t / int(r["L"]), 4),
            "grid": r["grid"],
            "full_valid": round(float(r["full_valid"]), 4),
            "full_test": round(float(r["full_test"]), 4),
            "valid_acc_at_Tstar": round(float(r["valid_acc_at_Tstar"]), 4),
            "test_acc_at_Tstar": round(float(r["test_acc_at_Tstar"]), 4),
            "delta": round(float(r["delta_acc"]), 4),
            "work_pct": round(float(r["work_pct"]), 4),
        }
    return out


def load_true(path):
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for row in d["main"]:
        kind = "PTQ-w4a6-true" if row["kind"] == "PTQ" else "QAT-w4a6-true"
        out.setdefault(kind, {}).setdefault(row["dataset"], {})[row["structure"]] = {
            "L": row["L"],
            "full_valid": row["full_valid"], "full_test": row["full_test"],
            "families": row["families"],
            "trunc": row["trunc"],
        }
    pixel = {}
    for row in d["pixel_special"]:
        kind = "PTQ-w4a6-true" if row["kind"] == "PTQ" else "QAT-w4a6-true"
        pixel.setdefault(kind, {})[row["dataset"]] = row["special"]
    return out, pixel


def add_best(entry):
    fams = entry.get("families") or {}
    if not fams:
        return
    rows = list(fams.items())
    feas = [(f, v) for f, v in rows
            if v["valid"].get("delta", 1e9) <= EPS + 1e-9]
    if feas:
        best_f, best_v = min(
            feas, key=lambda z: (z[1]["valid"].get("mean_steps", 1e9),
                                 z[1]["valid"].get("p95", 1e9)))
        feasible = True
    else:
        best_f, best_v = min(
            rows, key=lambda z: (z[1]["valid"].get("delta", 1e9),
                                 z[1]["valid"].get("mean_steps", 1e9)))
        feasible = False
    entry["best"] = {
        "family": best_f, "params": best_v["params"],
        "valid": best_v["valid"], "test": best_v["test"],
        "feasible": feasible,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--true-calib", default=TRUE_CALIB)
    ap.add_argument("--out", default="/root/tq_probe/b6_calibration.json")
    args = ap.parse_args()
    fp = load_fp()
    fake = load_fake()
    pixel_fake = load_fake_pixel()
    true, pixel_true = load_true(args.true_calib)
    for ds in fp:
        for st in fp[ds]:
            add_best(fp[ds][st])
    for kind in fake:
        for ds in fake[kind]:
            for st in fake[kind][ds]:
                add_best(fake[kind][ds][st])
    for kind in true:
        for ds in true[kind]:
            for st in true[kind][ds]:
                add_best(true[kind][ds][st])
    res = {"eps": EPS, "FP": fp, "quant_fake": fake,
           "quant_true": true,
           "pixel_special_fake": pixel_fake,
           "pixel_special_true": pixel_true}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {args.out}")
    print("FP structures:", {ds: list(v) for ds, v in fp.items()})
    print("fake:", {k: {ds: list(v) for ds, v in d.items()} for k, d in fake.items()})
    print("true:", {k: {ds: list(v) for ds, v in d.items()} for k, d in true.items()})


if __name__ == "__main__":
    main()
