#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""B6：quant-true 的 5 类自适应策略 + 固定截断重新标定。

只在 valid 上搜索（ε=0.5），test 只评一次；轨迹由 quant-true 的 chunk 图
前向（custom int8 kernel + quant tail）产生，与运行时 bucket graph 同口径。

输出：
  b6_true_calib.json:
    - main: CIC/Android × {packet, compressed} × {PTQ-w4a6, QAT-w4a6}
      × 5 adaptive families + trunc
    - pixel_special: CIC/Android × pixel × {PTQ-w4a6, QAT-w4a6}
      T* = valid 前缀准确率首次峰值（PTQ: 1% 网格, QAT: 逐 step）
"""

import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

from fast_exit.quant_convert import build_quant_source_model  # noqa: E402
from policies.chunk_exit import family_grids  # noqa: E402
from policies.conf_step_exit import simulate_exit_fast  # noqa: E402
from quant.data import load_experiment_config, make_loader  # noqa: E402
from quant.int_backend import ChunkedRecurrenceBackend  # noqa: E402
from quant.model import load_quant_checkpoint  # noqa: E402

EPS = 0.5
FRACS = tuple(round(0.10 + 0.01 * i, 2) for i in range(90))

EXPS = {
    ("CIC", "pixel"): "/root/autodl-tmp/experiments/base/s4d_classification/20261029_034347",
    ("CIC", "packet"): "/root/autodl-tmp/experiments/packet/s4d_classification/20261029_035428",
    ("CIC", "compressed"): "/root/autodl-tmp/experiments/compressed_packet/s4d_classification/20261029_091817",
    ("AND", "pixel"): "/root/autodl-tmp/experiments/android_pixel/s4d_classification/20261029_054705",
    ("AND", "packet"): "/root/autodl-tmp/experiments/android_packet/s4d_classification/20261029_054705",
    ("AND", "compressed"): "/root/autodl-tmp/experiments/android_compressed_packet/s4d_classification/20261029_062507",
}
QAT_PIXEL = {
    "CIC": "quant_qat_paper-w4a6-e10p/quant_best.pth",
    "AND": "quant_qat_paper-w4a6-e10p/quant_epoch1.pth",
}
QAT_OTHER = "quant_qat_paper-w4a6/quant_best.pth"
PTQ_JSON = "quant_gelu/ptq_paper_w4a6.json"
PTQ_LABEL = "paper_w4a6"
PTQ_INT8_JSON = "quant_gelu/ptq_uniform.json"
PTQ_INT8_LABEL = "uniform-A8"


def build_model(ds, structure, kind, device, data_dir):
    exp = EXPS[(ds, structure)]
    if kind in ("PTQ", "PTQ-int8"):
        m, _, _ = build_quant_source_model(
            exp,
            ptq_json=os.path.join(
                exp, PTQ_JSON if kind == "PTQ" else PTQ_INT8_JSON),
            ptq_label=(PTQ_LABEL if kind == "PTQ" else PTQ_INT8_LABEL),
            data_dir=data_dir, device=device)
        m.streaming = False
    else:
        ckpt = QAT_PIXEL[ds] if structure == "pixel" else QAT_OTHER
        m = load_quant_checkpoint(os.path.join(exp, ckpt),
                                  map_location=device, streaming=False)
    m.eval()
    m.set_quantization(True)
    m.set_observing(False)
    m.prepare_for_inference()
    return m, exp


@torch.no_grad()
def collect_true_traces(be, loader, device, chunk=32):
    model = be.model
    confs, margins, preds, corrects, ys = [], [], [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        B, L, _ = x.shape
        states = [None] * len(be.kernels)
        pool = torch.zeros(B, model.d_model, device=device)
        logits_all = torch.empty(B, L, model.d_output, device=device)
        for t0 in range(0, L, chunk):
            T = min(chunk, L - t0)
            feats, states = be._chunk_forward(x[:, t0:t0 + T], states,
                                              state_out=None)
            pool_all = pool.unsqueeze(-1) + feats.cumsum(dim=-1)
            denom = torch.arange(t0 + 1, t0 + T + 1, device=device,
                                 dtype=feats.dtype).view(1, 1, T)
            pooled = pool_all / denom
            if (model.cfg.quantize_activations
                    and model._active(model.q_head)):
                pooled = model.q_head(pooled)
            logits_all[:, t0:t0 + T] = model.decoder(
                pooled.transpose(-1, -2))
            pool = pool_all[..., -1]
        probs = torch.softmax(logits_all.float(), dim=-1)
        c, p = probs.max(dim=-1)
        top2 = probs.topk(2, dim=-1).values
        confs.append(c.cpu())
        margins.append((top2[..., 0] - top2[..., 1]).cpu())
        preds.append(p.cpu())
        corrects.append(p.eq(y.to(device).unsqueeze(1)).cpu())
        ys.append(y)
    return {
        "conf": torch.cat(confs),
        "margin": torch.cat(margins),
        "pred": torch.cat(preds),
        "correct": torch.cat(corrects),
        "y": torch.cat(ys),
    }


def _metrics_from_exits(exits, tr, L):
    ar = torch.arange(tr["correct"].shape[0], device=tr["conf"].device)
    idx = (exits - 1).long()
    full = float(tr["correct"][:, -1].float().mean() * 100)
    acc = float(tr["correct"][ar, idx].float().mean() * 100)
    steps = exits.float()
    return {
        "full_acc": round(full, 4),
        "acc": round(acc, 4),
        "delta": round(full - acc, 4),
        "mean_steps": round(float(steps.mean()), 4),
        "p95": round(float(torch.quantile(steps, 0.95)), 4),
        "work_pct": round(100.0 * float(steps.mean()) / L, 4),
        "early_exit_ratio": round(float((steps < L).float().mean() * 100), 4),
    }


def eval_policy(pol, tr, L):
    exits, _ = simulate_exit_fast(pol, tr["conf"], tr["margin"],
                                  tr["pred"], L)
    return _metrics_from_exits(exits, tr, L)


def search_family(valid, test, L, family, policies):
    vm = [(eval_policy(p, valid, L), p) for p in policies]
    feas = [(m, p) for m, p in vm if m["delta"] <= EPS + 1e-9]
    if feas:
        mv, pol = min(feas, key=lambda z: (z[0]["mean_steps"], z[0]["p95"]))
        feasible = True
    else:
        mv, pol = min(vm, key=lambda z: (z[0]["delta"], z[0]["mean_steps"]))
        feasible = False
    mt = eval_policy(pol, test, L)
    return {
        "family": family,
        "feasible": feasible,
        "params": pol.state_dict(),
        "valid": mv,
        "test": mt,
    }


def _trunc_metrics(T, tr, L):
    exits = torch.full((tr["conf"].shape[0],), int(T), dtype=torch.long,
                       device=tr["conf"].device)
    return _metrics_from_exits(exits, tr, L)


def search_trunc(valid, test, L):
    rows = []
    for frac in FRACS:
        T = max(1, min(L, int(math.ceil(frac * L))))
        rows.append({"T": T, "frac": frac,
                     "valid": _trunc_metrics(T, valid, L),
                     "test": _trunc_metrics(T, test, L)})
    feas = [r for r in rows if r["valid"]["delta"] <= EPS + 1e-9]
    if feas:
        best = min(feas, key=lambda r: r["T"])
        feasible = True
    else:
        best = min(rows, key=lambda r: (r["valid"]["delta"], r["T"]))
        feasible = False
    return {"T": best["T"], "frac": best["frac"], "feasible": feasible,
            "valid": best["valid"], "test": best["test"]}


def pixel_special(valid, test, L, grid):
    if grid == "frac1pct":
        grid_t = sorted({max(1, min(L, int(math.ceil(f * L)))) for f in FRACS})
    else:
        grid_t = list(range(1, L + 1))
    va = valid["correct"].float().mean(dim=0) * 100.0
    best_t, best_acc = 1, -1.0
    for t in grid_t:
        a = float(va[t - 1])
        if a > best_acc + 1e-12:
            best_acc, best_t = a, t
    full_v = float(valid["correct"][:, -1].float().mean() * 100)
    full_t = float(test["correct"][:, -1].float().mean() * 100)
    test_acc = float(test["correct"][:, best_t - 1].float().mean() * 100)
    return {
        "T_star": int(best_t),
        "frac": round(best_t / L, 4),
        "grid": grid,
        "full_valid": round(full_v, 4),
        "full_test": round(full_t, 4),
        "valid_acc_at_Tstar": round(best_acc, 4),
        "test_acc_at_Tstar": round(test_acc, 4),
        "delta": round(full_t - test_acc, 4),
        "work_pct": round(100.0 * best_t / L, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/datasets/NetMamba")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--trace-batch-size", type=int, default=64)
    ap.add_argument("--out", default="/root/tq_probe/b6_true_calib.json")
    ap.add_argument("--trace-dir", default="/root/tq_probe/b6_true_traces")
    args = ap.parse_args()
    os.makedirs(args.trace_dir, exist_ok=True)
    res = {"eps": EPS, "chunk_size": args.chunk_size, "main": [],
           "pixel_special": []}

    structures = ["packet", "compressed"]
    for ds in ("CIC", "AND"):
        for structure in structures:
            exp = EXPS[(ds, structure)]
            cfg = load_experiment_config(exp)
            for kind in ("PTQ", "QAT"):
                tag = f"{ds}-{structure}-{kind}-w4a6"
                print(f"[trace] {tag}", flush=True)
                model, _ = build_model(ds, structure, kind, args.device,
                                       args.data_dir)
                be = ChunkedRecurrenceBackend(
                    model, mode="int8", chunk_size=args.chunk_size)
                loaders = {
                    split: make_loader(
                        cfg, split=split, data_dir=args.data_dir,
                        batch_size=args.trace_batch_size, num_workers=4,
                        max_samples=None, seed=0)
                    for split in ("valid", "test")
                }
                traces = {s: collect_true_traces(be, loaders[s], args.device,
                                                  chunk=args.chunk_size)
                          for s in ("valid", "test")}
                for s in ("valid", "test"):
                    d = traces[s]
                    torch.save(d, os.path.join(args.trace_dir,
                                               f"{tag}_{s}.pt"))
                traces = {s: {k: v.to(args.device) for k, v in d.items()}
                          for s, d in traces.items()}
                L = int(traces["valid"]["conf"].shape[1])
                grids = family_grids()
                fam_rows = []
                for fam, pols in grids.items():
                    row = search_family(traces["valid"], traces["test"],
                                        L, fam, pols)
                    fam_rows.append(row)
                    print(f"[family] {tag} {fam} feasible={row['feasible']} "
                          f"testΔ={row['test']['delta']} steps={row['test']['mean_steps']}",
                          flush=True)
                trunc = search_trunc(traces["valid"], traces["test"], L)
                print(f"[trunc] {tag} T={trunc['T']} feasible={trunc['feasible']} "
                      f"testΔ={trunc['test']['delta']}", flush=True)
                res["main"].append({
                    "dataset": ds, "structure": structure,
                    "quant": f"{kind}-w4a6", "kind": kind,
                    "tag": tag, "exp": exp, "L": L,
                    "full_valid": round(float(traces["valid"]["correct"][:, -1].float().mean() * 100), 4),
                    "full_test": round(float(traces["test"]["correct"][:, -1].float().mean() * 100), 4),
                    "families": {r["family"]: r for r in fam_rows},
                    "trunc": trunc,
                })
                del model, be, traces, loaders
                torch.cuda.empty_cache()

    # pixel quant special fixed truncation
    for ds in ("CIC", "AND"):
        exp = EXPS[(ds, "pixel")]
        cfg = load_experiment_config(exp)
        for kind in ("PTQ", "QAT"):
            tag = f"{ds}-pixel-{kind}-w4a6-true"
            print(f"[trace-pixel] {tag}", flush=True)
            model, _ = build_model(ds, "pixel", kind, args.device,
                                   args.data_dir)
            be = ChunkedRecurrenceBackend(model, mode="int8",
                                          chunk_size=args.chunk_size)
            loaders = {
                split: make_loader(
                    cfg, split=split, data_dir=args.data_dir,
                    batch_size=args.trace_batch_size, num_workers=4,
                    max_samples=None, seed=0)
                for split in ("valid", "test")
            }
            traces = {s: collect_true_traces(be, loaders[s], args.device,
                                              chunk=args.chunk_size)
                      for s in ("valid", "test")}
            for s in ("valid", "test"):
                torch.save(traces[s], os.path.join(
                    args.trace_dir, f"{tag}_{s}.pt"))
            traces = {s: {k: v.to(args.device) for k, v in d.items()}
                      for s, d in traces.items()}
            L = int(traces["valid"]["conf"].shape[1])
            grid = "frac1pct" if kind == "PTQ" else "all"
            sp = pixel_special(traces["valid"], traces["test"], L, grid)
            print(f"[pixel-special] {tag} T*={sp['T_star']} testΔ={sp['delta']}",
                  flush=True)
            res["pixel_special"].append({
                "dataset": ds, "structure": "pixel",
                "quant": f"{kind}-w4a6", "kind": kind,
                "tag": tag, "exp": exp, "L": L,
                "special": sp,
            })
            del model, be, traces, loaders
            torch.cuda.empty_cache()

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {args.out}")


if __name__ == "__main__":
    main()
