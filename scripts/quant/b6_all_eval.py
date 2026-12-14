#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""B6：CIC/Android × {pixel, packet, compressed} × 5 场景 ×
5 类自适应 + 固定截断的 bucket-chunk 评估。

- FP、quant-fake：复用旧标定（FP: strategy_grid；fake: quant_exit_matrix_v2）；
- quant-true：使用 b6_true_calib.json 的重标定结果；
- 5 类自适应全部使用预热门控 prefix graph；
- 固定截断：截断输入到 T 后走 `family="none"` 的 no_early bucket chunk，
  test 全量验证与固定截断指标兼容；
- 时延：test 子集（pixel 256、packet/compressed 512）测 B=1/8/32；
- 精度/步数：test 全量（自适应在 B=32 上跑运行时；同时给旧/新标定指标）；
- quant pixel：主矩阵排除，只做特殊固定截断（T*）适配。
"""

import argparse
import json
import math
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

from fast_exit.bucket import FastBucketExitModel  # noqa: E402
from fast_exit.convert import convert_fast_model  # noqa: E402
from fast_exit.quant_convert import build_quant_source_model  # noqa: E402
from policies.chunk_exit import gate_len_for  # noqa: E402
from quant.data import load_experiment_config, make_loader  # noqa: E402
from quant.int_backend import (  # noqa: E402
    ChunkedRecurrenceBackend, ChunkGraphEarlyExit,
)
from quant.model import load_quant_checkpoint  # noqa: E402

torch.multiprocessing.set_sharing_strategy("file_system")

EPS = 0.5
FAMILIES = ("conf-static", "margin-static", "combo-static",
            "conf-annealed", "conf-3stage")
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


def _loader(cfg, split, data_dir, B, max_samples):
    return make_loader(cfg, split=split, data_dir=data_dir, batch_size=B,
                       num_workers=0, max_samples=max_samples, seed=0)


def _load_batches(cfg, split, data_dir, B, max_samples):
    xs, ys = [], []
    for x, y in _loader(cfg, split, data_dir, B, max_samples):
        xs.append(x)
        ys.append(y)
    return xs, (torch.cat(ys) if ys else None)


def build_quant(ds, structure, kind, device, data_dir):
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
    return m


@torch.no_grad()
def _measure_quant(engine, xs, family, params, chunk, trunc_T=None,
                   repeats=3):
    def run(x):
        if trunc_T is not None:
            x = x[:, :trunc_T].contiguous()
        return engine.forward_early(x, family=family, params=params,
                                    chunk_size=chunk)

    run(xs[0])
    torch.cuda.synchronize()
    n = sum(x.shape[0] for x in xs)
    ts = []
    for _ in range(int(repeats)):
        t0 = time.perf_counter()
        for x in xs:
            run(x)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0 / max(n, 1))
    return statistics.median(ts)


@torch.no_grad()
def _full_quant(engine, batches, family, params, chunk, trunc_T=None):
    ps, ss = [], []
    t0 = time.perf_counter()
    for x in batches:
        if trunc_T is not None:
            x = x[:, :trunc_T].contiguous()
        out = engine.forward_early(x, family=family, params=params,
                                   chunk_size=chunk)
        ps.append(out["final_logits"].argmax(-1).cpu())
        ss.append(out["steps"].cpu())
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return ps, ss, dt


@torch.no_grad()
def _measure_fp(engine, xs, trunc_T=None, repeats=3):
    def run(x):
        if trunc_T is not None:
            x = x[:, :trunc_T].contiguous()
        return engine.predict(x)

    run(xs[0])
    torch.cuda.synchronize()
    n = sum(x.shape[0] for x in xs)
    ts = []
    for _ in range(int(repeats)):
        t0 = time.perf_counter()
        for x in xs:
            run(x)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0 / max(n, 1))
    return statistics.median(ts)


@torch.no_grad()
def _full_fp(engine, batches, trunc_T=None):
    ps, ss = [], []
    t0 = time.perf_counter()
    for x in batches:
        if trunc_T is not None:
            x = x[:, :trunc_T].contiguous()
        final, info = engine.predict(x)
        ps.append(final.argmax(-1).cpu())
        ss.append(info["steps"].cpu())
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return ps, ss, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="/root/tq_probe/b6_calibration.json")
    ap.add_argument("--data-dir", default="/root/autodl-tmp/datasets/NetMamba")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--batch-sizes", default="1,8,32")
    ap.add_argument("--packet-latency-samples", type=int, default=256)
    ap.add_argument("--pixel-latency-samples", type=int, default=128)
    ap.add_argument("--full-eval", type=int, default=1)
    ap.add_argument("--full-eval-adaptive", type=int, default=0,
                    help="自适应策略是否也跑 test 全量运行时验证（默认否；标定指标已是全量）")
    ap.add_argument("--repeats", type=int, default=3,
                    help="时延重复次数；取中位数（与之前实验一致）")
    ap.add_argument("--only", default="",
                    help="只跑包含该子串的 scenario-dataset-structure（调试）")
    ap.add_argument("--pixel-only", action="store_true",
                    help="只跑 quant pixel 特殊固定截断（不跑主矩阵）")
    ap.add_argument("--out", default="/root/tq_probe/b6_runtime.json")
    args = ap.parse_args()
    cal = json.load(open(args.calib, encoding="utf-8"))
    device = args.device
    chunk = args.chunk_size
    bs = [int(b) for b in args.batch_sizes.split(",")]
    torch.manual_seed(0)

    cfg_cache, lat_cache, full_cache = {}, {}, {}
    fp_payload_cache, qmodel_cache = {}, {}

    def cfg(ds, structure):
        key = (ds, structure)
        if key not in cfg_cache:
            cfg_cache[key] = load_experiment_config(EXPS[key])
        return cfg_cache[key]

    def lat_batches(ds, structure, B):
        key = (ds, structure, B)
        if key not in lat_cache:
            n = (args.pixel_latency_samples if structure == "pixel"
                 else args.packet_latency_samples)
            xs, _ = _load_batches(cfg(ds, structure), "test",
                                  args.data_dir, B, n)
            lat_cache[key] = [x.to(device) for x in xs]
        return lat_cache[key]

    def full_batches(ds, structure):
        key = (ds, structure)
        if key not in full_cache:
            xs, ys = _load_batches(cfg(ds, structure), "test",
                                   args.data_dir, 32, None)
            full_cache[key] = ([x.to(device) for x in xs], ys)
        return full_cache[key]

    def fp_payload(ds, structure):
        key = (ds, structure)
        if key not in fp_payload_cache:
            out = f"/root/tq_probe/b6_fp_payloads/{ds}_{structure}.pth"
            os.makedirs(os.path.dirname(out), exist_ok=True)
            if not os.path.isfile(out):
                convert_fast_model(EXPS[key], out, backend="pytorch",
                                   device=device)
            fp_payload_cache[key] = torch.load(out, map_location="cpu")
        return fp_payload_cache[key]

    def qmodel(ds, structure, kind):
        key = (ds, structure, kind)
        if key not in qmodel_cache:
            qmodel_cache[key] = build_quant(ds, structure, kind, device,
                                            args.data_dir)
        return qmodel_cache[key]

    def quant_engine(model, mode, family, params, T=None):
        be = ChunkedRecurrenceBackend(model, mode=mode, chunk_size=chunk)
        gate = (gate_len_for(family, params, T if T is not None else L)
                if family != "none" else 0)
        return ChunkGraphEarlyExit(be, buckets=(1, 2, 4, 8, 16, 32),
                                   warmup=2, gate_len=gate)

    res = {"eps": EPS, "chunk_size": chunk,
           "latency_samples": {"pixel": args.pixel_latency_samples,
                               "packet": args.packet_latency_samples,
                               "compressed": args.packet_latency_samples},
           "rows": [], "pixel_special": []}
    fp_cal = cal["FP"]
    fake_cal = cal["quant_fake"]
    true_cal = cal["quant_true"]
    scenarios = [
        ("FP", "fp", None),
        ("PTQ-w4a6-fake", "quant", fake_cal["PTQ-w4a6-fake"]),
        ("PTQ-w4a6-true", "quant", true_cal["PTQ-w4a6-true"]),
        ("QAT-w4a6-fake", "quant", fake_cal["QAT-w4a6-fake"]),
        ("QAT-w4a6-true", "quant", true_cal["QAT-w4a6-true"]),
    ]
    if args.pixel_only:
        scenarios = []

    for sname, kind, sc_cal in scenarios:
        if kind == "fp":
            ds_structs = [(ds, st) for ds in ("CIC", "AND")
                          for st in ("pixel", "packet", "compressed")]
        else:
            ds_structs = [(ds, st) for ds in ("CIC", "AND")
                          for st in ("packet", "compressed")]
        for ds, structure in ds_structs:
            if args.only and args.only not in f"{sname}-{ds}-{structure}":
                continue
            L = int(fp_cal[ds][structure]["L"] if kind == "fp"
                    else sc_cal[ds][structure]["L"])
            entry = fp_cal[ds][structure] if kind == "fp" else sc_cal[ds][structure]
            payload = fp_payload(ds, structure) if kind == "fp" else None
            qmodel_obj = (None if kind == "fp" else
                          qmodel(ds, structure, "PTQ" if sname.startswith("PTQ")
                                 else "QAT"))
            mode = ("int8" if sname.endswith("true") else "fp32_fake")
            for family in FAMILIES + ("trunc",):
                if family == "trunc":
                    tr = entry["trunc"]
                    T = int(tr["T"])
                    fam, params = "none", {}
                    expected = tr["test"]
                    l2 = T
                    gate = 0
                else:
                    T = None
                    fam = family
                    params = entry["families"][family]["params"]
                    expected = entry["families"][family]["test"]
                    l2 = L
                    gate = gate_len_for(fam, params, L)
                print(f"[run] {sname} {ds}-{structure} {family}", flush=True)
                if kind == "fp":
                    p = dict(payload)
                    p["exit_policy"] = {"family": fam, "params": params}
                    engine = FastBucketExitModel(
                        p, device=device, buckets=(1, 2, 4, 8, 16, 32),
                        chunk_size=chunk)
                    lat = {}
                    for B in bs:
                        xs = lat_batches(ds, structure, B)
                        lat[str(B)] = round(_measure_fp(
                            engine, xs, trunc_T=T,
                            repeats=args.repeats), 4)
                    full = None
                    if args.full_eval and (family == "trunc"
                                           or args.full_eval_adaptive):
                        batches, ys = full_batches(ds, structure)
                        ps, ss, _ = _full_fp(engine, batches, trunc_T=T)
                        pred = torch.cat(ps)
                        steps = torch.cat(ss)
                        full = {
                            "acc": round(float(pred.eq(ys).float().mean() * 100), 4),
                            "mean_steps": round(float(steps.float().mean()), 3),
                            "n": int(ys.numel()),
                        }
                else:
                    engine = quant_engine(qmodel_obj, mode, fam, params, T=T)
                    lat = {}
                    for B in bs:
                        xs = lat_batches(ds, structure, B)
                        lat[str(B)] = round(_measure_quant(
                            engine, xs, fam, params, chunk, trunc_T=T,
                            repeats=args.repeats), 4)
                    full = None
                    if args.full_eval and (family == "trunc"
                                           or args.full_eval_adaptive):
                        batches, ys = full_batches(ds, structure)
                        ps, ss, _ = _full_quant(
                            engine, batches, fam, params, chunk, trunc_T=T)
                        pred = torch.cat(ps)
                        steps = torch.cat(ss)
                        full = {
                            "acc": round(float(pred.eq(ys).float().mean() * 100), 4),
                            "mean_steps": round(float(steps.float().mean()), 3),
                            "n": int(ys.numel()),
                        }
                row = {
                    "scenario": sname, "dataset": ds, "structure": structure,
                    "policy": family, "family": fam, "params": params,
                    "T": T, "L": L, "gate_len": gate,
                    "expected": expected,
                    "latency_ms_per_sample": lat,
                    "runtime_full_test": full,
                }
                if full is not None:
                    row["runtime_full_test"]["delta_vs_expected_pp"] = round(
                        full["acc"] - expected["acc"], 4)
                if family == "trunc" and full is not None:
                    row["noearly_functional"] = bool(
                        abs(full["mean_steps"] - T) < 1e-6)
                    row["noearly_accuracy_delta_pp"] = round(
                        full["acc"] - expected["acc"], 4)
                    row["noearly_accuracy_close"] = bool(
                        abs(full["acc"] - expected["acc"]) <= 0.5)
                res["rows"].append(row)
                print(json.dumps({k: row[k] for k in
                                  ("scenario", "dataset", "structure",
                                   "policy", "T", "gate_len",
                                   "latency_ms_per_sample",
                                   "runtime_full_test")},
                                 ensure_ascii=False), flush=True)

    # ---- quant pixel special fixed truncation ----
    pix_fake = cal["pixel_special_fake"]
    pix_true = cal["pixel_special_true"]
    for kind in ("PTQ", "QAT"):
        for precision in ("fake", "true"):
            ck = f"{kind}-w4a6-{precision}"
            source = pix_fake if precision == "fake" else pix_true
            if ck not in source:
                continue
            for ds in ("CIC", "AND"):
                if args.only and args.only not in f"{ck}-{ds}-pixel":
                    continue
                if ds not in source[ck]:
                    continue
                sp = source[ck][ds]
                T = int(sp["T_star"])
                L = int(fp_cal[ds]["pixel"]["L"])
                print(f"[pixel-special] {ds} {ck} T*={T}", flush=True)
                model = qmodel(ds, "pixel", kind)
                mode = "int8" if precision == "true" else "fp32_fake"
                engine = quant_engine(model, mode, "none", {}, T=T)
                lat = {}
                for B in bs:
                    xs = lat_batches(ds, "pixel", B)
                    lat[str(B)] = round(_measure_quant(
                        engine, xs, "none", {}, chunk, trunc_T=T,
                        repeats=args.repeats), 4)
                full = None
                if args.full_eval:
                    batches, ys = full_batches(ds, "pixel")
                    ps, ss, _ = _full_quant(engine, batches, "none", {},
                                            chunk, trunc_T=T)
                    pred = torch.cat(ps)
                    steps = torch.cat(ss)
                    full = {
                        "acc": round(float(pred.eq(ys).float().mean() * 100), 4),
                        "mean_steps": round(float(steps.float().mean()), 3),
                        "n": int(ys.numel()),
                    }
                expected_acc = float(sp["test_acc_at_Tstar"])
                row = {
                    "scenario": f"{ck}", "dataset": ds, "structure": "pixel",
                    "policy": "trunc", "family": "none", "params": {},
                    "T": T, "L": L, "gate_len": 0,
                    "expected": {
                        "full_test": sp["full_test"],
                        "acc": expected_acc,
                        "delta": sp["delta"],
                        "work_pct": sp["work_pct"],
                        "T_star": T,
                    },
                    "latency_ms_per_sample": lat,
                    "runtime_full_test": full,
                }
                if full is not None:
                    row["noearly_functional"] = bool(
                        abs(full["mean_steps"] - T) < 1e-6)
                    row["noearly_accuracy_delta_pp"] = round(
                        full["acc"] - expected_acc, 4)
                    row["noearly_accuracy_close"] = bool(
                        abs(full["acc"] - expected_acc) <= 0.5)
                res["pixel_special"].append(row)
                print(json.dumps({k: row.get(k) for k in
                                  ("scenario", "dataset", "T",
                                   "latency_ms_per_sample",
                                   "runtime_full_test",
                                   "noearly_functional",
                                   "noearly_accuracy_delta_pp")},
                                 ensure_ascii=False), flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {args.out}")


if __name__ == "__main__":
    main()
