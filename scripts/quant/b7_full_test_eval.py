#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""B7：全量 test、batch=1/8/32，no_early_exit / conf-static 的
正确率、平均退出步数、平均单样本时延。

覆盖 CIC + Android × {packet, compressed}：
  FP（FP-fast CUDA Graph）、PTQ-W4A6、PTQ-INT8、QAT-W4A6 × {fake, true}。

时延为每次全量 pass 的 mean（逐 batch 同步计时；不计结果收集），
多次重复取中位数（默认 3 次）；正确率/步数取第 1 次全量 pass。
另输出 noearly 下 fake/FP、true/FP、true/fake 时延比。
"""

import argparse
import csv
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

import b6_all_eval as B  # noqa: E402
from fast_exit.bucket import FastBucketExitModel  # noqa: E402
from fast_exit.convert import convert_fast_model  # noqa: E402
from policies.chunk_exit import gate_len_for  # noqa: E402
from quant.data import load_experiment_config, make_loader  # noqa: E402
from quant.int_backend import (  # noqa: E402
    ChunkedRecurrenceBackend, ChunkGraphEarlyExit,
)

VARIANTS = [
    ("FP", "fp", None, None),
    ("PTQ-W4A6-fake", "quant", "PTQ", "fake"),
    ("PTQ-W4A6-true", "quant", "PTQ", "true"),
    ("PTQ-INT8-fake", "quant", "PTQ-int8", "fake"),
    ("PTQ-INT8-true", "quant", "PTQ-int8", "true"),
    ("QAT-W4A6-fake", "quant", "QAT", "fake"),
    ("QAT-W4A6-true", "quant", "QAT", "true"),
]
STRUCTURES = ("packet", "compressed")
DATASETS = ("CIC", "AND")
POLICIES = ("none", "conf-static")


def load_old_fake_conf(grid_path):
    out = {}
    for r in csv.DictReader(open(grid_path, encoding="utf-8-sig")):
        if float(r["eps"]) != 0.5 or r["quant"] != "PTQ-int8":
            continue
        if r["strategy"] != "conf-static":
            continue
        ds = "CIC" if r["dataset"] == "CICIoT2022" else "AND"
        out[(ds, r["structure"])] = json.loads(r["params"])
    return out


def load_ptq8_true_conf(path):
    doc = json.load(open(path, encoding="utf-8"))
    return {(r["dataset"], r["structure"]): r["params"] for r in doc["rows"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="/root/tq_probe/b6_calibration_b32.json")
    ap.add_argument("--ptq8-true-conf",
                    default="/root/tq_probe/b7_ptq_int8_true_conf.json")
    ap.add_argument("--old-fake-grid",
                    default="/root/autodl-tmp/quant_exit_matrix_v2/exit_grid.csv")
    ap.add_argument("--data-dir", default="/root/autodl-tmp/datasets/NetMamba")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--batch-sizes", default="1,8,32")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="/root/tq_probe/b7_full_test.json")
    args = ap.parse_args()
    device = args.device
    chunk = args.chunk_size
    bs = [int(x) for x in args.batch_sizes.split(",")]
    cal = json.load(open(args.calib, encoding="utf-8"))
    fake_conf = load_old_fake_conf(args.old_fake_grid)
    ptq8_true = load_ptq8_true_conf(args.ptq8_true_conf)
    max_samples = args.max_samples if args.max_samples > 0 else None
    rows = []
    cfg_cache, data_cache, payload_cache, qmodels = {}, {}, {}, {}

    def cfg(ds, st):
        k = (ds, st)
        if k not in cfg_cache:
            cfg_cache[k] = load_experiment_config(B.EXPS[k])
        return cfg_cache[k]

    def full_batches(ds, st, batch):
        k = (ds, st, batch)
        if k not in data_cache:
            xs, ys = [], []
            loader = make_loader(cfg(ds, st), split="test", data_dir=args.data_dir,
                                 batch_size=batch, num_workers=0,
                                 max_samples=max_samples, seed=0)
            for x, y in loader:
                xs.append(x.to(device))
                ys.append(y.to(device))
            data_cache[k] = (list(zip(xs, ys)), torch.cat(ys))
        return data_cache[k]

    def fp_payload(ds, st):
        k = (ds, st)
        if k not in payload_cache:
            out = f"/root/tq_probe/b6_fp_payloads/{ds}_{st}.pth"
            os.makedirs(os.path.dirname(out), exist_ok=True)
            if not os.path.isfile(out):
                convert_fast_model(B.EXPS[k], out, backend="pytorch",
                                   device=device)
            payload_cache[k] = torch.load(out, map_location="cpu")
        return payload_cache[k]

    def qmodel(ds, st, kind):
        k = (ds, st, kind)
        if k not in qmodels:
            qmodels[k] = B.build_quant(ds, st, kind, device, args.data_dir)
        return qmodels[k]

    def conf_params(ds, st, variant):
        if variant == "FP":
            return cal["FP"][ds][st]["families"]["conf-static"]["params"]
        if variant.endswith("-fake"):
            if variant == "PTQ-INT8-fake":
                return fake_conf[(ds, st)]
            key = ("PTQ-w4a6-fake" if variant.startswith("PTQ-W4A6")
                   else "QAT-w4a6-fake")
            return cal["quant_fake"][key][ds][st]["families"]["conf-static"]["params"]
        if variant == "PTQ-INT8-true":
            return ptq8_true[(ds, st)]
        key = ("PTQ-w4a6-true" if variant.startswith("PTQ-W4A6")
               else "QAT-w4a6-true")
        return cal["quant_true"][key][ds][st]["families"]["conf-static"]["params"]

    def run_engine(call, batches, ys):
        n = int(ys.numel())
        call(batches[0][0])
        torch.cuda.synchronize()
        times, acc, mean_steps = [], None, None
        for rep in range(args.repeats):
            total = 0.0
            ps, ss = [], []
            for x, y in batches:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                final, steps = call(x)
                torch.cuda.synchronize()
                total += time.perf_counter() - t0
                if rep == 0:
                    ps.append(final.argmax(dim=-1))
                    ss.append(steps)
            times.append(total * 1000.0 / n)
            if rep == 0:
                pred = torch.cat(ps)
                st = torch.cat(ss).float()
                acc = float(pred.eq(ys).float().mean() * 100)
                mean_steps = float(st.mean())
        return {
            "n": n,
            "acc": round(acc, 4),
            "mean_steps": round(mean_steps, 4),
            "latency_ms_per_sample": round(statistics.median(times), 4),
            "repeat_ms_per_sample": [round(t, 4) for t in times],
        }

    for variant, kind, qkind, precision in VARIANTS:
        for st in STRUCTURES:
            for ds in DATASETS:
                tag = f"{variant}-{ds}-{st}"
                if args.only and args.only not in tag:
                    continue
                print(f"[variant] {tag}", flush=True)
                if kind == "fp":
                    payload = fp_payload(ds, st)
                    for policy in POLICIES:
                        fam = "none" if policy == "none" else "conf-static"
                        params = {} if policy == "none" else conf_params(ds, st, variant)
                        p = dict(payload)
                        p["exit_policy"] = {"family": fam, "params": params}
                        eng = FastBucketExitModel(
                            p, device=device, buckets=(1, 2, 4, 8, 16, 32),
                            chunk_size=chunk)

                        def call_fp(x, eng=eng):
                            final, info = eng.predict(x)
                            return final, info["steps"]

                        for batch in bs:
                            batches, ys = full_batches(ds, st, batch)
                            r = run_engine(call_fp, batches, ys)
                            row = {"dataset": ds, "structure": st,
                                   "variant": variant, "backend": "FP-fast",
                                   "policy": policy, "batch": batch,
                                   "params": params, **r}
                            rows.append(row)
                            print(json.dumps({k: row[k] for k in
                                              ("variant", "dataset", "structure",
                                               "policy", "batch", "acc",
                                               "mean_steps",
                                               "latency_ms_per_sample")},
                                             ensure_ascii=False), flush=True)
                else:
                    model = qmodel(ds, st, qkind)
                    mode = "int8" if precision == "true" else "fp32_fake"
                    for policy in POLICIES:
                        fam = "none" if policy == "none" else "conf-static"
                        params = {} if policy == "none" else conf_params(ds, st, variant)
                        be = ChunkedRecurrenceBackend(
                            model, mode=mode, chunk_size=chunk)
                        L = 320 if st == "packet" else 146
                        gate = (gate_len_for(fam, params, L)
                                if fam != "none" else 0)
                        eng = ChunkGraphEarlyExit(
                            be, buckets=(1, 2, 4, 8, 16, 32), warmup=2,
                            gate_len=gate)

                        def call_q(x, eng=eng, fam=fam, params=params):
                            out = eng.forward_early(
                                x, family=fam, params=params,
                                chunk_size=chunk)
                            return out["final_logits"], out["steps"]

                        for batch in bs:
                            batches, ys = full_batches(ds, st, batch)
                            r = run_engine(call_q, batches, ys)
                            row = {"dataset": ds, "structure": st,
                                   "variant": variant,
                                   "backend": f"quant-{precision}",
                                   "policy": policy, "batch": batch,
                                   "params": params, **r}
                            rows.append(row)
                            print(json.dumps({k: row[k] for k in
                                              ("variant", "dataset", "structure",
                                               "policy", "batch", "acc",
                                               "mean_steps",
                                               "latency_ms_per_sample")},
                                             ensure_ascii=False), flush=True)
                torch.cuda.empty_cache()

    # noearly ratios: fake/FP, true/FP, true/fake
    noearly = {}
    for r in rows:
        if r["policy"] == "none":
            noearly[(r["dataset"], r["structure"], r["variant"], r["batch"])] = r
    ratios = []
    for st in STRUCTURES:
        for ds in DATASETS:
            for qtype, src in (("PTQ-W4A6", "PTQ-W4A6"), ("PTQ-INT8", "PTQ-INT8"),
                               ("QAT-W4A6", "QAT-W4A6")):
                for batch in bs:
                    fp = noearly.get((ds, st, "FP", batch))
                    fake = noearly.get((ds, st, f"{src}-fake", batch))
                    true = noearly.get((ds, st, f"{src}-true", batch))
                    if not (fp and fake and true):
                        continue
                    ratios.append({
                        "dataset": ds, "structure": st, "quant": qtype,
                        "batch": batch,
                        "fp_ms": fp["latency_ms_per_sample"],
                        "fake_ms": fake["latency_ms_per_sample"],
                        "true_ms": true["latency_ms_per_sample"],
                        "fake_over_fp": round(fake["latency_ms_per_sample"] / fp["latency_ms_per_sample"], 4),
                        "true_over_fp": round(true["latency_ms_per_sample"] / fp["latency_ms_per_sample"], 4),
                        "true_over_fake": round(true["latency_ms_per_sample"] / fake["latency_ms_per_sample"], 4),
                    })
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"chunk_size": chunk, "repeats": args.repeats,
                   "max_samples": max_samples, "rows": rows,
                   "ratios": ratios}, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {args.out}")


if __name__ == "__main__":
    main()
