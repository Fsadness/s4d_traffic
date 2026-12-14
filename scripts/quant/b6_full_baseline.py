#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""B6：full（no_early_exit，跑满 L）bucket-chunk 时延基线。

与早退/固定截断同一运行时：FP = FP-fast 的 `family=none` 满 L；
quant = quant-fake/true 的 `family=none` 满 L。时延取 3 次重复中位数。
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

import b6_all_eval as B  # noqa: E402
from fast_exit.bucket import FastBucketExitModel  # noqa: E402
from fast_exit.convert import convert_fast_model  # noqa: E402
from quant.int_backend import (  # noqa: E402
    ChunkedRecurrenceBackend, ChunkGraphEarlyExit,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/datasets/NetMamba")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--batch-sizes", default="1,8,32")
    ap.add_argument("--packet-latency-samples", type=int, default=256)
    ap.add_argument("--pixel-latency-samples", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="/root/tq_probe/b6_full_baseline.json")
    args = ap.parse_args()
    device = args.device
    chunk = args.chunk_size
    bs = [int(x) for x in args.batch_sizes.split(",")]
    cache, cfgc = {}, {}
    rows = []

    def cfg(ds, st):
        k = (ds, st)
        if k not in cfgc:
            cfgc[k] = B.load_experiment_config(B.EXPS[k])
        return cfgc[k]

    def lat(ds, st, batch):
        k = (ds, st, batch)
        if k not in cache:
            n = args.pixel_latency_samples if st == "pixel" else args.packet_latency_samples
            xs, _ = B._load_batches(cfg(ds, st), "test", args.data_dir, batch, n)
            cache[k] = [x.to(device) for x in xs]
        return cache[k]

    fp_payloads = {}
    qmodels = {}
    # FP: 3 reps x 2 datasets
    for ds in ("CIC", "AND"):
        for st in ("pixel", "packet", "compressed"):
            key = (ds, st)
            out = f"/root/tq_probe/b6_fp_payloads/{ds}_{st}.pth"
            os.makedirs(os.path.dirname(out), exist_ok=True)
            if not os.path.isfile(out):
                convert_fast_model(B.EXPS[key], out, backend="pytorch",
                                   device=device)
            if key not in fp_payloads:
                fp_payloads[key] = torch.load(out, map_location="cpu")
            p = dict(fp_payloads[key])
            p["exit_policy"] = {"family": "none", "params": {}}
            eng = FastBucketExitModel(p, device=device,
                                      buckets=(1, 2, 4, 8, 16, 32),
                                      chunk_size=chunk)
            lats = {}
            for batch in bs:
                lats[str(batch)] = round(B._measure_fp(
                    eng, lat(ds, st, batch), repeats=args.repeats), 4)
            row = {"scenario": "FP", "dataset": ds, "structure": st,
                   "L": int(cache[(ds, st, 1)][0].shape[1]),
                   "latency_ms_per_sample": lats}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    # quant: main (packet/compressed) + pixel special; fake/true; PTQ/QAT
    specs = []
    for ds in ("CIC", "AND"):
        for st in ("packet", "compressed"):
            for kind in ("PTQ", "QAT"):
                for prec in ("fake", "true"):
                    specs.append((ds, st, kind, prec))
        for kind in ("PTQ", "QAT"):
            for prec in ("fake", "true"):
                specs.append((ds, "pixel", kind, prec))
    for ds, st, kind, prec in specs:
        key = (ds, st, kind)
        if key not in qmodels:
            qmodels[key] = B.build_quant(ds, st, kind, device, args.data_dir)
        model = qmodels[key]
        mode = "int8" if prec == "true" else "fp32_fake"
        be = ChunkedRecurrenceBackend(model, mode=mode, chunk_size=chunk)
        eng = ChunkGraphEarlyExit(be, buckets=(1, 2, 4, 8, 16, 32),
                                  warmup=2, gate_len=0)
        lats = {}
        for batch in bs:
            lats[str(batch)] = round(B._measure_quant(
                eng, lat(ds, st, batch), "none", {}, chunk,
                repeats=args.repeats), 4)
        row = {"scenario": f"{kind}-w4a6-{prec}", "dataset": ds,
               "structure": st,
               "L": int(cache[(ds, st, 1)][0].shape[1]),
               "latency_ms_per_sample": lats}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"eps": 0.5, "chunk_size": chunk,
                   "latency_samples": {
                       "pixel": args.pixel_latency_samples,
                       "packet": args.packet_latency_samples,
                       "compressed": args.packet_latency_samples},
                   "repeats": args.repeats, "rows": rows}, f,
                  indent=2, ensure_ascii=False)
    print(f"[Saved] {args.out}")


if __name__ == "__main__":
    main()
