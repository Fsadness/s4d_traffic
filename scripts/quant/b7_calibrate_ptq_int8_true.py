#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""B7：PTQ-INT8 quant-true 的 conf-static 重新标定（B32 chunk traces）。

只标定用户本轮需要的 conf-static；valid 选 ε=0.5 下 mean steps 最小，test 一次。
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

from b6_calibrate_true import (  # noqa: E402
    EXPS, build_model, collect_true_traces, family_grids, search_family,
)
from quant.data import load_experiment_config, make_loader  # noqa: E402
from quant.int_backend import ChunkedRecurrenceBackend  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/datasets/NetMamba")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--trace-batch-size", type=int, default=32)
    ap.add_argument("--out", default="/root/tq_probe/b7_ptq_int8_true_conf.json")
    args = ap.parse_args()
    res = {"eps": 0.5, "chunk_size": args.chunk_size, "rows": []}
    pols = family_grids()["conf-static"]
    for ds in ("CIC", "AND"):
        for st in ("packet", "compressed"):
            tag = f"{ds}-{st}-PTQ-int8-true"
            print(f"[trace] {tag}", flush=True)
            model, _ = build_model(ds, st, "PTQ-int8", args.device,
                                   args.data_dir)
            be = ChunkedRecurrenceBackend(model, mode="int8",
                                          chunk_size=args.chunk_size)
            cfg = load_experiment_config(EXPS[(ds, st)])
            traces = {}
            for split in ("valid", "test"):
                loader = make_loader(
                    cfg, split=split, data_dir=args.data_dir,
                    batch_size=args.trace_batch_size, num_workers=4,
                    max_samples=None, seed=0)
                tr = collect_true_traces(be, loader, args.device,
                                         chunk=args.chunk_size)
                traces[split] = {k: v.to(args.device) for k, v in tr.items()}
            L = int(traces["valid"]["conf"].shape[1])
            row = search_family(traces["valid"], traces["test"], L,
                                "conf-static", pols)
            row.update({"dataset": ds, "structure": st, "L": L,
                        "full_valid": round(float(
                            traces["valid"]["correct"][:, -1].float().mean() * 100), 4),
                        "full_test": round(float(
                            traces["test"]["correct"][:, -1].float().mean() * 100), 4)})
            res["rows"].append(row)
            print(f"[conf-static] {tag} feasible={row['feasible']} "
                  f"testΔ={row['test']['delta']} steps={row['test']['mean_steps']} "
                  f"params={row['params']}", flush=True)
            del model, be, traces
            torch.cuda.empty_cache()
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {args.out}")


if __name__ == "__main__":
    main()
