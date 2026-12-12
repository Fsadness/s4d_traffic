"""`scripts/early_exit.py` 的实现：calibrate / show / evaluate / infer / export。"""

import argparse
import json
import os

import numpy as np
import torch

from datasets.dataloader import build_loaders
from early_exit.bundle import export_single_file, load_manifest, read_policy_doc, verify_bundle
from early_exit.calibrate import calibrate
from early_exit.config import FAMILY_CHOICES, ExitSpec
from early_exit.runtime import load_exit_model
from early_exit.search import NoFeasiblePolicyError


def _print_summary(res):
    m = res.metrics
    print("=" * 64)
    print(f"bundle        : {res.bundle_path}")
    if res.single_file_path:
        print(f"single file   : {res.single_file_path}")
    print(f"family        : {res.search_result.family}")
    print(f"policy        : {res.policy.describe()}")
    print(f"feasible      : {res.feasible}")
    print(f"full acc      : {m['full_acc']:.3f}%")
    print(f"exit acc      : {m['acc']:.3f}%")
    print(f"delta acc     : {m['delta_acc']:.3f} pt")
    print(f"mean steps    : {m['mean_steps']:.1f} / {m['L']} "
          f"({m['work_pct']:.1f}% work)")
    print(f"p95 steps     : {m['p95_steps']:.1f}")
    print(f"candidates    : {len(res.candidates)}")
    print("=" * 64)
    if not res.feasible:
        print("[warn] no policy satisfies the budget; bundle uses family='none' "
              "(full length).")


def cmd_calibrate(args):
    spec = ExitSpec(
        epsilon=args.epsilon,
        family=args.family,
        objective=args.objective,
        tail_ratio=args.tail_ratio,
        calibration_split=args.split,
        max_samples=(args.max_samples or None),
        allow_fallback=not args.no_fallback,
        refine=not args.no_refine,
        quick=args.quick,
    )
    try:
        res = calibrate(
            exp_dir=args.exp_dir,
            spec=spec,
            out_dir=args.out,
            device=args.device,
            cache_dir=args.cache_dir,
            refresh_cache=args.refresh_cache,
            fast_prefix=args.fast_prefix,
            batch_size=args.batch_size,
            overwrite=args.overwrite,
            single_file=args.single_file,
        )
    except NoFeasiblePolicyError as exc:
        print(f"[error] {exc}")
        return 1
    _print_summary(res)
    return 0 if res.feasible else 2


def cmd_show(args):
    path = os.path.abspath(args.bundle)
    if os.path.isdir(path):
        manifest = load_manifest(path)
        verify_bundle(path, manifest)
        with open(os.path.join(path, "exit_policy.json"), "r", encoding="utf-8") as f:
            policy = json.load(f)
        with open(os.path.join(path, "calibration.json"), "r", encoding="utf-8") as f:
            calib = json.load(f)
        if args.json:
            print(json.dumps(dict(manifest=manifest, policy=policy, calibration=calib),
                             indent=2, ensure_ascii=False))
        else:
            print(f"bundle      : {path}")
            print(f"created     : {manifest.get('created_at')}")
            print(f"git         : {manifest.get('git_commit')}")
            print(f"family      : {policy.get('family')}")
            print(f"params      : {json.dumps(policy.get('params'), ensure_ascii=False)}")
            print(f"epsilon     : {policy.get('epsilon')} {policy.get('epsilon_unit')}")
            print(f"feasible    : {policy.get('feasible')}")
            m = policy.get("valid_metrics", {})
            print(f"valid       : Δacc={m.get('delta_acc'):.3f} pt, "
                  f"mean={m.get('mean_steps'):.1f}, p95={m.get('p95_steps'):.1f}, "
                  f"work={m.get('work_pct'):.1f}%")
            print(f"candidates  : {calib.get('n_candidates')}")
        return 0

    info = read_policy_doc(path, verify=False)
    policy = info["policy_doc"]
    if args.json:
        print(json.dumps(policy, indent=2, ensure_ascii=False))
    else:
        print(f"single file : {path}")
        print(f"family      : {policy.get('family')}")
        print(f"params      : {json.dumps(policy.get('params'), ensure_ascii=False)}")
        print(f"epsilon     : {policy.get('epsilon')} {policy.get('epsilon_unit')}")
        print(f"feasible    : {policy.get('feasible')}")
    return 0


def _config_namespace(cfg_dict):
    import argparse as _argparse
    cfg = _argparse.Namespace(**cfg_dict)
    if not getattr(cfg, "tokenizer", None):
        cfg.tokenizer = "pixel"
    if not hasattr(cfg, "mode"):
        cfg.mode = "finetune"
    return cfg


def cmd_evaluate(args):
    model = load_exit_model(args.bundle, device=args.device)
    cfg = _config_namespace(model.meta["config"])
    cfg.mode = "finetune"
    cfg.batch_size = args.batch_size
    cfg.num_workers = args.num_workers
    bundle = os.path.abspath(args.bundle)
    out_dir = args.out or (os.path.join(bundle, "evaluation")
                           if os.path.isdir(bundle) else "early_exit_eval")
    bundle_data = build_loaders(
        cfg, splits=(args.split,), max_samples=(args.max_samples or None)
    )
    payload = model.evaluate(
        bundle_data[args.split], split=args.split,
        sync_every=args.sync_every, out_dir=out_dir,
    )
    s = payload["streaming"]
    print("=" * 64)
    print(f"split       : {args.split}")
    print(f"policy      : {s['policy']}")
    print(f"full acc    : {s['full_acc']:.3f}%")
    print(f"exit acc    : {s['exit_acc']:.3f}%")
    print(f"delta acc   : {s['delta_acc']:.3f} pt")
    print(f"mean steps  : {s['avg_steps']:.1f} / {s['total_steps']} "
          f"({s['work_pct']:.1f}% work)")
    print(f"p95 steps   : {s['p95_steps']:.1f}")
    print(f"latency     : {s['latency_ms_per_sample']:.3f} ms/sample")
    print(f"saved       : {out_dir}")
    print("=" * 64)
    return 0


def _load_input(path):
    if path.endswith(".npz"):
        d = np.load(path)
        for key in ("x", "inputs", "arr_0"):
            if key in d:
                return d[key]
        raise ValueError(f"npz has no x/inputs: {list(d.keys())}")
    if path.endswith((".npy",)):
        return np.load(path)
    if path.endswith((".pt", ".pth")):
        obj = torch.load(path, map_location="cpu")
        if isinstance(obj, dict):
            for key in ("x", "inputs", "logits"):
                if key in obj:
                    return obj[key]
        return obj
    raise ValueError("input must be .npy, .npz, .pt or .pth")


def cmd_infer(args):
    model = load_exit_model(args.bundle, device=args.device)
    x = _load_input(args.input)
    logits, info = model.predict(x, mode=args.mode, sync_every=args.sync_every)
    probs = torch.softmax(logits, dim=-1)
    steps = (info["stop_step"] + 1).cpu().numpy() if info else None
    payload = dict(
        logits=logits.cpu().numpy(),
        probs=probs.cpu().numpy(),
        pred=probs.argmax(dim=-1).cpu().numpy(),
        steps=steps,
        policy=model.policy.describe(),
    )
    if args.out:
        np.savez(args.out, **{k: v for k, v in payload.items() if v is not None})
        print(f"[saved] {args.out}")
    print(f"policy={payload['policy']} steps={None if steps is None else steps.tolist()}")
    return 0


def cmd_export(args):
    out = export_single_file(args.bundle, args.out)
    print(f"[saved] {out}")
    return 0


def build_parser():
    p = argparse.ArgumentParser(
        prog="early_exit",
        description="Early-exit calibration, bundling, and inference.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="calibrate on valid and write a bundle")
    c.add_argument("--exp-dir", required=True)
    c.add_argument("--epsilon", type=float, required=True,
                   help="allowed accuracy loss in percentage points")
    c.add_argument("--family", required=True, choices=FAMILY_CHOICES,
                   help="early-exit family; 'auto' searches all")
    c.add_argument("--out", required=True, help="bundle output directory")
    c.add_argument("--objective", choices=["mean_steps", "p95_steps"],
                   default="mean_steps")
    c.add_argument("--tail-ratio", type=float, default=None,
                   help="optional constraint p95_steps <= ratio * L")
    c.add_argument("--split", choices=["valid", "test"], default="valid")
    c.add_argument("--max-samples", type=int, default=0)
    c.add_argument("--device", default=None)
    c.add_argument("--cache-dir", default=None)
    c.add_argument("--batch-size", type=int, default=64)
    c.add_argument("--quick", action="store_true", help="reduced search grid")
    c.add_argument("--no-refine", action="store_true")
    c.add_argument("--no-fallback", action="store_true",
                   help="raise instead of falling back to none")
    c.add_argument("--single-file", action="store_true",
                   help="also export <out>.pth")
    c.add_argument("--refresh-cache", action="store_true")
    c.add_argument("--fast-prefix", action="store_true",
                   help="approximate trace (faster, ~1e-3 logit difference)")
    c.add_argument("--overwrite", action="store_true")
    c.set_defaults(func=cmd_calibrate)

    s = sub.add_parser("show", help="show bundle policy/metrics")
    s.add_argument("--bundle", required=True)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_show)

    e = sub.add_parser("evaluate", help="evaluate a frozen bundle on a split")
    e.add_argument("--bundle", required=True)
    e.add_argument("--split", choices=["valid", "test"], default="test")
    e.add_argument("--max-samples", type=int, default=0)
    e.add_argument("--batch-size", type=int, default=64)
    e.add_argument("--num-workers", type=int, default=0)
    e.add_argument("--sync-every", type=int, default=8)
    e.add_argument("--out", default=None)
    e.add_argument("--device", default=None)
    e.set_defaults(func=cmd_evaluate)

    i = sub.add_parser("infer", help="run one batch from .npy/.npz/.pt")
    i.add_argument("--bundle", required=True)
    i.add_argument("--input", required=True)
    i.add_argument("--out", default=None)
    i.add_argument("--mode", choices=["ragged", "dense"], default="ragged")
    i.add_argument("--sync-every", type=int, default=8)
    i.add_argument("--device", default=None)
    i.set_defaults(func=cmd_infer)

    x = sub.add_parser("export", help="export a bundle to a single .pth")
    x.add_argument("--bundle", required=True)
    x.add_argument("--out", default=None)
    x.set_defaults(func=cmd_export)
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
