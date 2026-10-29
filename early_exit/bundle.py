"""Bundle 的保存、加载、校验与单文件导出。

一个 bundle 是“权重 + 配置 + 策略 + 标定证据”的自包含目录；
单文件导出把同样的信息压进一个 `.pth`，但加载仍需要本仓库代码。
"""

import csv
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime

import torch
import yaml

from early_exit.traces import sha256_file

SCHEMA_VERSION = 1


class BundleError(RuntimeError):
    pass


class BundleIntegrityError(BundleError):
    pass


def _git_commit():
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _policy_doc(result, spec):
    return {
        "schema_version": SCHEMA_VERSION,
        "family": result.family,
        "params": result.params,
        "policy": result.policy.describe(),
        "epsilon": float(spec.epsilon),
        "epsilon_unit": spec.epsilon_unit,
        "objective": spec.objective,
        "tail_ratio": spec.tail_ratio,
        "feasible": bool(result.feasible),
        "valid_metrics": result.metrics,
    }


def _bundle_readme(name, result, spec):
    m = result.metrics
    return f"""# Early-exit bundle: {name}

由 `early_exit.calibrate` 自动生成。权重未修改，early exit 是推理期策略。

## 策略

- family: `{result.family}`
- params: `{json.dumps(result.params, ensure_ascii=False)}`
- epsilon: `{spec.epsilon}` pt
- feasible: `{result.feasible}`

## Valid 指标

- full acc: {m.get('full_acc', float('nan')):.3f}%
- exit acc: {m.get('acc', float('nan')):.3f}%
- Δacc: {m.get('delta_acc', float('nan')):.3f} pt
- mean steps: {m.get('mean_steps', float('nan')):.1f} / {m.get('L', '?')} ({m.get('work_pct', float('nan')):.1f}% work)
- p95 steps: {m.get('p95_steps', float('nan')):.1f}

## 使用

```python
from early_exit import load_exit_model

model = load_exit_model("{name}", device="cuda")
logits, info = model.predict(x)   # x: (B, L, d_input)
steps = info["stop_step"] + 1
```

或：

```bash
python scripts/early_exit.py evaluate --bundle {name} --split test
```

## 注意

- `best.pth` 保持训练产物文件名，`config.yaml` 是原配置副本。
- `manifest.json` 记录所有文件的 SHA256；加载默认校验。
- early exit 的延迟收益取决于实现：batch=1 通常有效，batch>1 可能因
  ragged batching 的 GPU 利用率下降而变慢；相对 conv 全段通常没有收益。
- 该 bundle 的 `exit_policy.json` 由 valid 标定；不要在 test 上再调参。
"""


def save_bundle(exp_dir, out_dir, result, trace_meta, spec, overwrite=False):
    """把一次标定的结果写成 bundle 目录，返回路径。"""
    exp_dir = os.path.abspath(exp_dir)
    out_dir = os.path.abspath(out_dir)
    manifest_path = os.path.join(out_dir, "manifest.json")
    if os.path.exists(out_dir) and os.listdir(out_dir) and not overwrite:
        raise BundleError(f"output directory is not empty: {out_dir} (use overwrite=True)")

    os.makedirs(out_dir, exist_ok=True)
    best_src = os.path.join(exp_dir, "best.pth")
    cfg_src = os.path.join(exp_dir, "config.yaml")
    for p in (best_src, cfg_src):
        if not os.path.isfile(p):
            raise BundleError(f"missing source file: {p}")

    shutil.copy2(best_src, os.path.join(out_dir, "best.pth"))
    shutil.copy2(cfg_src, os.path.join(out_dir, "config.yaml"))

    policy_doc = _policy_doc(result, spec)
    _write_json(os.path.join(out_dir, "exit_policy.json"), policy_doc)

    calibration = {
        "schema_version": SCHEMA_VERSION,
        "spec": spec.to_dict(),
        "trace": trace_meta,
        "search_mode": result.search_mode,
        "n_candidates": len(result.candidates),
        "baseline": result.baseline,
        "selected": {
            "family": result.family,
            "params": result.params,
            "metrics": result.metrics,
            "feasible": result.feasible,
        },
    }
    _write_json(os.path.join(out_dir, "calibration.json"), calibration)

    with open(os.path.join(out_dir, "calibration.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["family", "params", "delta_acc", "mean_steps",
                        "p95_steps", "work_pct", "feasible", "selected"],
        )
        w.writeheader()
        for r in result.candidates:
            w.writerow({
                "family": r["family"],
                "params": json.dumps(r["params"], ensure_ascii=False, sort_keys=True),
                "delta_acc": round(float(r["delta_acc"]), 6),
                "mean_steps": round(float(r["mean_steps"]), 4),
                "p95_steps": round(float(r["p95_steps"]), 4),
                "work_pct": round(float(r["work_pct"]), 4),
                "feasible": int(bool(r["feasible"])),
                "selected": int(bool(r.get("selected", False))),
            })

    name = os.path.basename(out_dir)
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(_bundle_readme(name, result, spec))

    files = {}
    for fn in ("best.pth", "config.yaml", "exit_policy.json",
               "calibration.json", "calibration.csv", "README.md"):
        p = os.path.join(out_dir, fn)
        files[fn] = {"sha256": sha256_file(p), "bytes": os.path.getsize(p)}

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "python": ".".join(str(x) for x in sys.version_info[:3]),
        "torch": torch.__version__,
        "source_exp_dir": exp_dir,
        "trace_fingerprint": trace_meta.get("fingerprint"),
        "files": files,
    }
    _write_json(manifest_path, manifest)
    return out_dir


def load_manifest(bundle_dir):
    path = os.path.join(bundle_dir, "manifest.json")
    if not os.path.isfile(path):
        raise BundleError(f"missing manifest: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def verify_bundle(bundle_dir, manifest=None):
    manifest = manifest or load_manifest(bundle_dir)
    for fn, rec in manifest.get("files", {}).items():
        p = os.path.join(bundle_dir, fn)
        if not os.path.isfile(p):
            raise BundleIntegrityError(f"missing file in bundle: {fn}")
        actual = sha256_file(p)
        if actual != rec["sha256"]:
            raise BundleIntegrityError(
                f"sha256 mismatch for {fn}: expected {rec['sha256']}, got {actual}"
            )
    return True


def read_policy_doc(path, verify=True):
    """从 bundle 目录或单文件读取 exit_policy/config/state_dict。"""
    path = os.path.abspath(path)
    if os.path.isdir(path):
        manifest = load_manifest(path)
        if verify:
            verify_bundle(path, manifest)
        with open(os.path.join(path, "exit_policy.json"), "r", encoding="utf-8") as f:
            policy_doc = json.load(f)
        with open(os.path.join(path, "config.yaml"), "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        ckpt_path = os.path.join(path, "best.pth")
        return dict(policy_doc=policy_doc, config=cfg, checkpoint_path=ckpt_path,
                    manifest=manifest, source=path)

    if not os.path.isfile(path):
        raise BundleError(f"not a bundle directory or file: {path}")
    ckpt = torch.load(path, map_location="cpu")
    if not isinstance(ckpt, dict) or "exit_policy" not in ckpt:
        raise BundleError(f"single-file checkpoint lacks exit_policy: {path}")
    return dict(policy_doc=ckpt["exit_policy"], config=ckpt["config"],
                checkpoint=ckpt, manifest=ckpt.get("manifest", {}), source=path)


def export_single_file(bundle_dir, out_path=None):
    """把 bundle 压成一个 `.pth`（state_dict + policy + config）。"""
    bundle_dir = os.path.abspath(bundle_dir)
    manifest = load_manifest(bundle_dir)
    verify_bundle(bundle_dir, manifest)
    ckpt = torch.load(os.path.join(bundle_dir, "best.pth"), map_location="cpu")
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    with open(os.path.join(bundle_dir, "exit_policy.json"), "r", encoding="utf-8") as f:
        policy_doc = json.load(f)
    with open(os.path.join(bundle_dir, "config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "model": state,
        "exit_policy": policy_doc,
        "config": cfg,
        "manifest": {"source_bundle": bundle_dir,
                     "created_at": datetime.now().astimezone().isoformat(timespec="seconds")},
    }
    if out_path is None:
        out_path = bundle_dir.rstrip("/\\") + ".pth"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    torch.save(payload, out_path)
    return out_path
