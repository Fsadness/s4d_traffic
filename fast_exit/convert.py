"""把完整分类 checkpoint（或 early_exit bundle）转换为 batch=1 fast 单文件。"""

import argparse
import json
import os
import subprocess
from datetime import datetime

import torch
import yaml

from datasets.specs import infer_d_input, make_input_spec
from fast_exit.model import FORMAT
from engine.checkpoint import load_fp_checkpoint
from models.networks.s4d_classification import Model


def _git_commit():
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _policy_from_source(source, policy_json=None):
    if policy_json:
        doc = _read_json(policy_json)
        return {"family": doc.get("family", "none"), "params": doc.get("params", {})}
    p = os.path.join(source, "exit_policy.json")
    if os.path.isfile(p):
        doc = _read_json(p)
        return {"family": doc.get("family", "none"), "params": doc.get("params", {})}
    return {"family": "none", "params": {}}


def _cpu_params(folded):
    bb = folded["backbone"]
    layers = []
    for layer in bb["layers"]:
        layers.append({k: v.detach().cpu() for k, v in layer.items()})
    return {
        "encoder_w": bb["encoder_w"].detach().cpu(),
        "encoder_b": bb["encoder_b"].detach().cpu(),
        "layers": layers,
        "decoder_w": folded["decoder_w"].detach().cpu(),
        "decoder_b": folded["decoder_b"].detach().cpu(),
        "prenorm": bool(bb["prenorm"]),
    }


def build_source_model(source, device="cpu"):
    cfg_path = os.path.join(source, "config.yaml")
    ckpt_path = os.path.join(source, "best.pth")
    for p in (cfg_path, ckpt_path):
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = argparse.Namespace(**yaml.safe_load(f))
    if not getattr(cfg, "tokenizer", None):
        cfg.tokenizer = "pixel"
    d_input = infer_d_input(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    d_output = int(state["decoder.weight"].shape[0])
    model = Model(
        d_input=d_input, d_output=d_output, d_model=cfg.d_model,
        n_layers=cfg.n_layers, dropout=getattr(cfg, "dropout", 0.0),
        prenorm=getattr(cfg, "prenorm", False), lr=getattr(cfg, "lr", 0.001),
        kernel_type="recurrent", streaming=True, early_stop_strategy=None,
        debug=False,
    )
    model, _ = load_fp_checkpoint(model, ckpt_path, device=device, strict=True)
    model.eval()
    model.prepare_for_inference()
    return model, cfg, ckpt_path


def convert_fast_model(source, out_path, policy_json=None, backend="auto",
                       device="cpu", verify=False, parity_samples=8):
    """转换并写出 `fast_model.pth`。返回 payload。

    source 可以是原始 exp_dir，也可以是 `early_exit` bundle；有 `exit_policy.json`
    时自动带入；`policy_json` 可覆盖。
    """
    source = os.path.abspath(source)
    model, cfg, ckpt_path = build_source_model(source, device=device)
    folded = model.export_folded()
    params = _cpu_params(folded)
    seq_len = 0
    try:
        spec = make_input_spec(cfg)
        seq_len = int(spec.seq_len(cfg.img_size, cfg.img_size))
    except Exception:
        pass

    policy_doc = _policy_from_source(source, policy_json)
    payload = {
        "format": FORMAT,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "source": source,
        "source_checkpoint_sha256": _sha256(ckpt_path),
        "config": {
            "d_input": int(params["encoder_w"].shape[1]),
            "d_model": int(folded["d_model"]),
            "d_output": int(folded["d_output"]),
            "n_layers": int(folded["n_layers"]),
            "prenorm": bool(params["prenorm"]),
            "seq_len": seq_len,
            "tokenizer": getattr(cfg, "tokenizer", "pixel"),
            "dataset": getattr(cfg, "dataset", None),
            "img_size": getattr(cfg, "img_size", None),
        },
        "params": params,
        "exit_policy": policy_doc,
        "backend": backend,
    }

    if verify:
        # 延迟导入，避免 convert 依赖 runtime
        from fast_exit.parity import parity_random
        payload["parity"] = parity_random(payload, samples=parity_samples,
                                          device=device, atol=2e-5)
        if not payload["parity"]["ok"]:
            raise RuntimeError(
                "fast model parity failed: "
                f"max_step_abs={payload['parity']['max_step_abs']:.3e}, "
                f"max_final_abs={payload['parity']['max_final_abs']:.3e}, "
                f"stop_match={payload['parity']['stop_steps_match']}"
            )

    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save(payload, out_path)
    return payload, out_path


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
