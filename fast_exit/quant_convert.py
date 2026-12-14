"""把 fake-quant checkpoint（QAT）或 PTQ 结果转换为 batch=1 fast 单文件。

payload 字段与 FP 版 `fast_exit` 保持同一约定：
    format / created_at / git_commit / source / source_checkpoint_sha256
    config        # 与 FP 版相同的键：d_input,d_model,d_output,n_layers,prenorm,seq_len,tokenizer,dataset
    exit_policy   # {family, params}，family="none" 即 no-early-exit
    backend       # auto / pytorch / cuda_graph

量化模型额外带：
    quant: {model_config, quant_config, state_dict}
"""

import argparse
import json
import os
from datetime import datetime

import torch
import yaml

from datasets.specs import make_input_spec
from fast_exit.convert import _git_commit, _policy_from_source, _sha256
from fast_exit.policy import build_host_policy
from fast_exit.quant_model import FORMAT, QuantFastS4DExitModel
from quant.config import QuantConfig
from quant.data import make_loader
from quant.model import (
    QuantS4DClassification,
    _load_state_dict_with_buffers,
    load_quant_checkpoint,
)
from quant.runtime import load_ptq_exit_model


def _load_cfg(source):
    cfg_path = os.path.join(source, "config.yaml")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(cfg_path)
    with open(cfg_path, "r", encoding="utf-8") as f:
        return argparse.Namespace(**yaml.safe_load(f))


def seq_len_from_cfg(cfg):
    try:
        spec = make_input_spec(cfg)
        return int(spec.seq_len(cfg.img_size, cfg.img_size))
    except Exception:
        return 0


def build_quant_source_model(source, quant_ckpt=None, ptq_json=None,
                             ptq_label=None, fp_ckpt=None, data_dir=None,
                             device="cpu"):
    """返回 (quant_model, cfg, ckpt_for_sha)；QAT 与 PTQ 两种来源。"""
    source = os.path.abspath(source)
    cfg = _load_cfg(source)
    if quant_ckpt:
        model = load_quant_checkpoint(
            quant_ckpt, map_location=device, streaming=True, debug=False
        )
        ckpt_path = quant_ckpt
    elif ptq_json:
        if not data_dir:
            raise ValueError("PTQ 转换需要 --data-dir（valid 校准数据）")
        fp_ckpt = fp_ckpt or os.path.join(source, "best.pth")
        calib_loader = make_loader(
            cfg, split="valid", data_dir=data_dir, batch_size=32,
            num_workers=0, max_samples=128, seed=1,
        )
        wrapper = load_ptq_exit_model(
            fp_ckpt, ptq_json, label=ptq_label,
            calib_loader=calib_loader, device=device,
        )
        model = wrapper.model
        ckpt_path = fp_ckpt
    else:
        raise ValueError("需要 --quant-ckpt（QAT）或 --ptq-json/--ptq-label（PTQ）")

    model.to(device)
    model.eval()
    model.enable_streaming(early_stop_strategy=None, debug=False)
    model.set_quantization(True)
    model.set_observing(False)
    model.prepare_for_inference()
    return model, cfg, ckpt_path


def _model_config(model):
    return {
        "d_input": int(model.backbone.encoder.in_features),
        "d_output": int(model.d_output),
        "d_model": int(model.d_model),
        "n_layers": int(len(model.backbone.s4_layers)),
        "d_state": int(model.backbone.s4_layers[0].n),
        "dropout": 0.0,
        "prenorm": bool(model.prenorm),
    }


def _resolve_policy(source, policy_json=None, family=None, params=None,
                    no_early_exit=False):
    if no_early_exit:
        return {"family": "none", "params": {}}
    if policy_json:
        doc = json.load(open(policy_json, encoding="utf-8"))
        return {"family": doc.get("family", "none"), "params": doc.get("params", {})}
    if family:
        return {"family": family, "params": params or {}}
    return _policy_from_source(source)


def make_quant_payload(model, cfg, policy_doc, ckpt_path=None, source=None,
                       backend="auto", quant_extra=None):
    """把已构建的量化模型打包成 fast payload（也便于测试直接构造）。"""
    state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    config = {
        "d_input": int(model.backbone.encoder.in_features),
        "d_model": int(model.d_model),
        "d_output": int(model.d_output),
        "n_layers": int(len(model.backbone.s4_layers)),
        "prenorm": bool(model.prenorm),
        "seq_len": seq_len_from_cfg(cfg) if cfg is not None else 0,
        "tokenizer": getattr(cfg, "tokenizer", "pixel") if cfg is not None else "pixel",
        "dataset": getattr(cfg, "dataset", None) if cfg is not None else None,
        "img_size": getattr(cfg, "img_size", None) if cfg is not None else None,
    }
    payload = {
        "format": FORMAT,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "source": source,
        "source_checkpoint_sha256": _sha256(ckpt_path) if ckpt_path else None,
        "config": config,
        "quant": {
            "model_config": _model_config(model),
            "quant_config": model.cfg.to_dict(),
            "state_dict": state_dict,
        },
        "exit_policy": policy_doc,
        "backend": backend,
    }
    if quant_extra:
        payload["quant"].update(quant_extra)
    return payload


def convert_quant_fast_model(source, out_path, quant_ckpt=None, ptq_json=None,
                             ptq_label=None, fp_ckpt=None, data_dir=None,
                             policy_json=None, family=None, params=None,
                             no_early_exit=False, backend="auto", device="cpu",
                             verify=False, parity_samples=8):
    """转换并写出 `fast_quant.pth`；返回 (payload, out_path)。"""
    source = os.path.abspath(source)
    model, cfg, ckpt_path = build_quant_source_model(
        source, quant_ckpt=quant_ckpt, ptq_json=ptq_json, ptq_label=ptq_label,
        fp_ckpt=fp_ckpt, data_dir=data_dir, device=device,
    )
    policy_doc = _resolve_policy(source, policy_json=policy_json, family=family,
                                 params=params, no_early_exit=no_early_exit)
    payload = make_quant_payload(model, cfg, policy_doc, ckpt_path=ckpt_path,
                                 source=source, backend=backend)

    if verify:
        from fast_exit.quant_parity import parity_random
        payload["parity"] = parity_random(payload, samples=parity_samples,
                                          device=device)
        if not payload["parity"]["ok"]:
            raise RuntimeError(
                "quant fast model parity failed: "
                f"max_step_abs={payload['parity']['max_step_abs']:.3e}, "
                f"max_final_abs={payload['parity']['max_final_abs']:.3e}, "
                f"stop_match={payload['parity']['stop_steps_match']}"
            )

    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save(payload, out_path)
    return payload, out_path


def _build_quant_model_from_payload(payload, device=None):
    q = payload.get("quant") or {}
    if not q or "state_dict" not in q:
        raise ValueError("payload 不是 quant fast 格式（缺 quant.state_dict）")
    mcfg = dict(q["model_config"])
    qcfg = QuantConfig.from_dict(q["quant_config"])
    model = QuantS4DClassification(
        **mcfg, cfg=qcfg, param_mode="continuous", streaming=True, debug=False
    )
    if qcfg.param_mode != "continuous":
        for layer in model.backbone.s4_layers:
            layer.kernel.to_discrete_mode(freeze_a=(qcfg.param_mode == "frozen"))
    _load_state_dict_with_buffers(model, q["state_dict"])
    model.mark_calibrated()
    if device is not None:
        model = model.to(device)
    model.eval()
    model.set_quantization(True)
    model.set_observing(False)
    model.prepare_for_inference()
    return model


def build_original_from_payload(payload, device=None):
    """重建“原量化 streaming 模型 + host 策略”，用于 parity/bench 对照。"""
    model = _build_quant_model_from_payload(payload, device=device)
    doc = payload.get("exit_policy") or {"family": "none", "params": {}}
    model.enable_streaming(
        early_stop_strategy=build_host_policy(doc.get("family", "none"),
                                             doc.get("params", {})),
        debug=True,
    )
    return model


def load_quant_fast_model(path, device=None, backend=None):
    payload = torch.load(path, map_location="cpu")
    if payload.get("format") != FORMAT:
        raise ValueError(f"unsupported fast model format: {payload.get('format')!r}")
    model = _build_quant_model_from_payload(payload, device=device)
    if device is None:
        device = next(model.parameters()).device
    config = dict(payload["config"])
    config["backend"] = payload.get("backend", "auto")
    return QuantFastS4DExitModel(
        model, config, payload.get("exit_policy"),
        device=device, backend=backend,
    )
