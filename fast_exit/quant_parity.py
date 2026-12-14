"""Quant fast 模型 vs 原量化 streaming 模型的逐 step / stop / pred 等价性。"""

import torch

from fast_exit.quant_convert import (
    _build_quant_model_from_payload,
    build_original_from_payload,
    load_quant_fast_model,
)
from fast_exit.quant_model import QuantFastS4DExitModel


def _fast_from_payload(payload, device):
    model = _build_quant_model_from_payload(payload, device=device)
    config = dict(payload["config"])
    config["backend"] = payload.get("backend", "auto")
    return QuantFastS4DExitModel(
        model, config, payload.get("exit_policy"),
        device=device, backend=payload.get("backend", "pytorch"),
    )


def _compare_case(original, fast, x, atol):
    x = x.to(fast.device, dtype=torch.float32)
    with torch.no_grad():
        orig_step = original.forward_step_logits(x)       # (1,L,K)
        fast_step = fast.step_logits(x)                   # (L,K)
        step_max = float((orig_step[0] - fast_step).abs().max().item())

        orig_final, info = original(x)
        orig_stop = int(info["stop_step"][0].item())
        fast_final, fast_info = fast.predict(x)
        fast_stop = int(fast_info["stop_step"])
        final_max = float((orig_final[0] - fast_final[0]).abs().max().item())
        pred_match = bool(orig_final.argmax(-1).item() == fast_final.argmax(-1).item())
    return {
        "step_max_abs": step_max,
        "final_max_abs": final_max,
        "stop_orig": orig_stop,
        "stop_fast": fast_stop,
        "stop_match": orig_stop == fast_stop,
        "pred_match": pred_match,
        "ok": (step_max <= atol and final_max <= atol and orig_stop == fast_stop
               and pred_match),
    }


def parity_random(payload, samples=8, device="cpu", atol=2e-5):
    device = torch.device(device)
    original = build_original_from_payload(payload, device=device)
    fast = _fast_from_payload(payload, device)
    L = int(payload["config"].get("seq_len") or 16)
    d_input = int(payload["config"]["d_input"])
    torch.manual_seed(0)
    cases = []
    for _ in range(int(samples)):
        x = torch.randn(1, L, d_input) * 0.5
        cases.append(_compare_case(original, fast, x, atol))
    return {
        "samples": len(cases),
        "atol": atol,
        "max_step_abs": max(c["step_max_abs"] for c in cases),
        "max_final_abs": max(c["final_max_abs"] for c in cases),
        "stop_steps_match": all(c["stop_match"] for c in cases),
        "pred_match": all(c["pred_match"] for c in cases),
        "ok": all(c["ok"] for c in cases),
        "cases": cases,
    }


def parity_split(payload, fast_path, split="valid", max_samples=16,
                 device="cpu", data_dir=None, atol=2e-5):
    from quant.data import load_experiment_config, make_loader

    device = torch.device(device)
    fast = load_quant_fast_model(fast_path, device=device)
    original = build_original_from_payload(payload, device=device)
    cfg = load_experiment_config(payload["source"])
    loader = make_loader(
        cfg, split=split, data_dir=data_dir, batch_size=1,
        num_workers=0, max_samples=(int(max_samples) if max_samples else None), seed=0,
    )
    cases = []
    for inputs, _ in loader:
        cases.append(_compare_case(original, fast, inputs, atol))
    return {
        "split": split,
        "samples": len(cases),
        "atol": atol,
        "max_step_abs": max(c["step_max_abs"] for c in cases),
        "max_final_abs": max(c["final_max_abs"] for c in cases),
        "stop_steps_match": all(c["stop_match"] for c in cases),
        "pred_match": all(c["pred_match"] for c in cases),
        "ok": all(c["ok"] for c in cases),
        "cases": cases,
    }
