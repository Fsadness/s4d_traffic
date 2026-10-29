"""原模型 vs fast 模型的逐 step / 策略等价性检查。"""

import torch

from datasets.dataloader import build_loaders
from fast_exit.convert import build_source_model
from fast_exit.model import FastS4DExitModel, load_fast_exit_model
from fast_exit.policy import build_host_policy


def _load_original(source, policy_doc, device):
    model, cfg, _ = build_source_model(source, device=device)
    family = (policy_doc or {}).get("family", "none")
    params = (policy_doc or {}).get("params", {})
    model.early_stop_strategy = build_host_policy(family, params)
    model.debug = True
    return model, cfg


def _compare_case(model, fast, x, atol):
    x = x.to(fast.device, dtype=torch.float32)
    with torch.no_grad():
        orig_step = model.forward_step_logits(x)          # (L,K)
        fast_step = fast.step_logits(x)                   # (L,K)
        step_max = float((orig_step - fast_step).abs().max().item())

        orig_final, info = model(x)
        orig_stop = int(info["stop_step"][0].item())
        fast_final, fast_info = fast.predict(x, sync_every=8)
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
    source = payload["source"]
    policy_doc = payload.get("exit_policy") or {"family": "none", "params": {}}
    model, _ = _load_original(source, policy_doc, device)
    fast = FastS4DExitModel(payload, device=device, backend=payload.get("backend", "pytorch"))
    L = int(payload["config"]["seq_len"])
    d_input = int(payload["config"]["d_input"])
    torch.manual_seed(0)
    cases = []
    for _ in range(int(samples)):
        x = torch.randn(1, L, d_input) * 0.5
        cases.append(_compare_case(model, fast, x, atol))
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


def parity_split(source, fast_path, split="valid", max_samples=16,
                 device="cpu", atol=2e-5):
    device = torch.device(device)
    fast = load_fast_exit_model(fast_path, device=device)
    payload = fast.payload
    policy_doc = payload.get("exit_policy") or {"family": "none", "params": {}}
    model, cfg = _load_original(source, policy_doc, device)

    cfg.mode = "finetune"
    cfg.batch_size = 1
    cfg.num_workers = 0
    bundle = build_loaders(cfg, splits=(split,),
                           max_samples=(int(max_samples) if max_samples else None))[split]
    cases = []
    for inputs, _ in bundle.loader:
        for i in range(inputs.size(0)):
            cases.append(_compare_case(model, fast, inputs[i:i + 1].to(device), atol))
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
