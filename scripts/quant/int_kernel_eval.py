#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Phase B B0/B1：quant-fp32-state / quant-fake vs quant-true kernel 的 parity 与时延。

B0: quant-fp32-state（fp32 persistent, nofake）/ quant-fake（+fake state quant）
B1: quant-true（int8 persistent、int32 累加、QF requant）
kernel 只做单层递推 + C 读出；D/激活/Conv1x1/GLU/LN 仍由 PyTorch 执行。

用法：
    python scripts/quant/int_kernel_eval.py --source <exp> \
        --quant-ckpt <quant_best.pth> --batch-sizes 1,8,32 --data-dir <data>
"""

import argparse
import json
import math
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

from fast_exit.quant_convert import build_quant_source_model  # noqa: E402
from quant.data import load_experiment_config, make_loader  # noqa: E402
from quant.int_kernel import fp32_layer, int8_layer, int8_layer_opt  # noqa: E402
from quant.int_backend import int8_clip_code  # noqa: E402
from quant.model import load_quant_checkpoint  # noqa: E402


# ---------------------------------------------------------------------------
# model / layer params
# ---------------------------------------------------------------------------
def build_model(args, device):
    if args.quant_ckpt:
        return load_quant_checkpoint(args.quant_ckpt, map_location=device,
                                     streaming=False)
    model, _, _ = build_quant_source_model(
        args.source, ptq_json=args.ptq_json, ptq_label=args.ptq_label,
        fp_ckpt=args.fp_ckpt, data_dir=args.data_dir, device=device,
    )
    model.streaming = False
    return model


def layer_params(kernel, F):
    """导出单层 FP dequant 权重 + int8 码/乘子（与 quant/recurrent 真量化同口径）。"""
    A, B, C = kernel._discrete_params()
    A_q, B_q, C_q = kernel.quantized_params()

    def _f(x):
        return x.detach().float().reshape(-1)

    def _i(x):
        return x.detach().to(torch.int64).reshape(-1)

    ar, ai = kernel.q_a.codes_complex(A)
    br, bi = kernel.q_b.codes_complex(B)
    cr, ci = kernel.q_c.codes_complex(C)
    s_a, z_a = _f(kernel.q_a.scale), _i(kernel.q_a.zero_point)
    s_b, z_b = _f(kernel.q_b.scale), _i(kernel.q_b.zero_point)
    s_c, z_c = _f(kernel.q_c.scale), _i(kernel.q_c.zero_point)
    s_h, z_h = _f(kernel.q_state.scale), _i(kernel.q_state.zero_point)
    s_u, z_u = (_f(kernel.input_quantizer.scale),
                _i(kernel.input_quantizer.zero_point))
    twoF = 1 << F
    ma = torch.round(s_a * twoF).to(torch.int64)
    mb = torch.round(s_b * s_u / s_h * twoF).to(torch.int64)
    sy = 2.0 * s_c * s_h
    # 有效权重折叠：ae = MA*(a-za), be = MB*(b-zb), bb = -be*zu, cc = c-zc
    ar_c = ar.to(torch.int64) - z_a[:, None]
    ai_c = ai.to(torch.int64) - z_a[:, None]
    br_c = br.to(torch.int64) - z_b[:, None]
    bi_c = bi.to(torch.int64) - z_b[:, None]
    cr_c = cr.to(torch.int64) - z_c[:, None]
    ci_c = ci.to(torch.int64) - z_c[:, None]
    aef = {
        "aer": (ma[:, None] * ar_c).to(torch.int32),
        "aei": (ma[:, None] * ai_c).to(torch.int32),
        "ber": (mb[:, None] * br_c).to(torch.int32),
        "bei": (mb[:, None] * bi_c).to(torch.int32),
        "bbr": (-(mb[:, None] * br_c) * z_u[:, None]).to(torch.int32),
        "bbi": (-(mb[:, None] * bi_c) * z_u[:, None]).to(torch.int32),
        "ccr": cr_c.to(torch.int32),
        "cci": ci_c.to(torch.int32),
    }
    return {
        # FP 权重（dequant）
        "arf": A_q.real.contiguous(), "aif": A_q.imag.contiguous(),
        "brf": B_q.real.contiguous(), "bif": B_q.imag.contiguous(),
        "crf": C_q.real.contiguous(), "cif": C_q.imag.contiguous(),
        # int8 码
        "ar": ar.contiguous(), "ai": ai.contiguous(),
        "br": br.contiguous(), "bi": bi.contiguous(),
        "cr": cr.contiguous(), "ci": ci.contiguous(),
        # per-head 参数
        "za": z_a, "zb": z_b, "zc": z_c, "zh": z_h, "zu": z_u,
        "MA": ma, "MB": mb,
        "qmin": torch.full_like(ma, kernel.q_state.qmin),
        "qmax": torch.full_like(ma, kernel.q_state.qmax),
        "sy": sy,
        # fp fake state quant
        "sx": s_h, "zx": z_h,
        **aef,
    }


def safe_fixed_bits(kernel, p):
    """由码值范围/scale 估计 int32 不溢出的最大 F（cap 22）。"""
    qmin, qmax = kernel.q_state.qmin, kernel.q_state.qmax
    zh = p["zh"]
    # 逐 head 取最坏：|q - z_h|
    hcmax = int(torch.maximum((qmin - zh).abs(), (qmax - zh).abs()).max())
    acmax = max(abs(int((p["ar"] - p["za"][:, None]).abs().max())),
                abs(int((p["ai"] - p["za"][:, None]).abs().max())))
    bcmax = max(abs(int((p["br"] - p["zb"][:, None]).abs().max())),
                abs(int((p["bi"] - p["zb"][:, None]).abs().max())))
    ucmax = int(torch.maximum(
        (kernel.input_quantizer.qmin - p["zu"]).abs(),
        (kernel.input_quantizer.qmax - p["zu"]).abs(),
    ).max())
    s_a = p["sx"] * 0 + (p["MA"].float() / (1 << 22))
    # 直接用 Q22 的乘子反推 base：MA/2^22 = s_a
    s_b_u_over_h = p["MB"].float() / (1 << 22)
    base = ((s_a * acmax * hcmax) + (s_b_u_over_h * bcmax * ucmax)).max().item()
    if base <= 0:
        return 22
    f = int(math.floor(math.log2((2 ** 31 - 1) / base)))
    return max(8, min(22, f))


# ---------------------------------------------------------------------------
# PyTorch reference（单层 C 读出）
# ---------------------------------------------------------------------------
@torch.no_grad()
def ref_fp(u, p, fake=False, clip=50.0):
    B, H, L = u.shape
    NH = p["arf"].shape[1]
    xr = torch.zeros(B, H, NH, device=u.device)
    xi = torch.zeros(B, H, NH, device=u.device)
    outs = []
    for t in range(L):
        ut = u[:, :, t]
        tr = p["arf"].unsqueeze(0) * xr - p["aif"].unsqueeze(0) * xi + p["brf"].unsqueeze(0) * ut.unsqueeze(-1)
        ti = p["arf"].unsqueeze(0) * xi + p["aif"].unsqueeze(0) * xr + p["bif"].unsqueeze(0) * ut.unsqueeze(-1)
        tr = torch.clamp(tr, -clip, clip)
        ti = torch.clamp(ti, -clip, clip)
        if fake:
            sx = p["sx"].view(1, -1, 1)
            zx = p["zx"].view(1, -1, 1)
            qr = torch.clamp(torch.round(tr / sx) + zx, p["qmin"].min().item(), p["qmax"].max().item())
            qi = torch.clamp(torch.round(ti / sx) + zx, p["qmin"].min().item(), p["qmax"].max().item())
            xr = (qr - zx) * sx
            xi = (qi - zx) * sx
        else:
            xr, xi = tr, ti
        y = 2.0 * (p["crf"].unsqueeze(0) * xr - p["cif"].unsqueeze(0) * xi).sum(-1)
        outs.append(y)
    return torch.stack(outs, dim=-1)


@torch.no_grad()
def ref_int8(u_code, p, F, clip_code=None):
    B, H, L = u_code.shape
    NH = p["ar"].shape[1]
    ar = p["ar"].to(torch.int64) - p["za"][:, None]
    ai = p["ai"].to(torch.int64) - p["za"][:, None]
    br = p["br"].to(torch.int64) - p["zb"][:, None]
    bi = p["bi"].to(torch.int64) - p["zb"][:, None]
    cr = p["cr"].to(torch.int64) - p["zc"][:, None]
    ci = p["ci"].to(torch.int64) - p["zc"][:, None]
    xr = torch.zeros(B, H, NH, dtype=torch.int64, device=u_code.device)
    xi = torch.zeros(B, H, NH, dtype=torch.int64, device=u_code.device)
    outs = []
    half = 1 << (F - 1)
    for t in range(L):
        uc = u_code[:, :, t].to(torch.int64) - p["zu"].view(1, -1)
        xar = ar.unsqueeze(0) * xr - ai.unsqueeze(0) * xi
        xai = ar.unsqueeze(0) * xi + ai.unsqueeze(0) * xr
        xbr = br.unsqueeze(0) * uc.unsqueeze(-1)
        xbi = bi.unsqueeze(0) * uc.unsqueeze(-1)
        numr = p["MA"].view(1, -1, 1) * xar + p["MB"].view(1, -1, 1) * xbr
        numi = p["MA"].view(1, -1, 1) * xai + p["MB"].view(1, -1, 1) * xbi
        if clip_code is not None:
            c = clip_code.to(numr.device).view(1, -1, 1)
            numr = torch.where(c > 0, torch.clamp(numr, -c, c), numr)
            numi = torch.where(c > 0, torch.clamp(numi, -c, c), numi)
        qr = (numr + half) >> F
        qi = (numi + half) >> F
        z = p["zh"].view(1, -1, 1)
        qr = torch.clamp(qr + z, int(p["qmin"][0]), int(p["qmax"][0]))
        qi = torch.clamp(qi + z, int(p["qmin"][0]), int(p["qmax"][0]))
        xr = qr - z
        xi = qi - z
        y = (cr.unsqueeze(0) * xr - ci.unsqueeze(0) * xi).sum(-1).float() * p["sy"].view(1, -1)
        outs.append(y)
    return torch.stack(outs, dim=-1)


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------
def _time(fn, warmup=5, repeats=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(repeats):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--quant-ckpt", default=None)
    ap.add_argument("--ptq-json", default=None)
    ap.add_argument("--ptq-label", default=None)
    ap.add_argument("--fp-ckpt", default=None)
    ap.add_argument("--data-dir", default="/root/autodl-tmp/datasets/NetMamba")
    ap.add_argument("--split", choices=["valid", "test"], default="valid")
    ap.add_argument("--batch-sizes", default="1,8,32")
    ap.add_argument("--max-batches", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fixed-point-bits", type=int, default=0,
                    help="0=按 int32 安全上界自动选；>0 强制指定")
    ap.add_argument("--clip", type=float, default=50.0,
                    help="int8 kernel 的 clip(±clip)；0=关闭；默认 50（cfg.state_clip）")
    args = ap.parse_args()

    device = args.device
    model = build_model(args, device)
    model.eval(); model.set_quantization(True); model.set_observing(False)
    model.prepare_for_inference()
    cfg = load_experiment_config(args.source)
    layers = model.backbone.s4_layers
    kernels = [l.kernel for l in layers]

    # 单层参数（先按 F=22 导出，再算安全 F）
    tmp = [layer_params(k, 22) for k in kernels]
    if args.fixed_point_bits:
        F = int(args.fixed_point_bits)
    else:
        F = min(safe_fixed_bits(k, p) for k, p in zip(kernels, tmp))
    print(f"fixed-point F={F}", flush=True)
    params = [layer_params(k, F) for k in kernels]
    clip_codes = [int8_clip_code(p["sx"], F, args.clip) for p in params]
    print(f"clip={args.clip} active_heads={sum(int((c > 0).sum()) for c in clip_codes)}",
          flush=True)

    results = []
    for B in [int(x) for x in args.batch_sizes.split(",")]:
        loader = make_loader(cfg, split=args.split, data_dir=args.data_dir,
                             batch_size=B, num_workers=0,
                             max_samples=B * args.max_batches, seed=0)
        batches = [x.to(device) for x, _ in loader if x.size(0) == B]
        x = batches[0]
        # 捕获各层输入 u
        caps = {}
        handles = []
        for i, layer in enumerate(layers):
            def hook(mod, inp, out, i=i):
                caps[i] = inp[0].detach()
            handles.append(layer.register_forward_hook(hook))
        with torch.no_grad():
            model(x)
        for h in handles:
            h.remove()
        u_list = [caps[i] for i in range(len(layers))]
        uc_list = [kernels[i].input_quantizer.codes(u_list[i]).to(torch.int8)
                   for i in range(len(layers))]

        # parity（第一个样本、第一层；单层输出）
        u0 = u_list[0][:1].contiguous()
        uc0 = uc_list[0][:1].contiguous()
        p0 = params[0]
        y_fp_ref = ref_fp(u0, p0, fake=False)
        y_fk_ref = ref_fp(u0, p0, fake=True)
        y_i8_ref = ref_int8(uc0, p0, F, clip_code=clip_codes[0])
        y_fp = fp32_layer(u0, p0["arf"], p0["aif"], p0["brf"], p0["bif"],
                          p0["crf"], p0["cif"], fake=False)
        y_fk = fp32_layer(u0, p0["arf"], p0["aif"], p0["brf"], p0["bif"],
                          p0["crf"], p0["cif"], fake=True, sx=p0["sx"],
                          zx=p0["zx"], qmin=p0["qmin"], qmax=p0["qmax"])
        y_i8 = int8_layer(uc0, p0["ar"], p0["ai"], p0["br"], p0["bi"],
                          p0["cr"], p0["ci"], p0["za"], p0["zb"], p0["zc"],
                          p0["zh"], p0["zu"], p0["MA"], p0["MB"],
                          p0["qmin"], p0["qmax"], p0["sy"], F)
        y_i8_opt = int8_layer_opt(
            uc0, p0["aer"], p0["aei"], p0["ber"], p0["bei"],
            p0["bbr"], p0["bbi"], p0["ccr"], p0["cci"],
            p0["zh"], p0["qmin"], p0["qmax"], p0["sy"], F,
            clip=clip_codes[0],
        )
        parity = {
            "fp_vs_ref": float((y_fp - y_fp_ref).abs().max()),
            "fake_vs_ref": float((y_fk - y_fk_ref).abs().max()),
            "int8_vs_ref": float((y_i8 - y_i8_ref).abs().max()),
            "int8_opt_vs_ref": float((y_i8_opt - y_i8_ref).abs().max()),
        }

        def run_layers(which):
            def fn():
                for i in range(len(layers)):
                    p = params[i]
                    if which == "fp":
                        fp32_layer(u_list[i], p["arf"], p["aif"], p["brf"],
                                   p["bif"], p["crf"], p["cif"], fake=False)
                    elif which == "fake":
                        fp32_layer(u_list[i], p["arf"], p["aif"], p["brf"],
                                   p["bif"], p["crf"], p["cif"], fake=True,
                                   sx=p["sx"], zx=p["zx"], qmin=p["qmin"],
                                   qmax=p["qmax"])
                    else:
                        int8_layer_opt(
                            uc_list[i], p["aer"], p["aei"], p["ber"],
                            p["bei"], p["bbr"], p["bbi"], p["ccr"],
                            p["cci"], p["zh"], p["qmin"], p["qmax"],
                            p["sy"], F, clip=clip_codes[i],
                        )
            return fn

        L = u_list[0].shape[-1]
        t = {}
        for name in ("fp", "fake", "int8"):
            t[name] = _time(run_layers("fp" if name == "fp" else name),
                            args.warmup, args.repeats)
        row = {
            "batch_size": B,
            "seq_len": L,
            "layers": len(layers),
            "F": F,
            "parity": parity,
            "fp_ms_per_batch": t["fp"],
            "fake_ms_per_batch": t["fake"],
            "int8_ms_per_batch": t["int8"],
            "fp_ms_per_sample": t["fp"] / B,
            "int8_ms_per_sample": t["int8"] / B,
            "fp_us_per_step": t["fp"] * 1000.0 / L,
            "int8_us_per_step": t["int8"] * 1000.0 / L,
            "int8_vs_fp": t["int8"] / max(t["fp"], 1e-12),
            "fake_vs_fp": t["fake"] / max(t["fp"], 1e-12),
        }
        results.append(row)
        print(json.dumps(row, indent=2, ensure_ascii=False), flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"[Saved] {args.out}")
    return results


if __name__ == "__main__":
    main()
