"""Round 2: localize the quantization drop over the WHOLE SmolVLA (vision, connector, VLM, expert).

FoldQuant only ships an emulation for the VLM decoder, so this script emulates the
same FoldQuant projection on any nn.Linear, without folding:

    y = Q_w( (W * s) . H^T ) . Q_a( H . (x / s) ) + b

  s   : SmoothQuant vector  s = amax_act^0.4 / amax_w^0.6  (FoldQuant's formula and alpha),
        shared by Linears that read the same input (q/k/v, gate/up); none on o/out_proj,
        like FoldQuant's LLM sites.
  H   : orthonormal block Hadamard (FoldQuant's _hadamard), block = largest power of
        two <= 64 dividing the input width (64 everywhere except the expert's
        720-wide inputs, which get 16).
  Q_w : per-output-row symmetric RTN.   Q_a : per-token dynamic symmetric (FoldQuant's _perrow_qdq).

Without rounding this is exactly the float model (orthonormal H, s cancels).
Kept float, as in FoldQuant: norms, patch embedding, state/action/time projections.

Parts:
  V  validation : VLM-only w8a8_sr with this emulation vs FoldQuant's own install.
  A  noise floor: float vs float with another noise seed.
  B  block map  : {vision, connector, vlm, expert, all} x {w8a8, w8a8_sr, w4a4_sr} x {weight, act, both}.
  C  site error : outlier ratio and per-token rounding error at every site, raw / sq / sq+rot.
  S  step error : expert velocity error at each of the 10 denoising steps (expert-only and all).
  L  per layer  : one layer at a time inside --layer-block (weight-only, act-only).

Run (from this folder):
  nohup ~/vinrobototics/vla.cpp-official/.venv-replay/bin/python -u localize_full.py > results/localize_full.log 2>&1 &
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import resource

import vlm_fakequant as vf  # foldquant stubs, loaders, compare(), run()
import foldquant.llm_fake_quant as lfq
from foldquant.llm_rotation_sq import _hadamard, _rot_last

QMAX = {4: 7.0, 8: 127.0}
SCHEMES = {"w8a8": (8, False, False), "w8a8_sr": (8, True, True), "w4a4_sr": (4, True, True)}
ALPHA = 0.4
BLOCKS = ("vision", "connector", "vlm", "expert")


def build_groups(policy):
    """Sites: dicts with block, layer, site, linears (sharing one input), sq (bool)."""
    w = policy.model.vlm_with_expert
    vm = w.get_vlm_model()
    G = []
    add = lambda b, i, s, lins, sq: G.append({"block": b, "layer": i, "site": s, "linears": lins, "sq": sq})
    for i, L in enumerate(vm.vision_model.encoder.layers):
        a = L.self_attn
        add("vision", i, "qkv", [a.q_proj, a.k_proj, a.v_proj], True)
        add("vision", i, "o", [a.out_proj], False)
        add("vision", i, "fc1", [L.mlp.fc1], True)
        add("vision", i, "fc2", [L.mlp.fc2], True)
    add("connector", 0, "proj", [vm.connector.modality_projection.proj], True)
    for blk, layers in (("vlm", vm.text_model.layers), ("expert", w.lm_expert.layers)):
        for i, L in enumerate(layers):
            a = L.self_attn
            if a.k_proj.in_features == a.q_proj.in_features:
                add(blk, i, "qkv", [a.q_proj, a.k_proj, a.v_proj], True)
            else:  # expert cross-attention layer: k/v read the VLM's KV cache
                add(blk, i, "q", [a.q_proj], True)
                add(blk, i, "kv", [a.k_proj, a.v_proj], True)
            add(blk, i, "o", [a.o_proj], False)
            add(blk, i, "gateup", [L.mlp.gate_proj, L.mlp.up_proj], True)
            add(blk, i, "down", [L.mlp.down_proj], True)
    for g in G:
        k = g["linears"][0].in_features
        bs = 64
        while k % bs:
            bs //= 2
        g["rot_bs"] = bs
        g["key"] = f"{g['block']}.L{g['layer']}.{g['site']}"
    return G


def calibrate(policy, G, batches, noise):
    """Per-channel input amax of every site on the float model -> SmoothQuant vectors."""
    amax, hooks = {}, []
    for g in G:
        def h(_m, args, key=g["key"]):
            x = args[0].detach().float()
            v = x.reshape(-1, x.shape[-1]).abs().amax(0)
            amax[key] = v if key not in amax else torch.maximum(amax[key], v)
        hooks.append(g["linears"][0].register_forward_pre_hook(h))
    try:
        vf.run(policy, batches, noise)
    finally:
        for x in hooks:
            x.remove()
    S = {}
    for g in G:
        a = amax[g["key"]].clamp(min=1e-8)
        wm = torch.stack([l.weight.detach().float().abs().amax(0) for l in g["linears"]]).amax(0).clamp(min=1e-8)
        S[g["key"]] = (a.pow(ALPHA) / wm.pow(1 - ALPHA)).clamp(1e-5, 1e5)
    return S


def rtn_rows(w, qmax):
    scale = (w.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-12)
    return torch.round(w / scale).clamp(-qmax, qmax) * scale


class Emu:
    """Install the emulation on a set of sites; remove() puts the original forward back.

    The checkpoint weights are never written: the VLM and the expert run in bfloat16, and
    storing a folded/rotated weight back into a bf16 parameter would add a second rounding
    (~0.3%, as large as INT8 itself) that the real INT8 kernel does not have. Each touched
    Linear instead computes in fp32 from its own fp32 copy of the transformed weight.
    mode: 'weight' | 'act' | 'both' | 'none' (plain fp32 Linear: the reference every run is compared to).
    """

    def __init__(self, policy):
        self.touched = []

    def install(self, sites, S, scheme, mode):
        bits, use_sq, use_rot = SCHEMES[scheme]
        qmax = QMAX[bits]
        with torch.no_grad():
            for g in sites:
                if mode == "none":
                    for lin in g["linears"]:
                        lin.forward = self._fp32(lin)
                        self.touched.append(lin)
                    continue
                s = S[g["key"]] if (use_sq and g["sq"]) else None
                H = _hadamard(g["rot_bs"]) if use_rot else None
                for lin in g["linears"]:
                    W = lin.weight.detach().float()
                    if s is not None:
                        W = W * s
                    if H is not None:
                        W = _rot_last(W, H)
                    if mode in ("weight", "both"):
                        W = rtn_rows(W, qmax)
                    b = lin.bias.detach().float() if lin.bias is not None else None
                    lin.forward = self._forward(W, b, s, H, qmax if mode in ("act", "both") else None)
                    self.touched.append(lin)
        return self

    @staticmethod
    def _fp32(lin):
        def forward(x):
            b = lin.bias.float() if lin.bias is not None else None
            return torch.nn.functional.linear(x.float(), lin.weight.float(), b).to(x.dtype)
        return forward

    @staticmethod
    def _forward(W, b, s, H, qmax):
        def forward(x):
            xf = x.float()
            if s is not None:
                xf = xf / s
            if H is not None:
                xf = _rot_last(xf, H)
            if qmax is not None:
                xf = lfq._perrow_qdq(xf, qmax)
            return torch.nn.functional.linear(xf, W, b).to(x.dtype)
        return forward

    def remove(self):
        for lin in self.touched:
            del lin.forward  # back to nn.Linear.forward
        self.touched = []


def short(r):
    return {"cos_med": r["cosine_median"], "cos_min": r["cosine_min"],
            "mae_deg": float(np.mean([v for k, v in r["mean_abs_diff"].items() if k != "gripper"])),
            "mae_grip": r["mean_abs_diff"]["gripper"], "max_deg": max(r["max_abs_diff"].values())}


def fmt(s):
    return (f"cos med {s['cos_med']:.5f} min {s['cos_min']:.5f} | joint MAE {s['mae_deg']:.3f} deg "
            f"| gripper MAE {s['mae_grip']:.3f} | max {s['max_deg']:.2f}")


def site_errors(policy, G, S, batches, noise):
    acc, hooks = {}, []
    for g in G:
        s, H = S[g["key"]] if g["sq"] else None, _hadamard(g["rot_bs"])

        def h(_m, args, key=g["key"], s=s, H=H):
            x = args[0].detach().float().reshape(-1, args[0].shape[-1])
            xs = x / s if s is not None else x
            variants = (("raw", x), ("sq", xs), ("sq_rot", _rot_last(xs, H)))
            for bits in (8, 4):
                for name, v in variants:
                    e = ((lfq._perrow_qdq(v, QMAX[bits]) - v).norm() / v.norm().clamp(min=1e-12)).item()
                    acc.setdefault(key, {}).setdefault(f"int{bits}_{name}", []).append(e)
            r = (x.abs().amax(-1) / x.pow(2).mean(-1).sqrt().clamp(min=1e-12)).median().item()
            acc[key].setdefault("outlier_ratio", []).append(r)
        hooks.append(g["linears"][0].register_forward_pre_hook(h))
    try:
        vf.run(policy, batches, noise)
    finally:
        for x in hooks:
            x.remove()
    return {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in acc.items()}


def capture_velocity(policy, store):
    return policy.model.action_out_proj.register_forward_hook(
        lambda _m, _a, out: store.append(out.detach().float().clone()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-eval", type=int, default=20)
    ap.add_argument("--n-calib", type=int, default=20)
    ap.add_argument("--n-val", type=int, default=5)
    ap.add_argument("--n-site", type=int, default=5)
    ap.add_argument("--n-layer-eval", type=int, default=10)
    ap.add_argument("--schemes", default="w8a8,w8a8_sr,w4a4_sr")
    ap.add_argument("--blocks", default="vision,connector,vlm,expert,all")
    ap.add_argument("--layer-block", default="expert")
    ap.add_argument("--layer-scheme", default="w8a8_sr")
    ap.add_argument("--parts", default="VABCS")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results" / "localize_full.json")
    args = ap.parse_args()
    torch.manual_seed(0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(args.out.read_text()) if args.out.exists() else {}
    res.setdefault("runs", []).append({k: str(v) for k, v in vars(args).items()})
    save = lambda: args.out.write_text(json.dumps(res, indent=2))

    t0 = time.time()
    policy = vf.load_policy()
    pre, post = vf.make_processors(policy)
    G = build_groups(policy)
    emu = Emu(policy)
    eval_idx = [10 * i for i in range(args.n_eval)]
    calib_idx = [10 * i + 5 for i in range(args.n_calib)]
    eval_b = [pre(f) for f in vf.load_frames(eval_idx)]
    calib_b = [pre(f) for f in vf.load_frames(calib_idx)]
    gen = lambda s: torch.randn(1, policy.config.chunk_size, policy.config.max_action_dim,
                                generator=torch.Generator().manual_seed(s))
    noise = gen(42)
    res["sites"] = {b: sum(g["block"] == b for g in G) for b in BLOCKS}
    res["rot_bs"] = {g["key"]: g["rot_bs"] for g in G if g["rot_bs"] != 64}
    print(f"[load] {time.time() - t0:.0f}s; sites per block {res['sites']}; rot blocks != 64: {len(res['rot_bs'])}", flush=True)

    t0 = time.time()
    ref_true = vf.run(policy, eval_b, noise)  # the model as shipped (VLM/expert in bf16)
    print(f"[float] {(time.time() - t0) / len(eval_b):.2f}s/frame", flush=True)
    vel_ref = []
    emu.install(G, None, "w8a8", "none")
    h = capture_velocity(policy, vel_ref)
    try:
        ref = vf.run(policy, eval_b, noise)  # every Linear in fp32: reference for parts B, S, L
    finally:
        h.remove()
        emu.remove()
    res["fp32_ref_vs_shipped"] = short(vf.compare(ref_true, ref, post))
    print(f"[fp32 reference vs shipped bf16 model] {fmt(res['fp32_ref_vs_shipped'])}", flush=True)
    t0 = time.time()
    S = calibrate(policy, G, calib_b, noise)
    print(f"[calib] {time.time() - t0:.0f}s", flush=True)

    def quant(sites, scheme, mode):
        """Quantize `sites`; every other site runs the same fp32 path as the reference."""
        chosen = {id(g) for g in sites}
        emu.install(sites, S, scheme, mode)
        emu.install([g for g in G if id(g) not in chosen], S, scheme, "none")

    def measure(sites, scheme, mode, batches, reference):
        quant(sites, scheme, mode)
        try:
            return short(vf.compare(reference, vf.run(policy, batches, noise), post))
        finally:
            emu.remove()

    if "V" in args.parts:
        n = args.n_val
        out = {}
        # transform without rounding (scales + rotation, qmax huge) must match the fp32 reference
        saved = rtn_rows, lfq._perrow_qdq
        globals()["rtn_rows"], lfq._perrow_qdq = (lambda w, q: w), (lambda x, q, clip_ratio=1.0: x)
        try:
            quant(G, "w8a8_sr", "both")
            try:
                tr = vf.run(policy, eval_b[:n], noise)
            finally:
                emu.remove()
        finally:
            globals()["rtn_rows"], lfq._perrow_qdq = saved
        out["transform_only_max_abs"] = float((tr - ref[:n]).abs().max())
        out["transform_only_vs_ref"] = short(vf.compare(ref[:n], tr, post))
        vlm = policy.model.vlm_with_expert.get_vlm_model().text_model
        sq = vf.compute_sq_scales_llm(vlm, calib_b, alpha=vf.SQ_ALPHA, forward_fn=lambda b: vf.run(policy, [b], noise))
        for tag, kw in (("foldquant_noround", {"qmax": 1e7}), ("foldquant", {})):
            hd = lfq.install_llm_per_row_emulation(vlm, sq_scales=sq, gptq_hessians=None, rot_bs=64, bits=8, **kw)
            try:
                out[tag + "_vs_float"] = short(vf.compare(ref_true[:n], vf.run(policy, eval_b[:n], noise), post))
            finally:
                hd.remove()
        emu.install([g for g in G if g["block"] == "vlm"], S, "w8a8_sr", "both")
        try:
            out["generic_vs_float"] = short(vf.compare(ref_true[:n], vf.run(policy, eval_b[:n], noise), post))
        finally:
            emu.remove()
        res["V_validation"] = out
        print(f"[V transform only, all sites] max |diff| vs fp32 ref {out['transform_only_max_abs']:.2e} | "
              f"{fmt(out['transform_only_vs_ref'])}", flush=True)
        for k in ("foldquant_noround_vs_float", "foldquant_vs_float", "generic_vs_float"):
            print(f"[V {k:27s}] {fmt(out[k])}", flush=True)
        save()

    if "A" in args.parts:
        r = short(vf.compare(ref_true, vf.run(policy, eval_b, gen(43)), post))
        res["A_noise_floor"] = r
        print(f"[A noise floor] {fmt(r)}", flush=True)
        save()

    if "B" in args.parts:
        res.setdefault("B_blocks", {})
        for scheme in args.schemes.split(","):
            for blk in args.blocks.split(","):
                sites = G if blk == "all" else [g for g in G if g["block"] == blk]
                for mode in ("weight", "act", "both"):
                    if f"{scheme}/{blk}/{mode}" in res["B_blocks"]:
                        continue  # resume: already measured in an earlier (deterministic) run
                    t0 = time.time()
                    r = measure(sites, scheme, mode, eval_b, ref)
                    res["B_blocks"][f"{scheme}/{blk}/{mode}"] = r
                    print(f"[B {scheme:8s} {blk:9s} {mode:6s}] {fmt(r)}  ({time.time() - t0:.0f}s)", flush=True)
                    save()

    if "C" in args.parts:
        res["C_site_error"] = site_errors(policy, G, S, eval_b[:args.n_site], noise)
        print("[C] block     outlier  int8 raw/sq/sq_rot        int4 raw/sq/sq_rot   (mean over sites)", flush=True)
        for blk in BLOCKS:
            for site in sorted({g["site"] for g in G if g["block"] == blk}):
                rows = [v for k, v in res["C_site_error"].items() if k.startswith(blk + ".") and k.endswith("." + site)]
                m = lambda q: float(np.mean([r[q] for r in rows]))
                print(f"   {blk:9s} {site:6s} {m('outlier_ratio'):6.1f}  "
                      f"{m('int8_raw'):.4f}/{m('int8_sq'):.4f}/{m('int8_sq_rot'):.4f}  "
                      f"{m('int4_raw'):.3f}/{m('int4_sq'):.3f}/{m('int4_sq_rot'):.3f}", flush=True)
        save()

    if "S" in args.parts:
        res["S_step_error"] = {}
        steps = policy.config.num_steps
        ref_v = torch.stack(vel_ref).reshape(len(eval_b), steps, -1)
        for blk in ("expert", "all"):
            sites = G if blk == "all" else [g for g in G if g["block"] == blk]
            for scheme in ("w8a8_sr", "w4a4_sr"):
                vq = []
                quant(sites, scheme, "both")
                h = capture_velocity(policy, vq)
                try:
                    vf.run(policy, eval_b, noise)
                finally:
                    h.remove()
                    emu.remove()
                q = torch.stack(vq).reshape(len(eval_b), steps, -1)
                e = ((q - ref_v).norm(dim=-1) / ref_v.norm(dim=-1)).mean(0).tolist()
                res["S_step_error"][f"{scheme}/{blk}"] = e
                print(f"[S {scheme:8s} {blk:6s}] velocity rel error per step: " + " ".join(f"{x:.4f}" for x in e), flush=True)
                save()

    for blk in (args.layer_block.split(",") if "L" in args.parts else []):
        scheme = args.layer_scheme
        sub_b, sub_ref = eval_b[:args.n_layer_eval], ref[:args.n_layer_eval]
        key = f"L_{blk}_{scheme}"
        res[key] = {}
        for i in sorted({g["layer"] for g in G if g["block"] == blk}):
            sites = [g for g in G if g["block"] == blk and g["layer"] == i]
            for mode in ("weight", "act"):
                r = measure(sites, scheme, mode, sub_b, sub_ref)
                res[key][f"L{i}/{mode}"] = r
                print(f"[L {blk} L{i:02d} {mode:6s}] {fmt(r)}", flush=True)
            save()

    back = vf.run(policy, eval_b[:2], noise)
    res["restore_max_diff"] = float((back - ref_true[:2]).abs().max())
    save()
    print(f"[mem] peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB", flush=True)
    print(f"[done] restore max diff {res['restore_max_diff']:.2e}; wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
