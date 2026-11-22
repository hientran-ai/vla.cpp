"""Localize where the FoldQuant W8A8 / W4A4 drop on SmolVLA's VLM comes from.

Same checkpoint, frames, noise and FoldQuant functions as vlm_fakequant.py. Four parts:

  A. noise floor : float vs float with a different noise seed. A quantization
                   error smaller than this is below the model's own randomness.
  B. split       : for each scheme, quantize weights only / activations only / both.
  C. site error  : on the float model, how much per-token INT-n rounding damages the
                   input of every Linear site (qkv, o, gateup, down) of every layer,
                   raw vs after SmoothQuant vs after SmoothQuant + Hadamard rotation.
  D. per layer   : quantize ONE layer at a time (weights-only and activations-only)
                   and measure the action error -> which layers carry the drop.
  E. KV error    : relative error of every VLM layer's K and V (what the action
                   expert reads) under the full scheme -> where the error grows.

Weight-only / activation-only are done by temporarily replacing FoldQuant's two
rounding helpers with identity; folding and rotation stay, so the model stays
mathematically equivalent to float except for the rounding we keep.

Run (from this folder):
  ~/vinrobototics/vla.cpp-official/.venv-replay/bin/python localize_drop.py
"""
import argparse
import contextlib
import json
import time
import types
from pathlib import Path

import numpy as np
import torch

import vlm_fakequant as vf  # registers the foldquant stubs, loaders and helpers
import foldquant.llm_fake_quant as lfq
from foldquant.llm_rotation_sq import _hadamard, _rot_last

SITE_INPUT = {"qkv": "self_attn.q_proj", "o": "self_attn.o_proj", "gateup": "mlp.gate_proj", "down": "mlp.down_proj"}


@contextlib.contextmanager
def only(mode):
    """mode: 'both' | 'weight' (activation rounding off) | 'act' (weight rounding off)."""
    saved = lfq._perrow_qdq, lfq._quantize_folded_weight
    if mode == "weight":
        lfq._perrow_qdq = lambda x, qmax, clip_ratio=1.0: x
    elif mode == "act":
        lfq._quantize_folded_weight = lambda w, **kw: w
    try:
        yield
    finally:
        lfq._perrow_qdq, lfq._quantize_folded_weight = saved


def install(vlm, sq, scheme, layers=None):
    """Install the scheme on all layers, or only on the given layer indices."""
    bits, _, rot = vf.SCHEMES[scheme]
    if layers is None:
        return lfq.install_llm_per_row_emulation(vlm, sq_scales=sq, gptq_hessians=None, rot_bs=rot, bits=bits)
    sub = types.SimpleNamespace(layers=[vlm.layers[i] for i in layers])
    sub_sq = {f"L{j}_{s}": sq[f"L{i}_{s}"] for j, i in enumerate(layers) for s in ("qkv", "gateup", "down")}
    return lfq.install_llm_per_row_emulation(sub, sq_scales=sub_sq, gptq_hessians=None, rot_bs=rot, bits=bits)


def ones_sq(vlm):
    sq = {}
    for i, layer in enumerate(vlm.layers):
        h, f = layer.self_attn.q_proj.in_features, layer.mlp.down_proj.in_features
        sq.update({f"L{i}_qkv": torch.ones(h), f"L{i}_gateup": torch.ones(h), f"L{i}_down": torch.ones(f)})
    return sq


def short(r):
    return {"cos_med": r["cosine_median"], "cos_min": r["cosine_min"],
            "mae_deg": float(np.mean([v for k, v in r["mean_abs_diff"].items() if k != "gripper"])),
            "mae_grip": r["mean_abs_diff"]["gripper"], "max_deg": max(r["max_abs_diff"].values())}


def fmt(r):
    s = short(r)
    return (f"cos med {s['cos_med']:.5f} min {s['cos_min']:.5f} | joint MAE {s['mae_deg']:.3f} deg "
            f"| gripper MAE {s['mae_grip']:.3f} | max {s['max_deg']:.2f}")


def site_errors(policy, vlm, batches, noise, sq, bits):
    """Relative error ||qdq(x)-x||/||x|| of per-token rounding at each site, three preprocessings."""
    qmax = {4: 7.0, 8: 127.0}[bits]
    H = _hadamard(64)
    acc, hooks = {}, []

    def make(i, site):
        s = sq.get(f"L{i}_{site}")

        def hook(_m, args):
            x = args[0].detach().float().reshape(-1, args[0].shape[-1])
            xs = x / s if s is not None else x
            for name, v in (("raw", x), ("sq", xs), ("sq_rot", _rot_last(xs, H))):
                e = ((lfq._perrow_qdq(v, qmax) - v).norm() / v.norm()).item()
                acc.setdefault((i, site, name), []).append(e)
            # outlier ratio: per token, max |x| over RMS (large -> coarse grid for the rest)
            r = (x.abs().amax(-1) / x.pow(2).mean(-1).sqrt().clamp(min=1e-12)).median().item()
            acc.setdefault((i, site, "outlier_ratio"), []).append(r)
        return hook

    for i, layer in enumerate(vlm.layers):
        for site, path in SITE_INPUT.items():
            hooks.append(layer.get_submodule(path).register_forward_pre_hook(make(i, site)))
    try:
        vf.run(policy, batches, noise)
    finally:
        for h in hooks:
            h.remove()
    out = {}
    for (i, site, name), v in acc.items():
        out.setdefault(f"L{i}", {}).setdefault(site, {})[name] = float(np.mean(v))
    return out


def kv_capture(vlm, store):
    hooks = []
    for i, layer in enumerate(vlm.layers):
        for n in ("k_proj", "v_proj"):
            mod = getattr(layer.self_attn, n)
            hooks.append(mod.register_forward_hook(
                lambda _m, _a, out, key=(i, n[0]): store.setdefault(key, []).append(out.detach().float().clone())))
    return hooks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-eval", type=int, default=20)
    ap.add_argument("--n-calib", type=int, default=20)
    ap.add_argument("--n-layer-eval", type=int, default=10, help="frames for the per-layer sweep (part D)")
    ap.add_argument("--schemes", default="w8a8,w8a8_sr,w4a4_sr")
    ap.add_argument("--layer-scheme", default="w8a8_sr")
    ap.add_argument("--parts", default="ABCDE")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results" / "localize_drop.json")
    args = ap.parse_args()
    torch.manual_seed(0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res = {"args": {k: str(v) for k, v in vars(args).items()}}

    def save():
        args.out.write_text(json.dumps(res, indent=2))

    t0 = time.time()
    policy = vf.load_policy()
    pre, post = vf.make_processors(policy)
    vlm = policy.model.vlm_with_expert.get_vlm_model().text_model
    eval_idx = [10 * i for i in range(args.n_eval)]
    calib_idx = [10 * i + 5 for i in range(args.n_calib)]
    eval_b = [pre(f) for f in vf.load_frames(eval_idx)]
    calib_b = [pre(f) for f in vf.load_frames(calib_idx)]
    gen = lambda s: torch.randn(1, policy.config.chunk_size, policy.config.max_action_dim,
                                generator=torch.Generator().manual_seed(s))
    noise = gen(42)
    print(f"[load] {time.time() - t0:.0f}s, {len(vlm.layers)} VLM layers", flush=True)

    t0 = time.time()
    kv_ref = {}
    hooks = kv_capture(vlm, kv_ref)
    ref = vf.run(policy, eval_b, noise)
    for h in hooks:
        h.remove()
    per_frame = (time.time() - t0) / len(eval_b)
    print(f"[float] {per_frame:.2f}s/frame", flush=True)

    t0 = time.time()
    sq = vf.compute_sq_scales_llm(vlm, calib_b, alpha=vf.SQ_ALPHA, forward_fn=lambda b: vf.run(policy, [b], noise))
    print(f"[sq calib] {time.time() - t0:.0f}s", flush=True)
    sq_for = lambda scheme: sq if vf.SCHEMES[scheme][1] else ones_sq(vlm)

    if "A" in args.parts:
        r = vf.compare(ref, vf.run(policy, eval_b, gen(43)), post)
        res["A_noise_floor"] = short(r)
        print(f"[A noise floor] {fmt(r)}", flush=True)
        save()

    if "B" in args.parts:
        res["B_split"] = {}
        for scheme in args.schemes.split(","):
            for mode in ("weight", "act", "both"):
                with only(mode):  # must stay active while running: the hooks look the helper up at call time
                    h = install(vlm, sq_for(scheme), scheme)
                    try:
                        r = vf.compare(ref, vf.run(policy, eval_b, noise), post)
                    finally:
                        h.remove()
                res["B_split"][f"{scheme}/{mode}"] = short(r)
                print(f"[B {scheme:8s} {mode:6s}] {fmt(r)}", flush=True)
                save()

    if "C" in args.parts:
        res["C_site_error"] = {}
        for bits in (8, 4):
            res["C_site_error"][f"int{bits}"] = site_errors(policy, vlm, eval_b[:5], noise, sq, bits)
        print("[C site error]  layer site   outlier  int8 raw/sq/sq_rot      int4 raw/sq/sq_rot", flush=True)
        c8, c4 = res["C_site_error"]["int8"], res["C_site_error"]["int4"]
        for L in c8:
            for site in SITE_INPUT:
                a, b = c8[L][site], c4[L][site]
                print(f"   {L:4s} {site:6s} {a['outlier_ratio']:7.1f}  "
                      f"{a['raw']:.4f}/{a['sq']:.4f}/{a['sq_rot']:.4f}  {b['raw']:.3f}/{b['sq']:.3f}/{b['sq_rot']:.3f}")
        save()

    if "D" in args.parts:
        scheme = args.layer_scheme
        sub_b, sub_ref = eval_b[:args.n_layer_eval], ref[:args.n_layer_eval]
        res["D_per_layer"] = {"scheme": scheme}
        for i in range(len(vlm.layers)):
            for mode in ("weight", "act"):
                with only(mode):
                    h = install(vlm, sq_for(scheme), scheme, layers=[i])
                    try:
                        r = vf.compare(sub_ref, vf.run(policy, sub_b, noise), post)
                    finally:
                        h.remove()
                res["D_per_layer"][f"L{i}/{mode}"] = short(r)
                print(f"[D L{i:02d} {mode:6s}] {fmt(r)}", flush=True)
            save()

    if "E" in args.parts:
        scheme = args.layer_scheme
        kv_q = {}
        h = install(vlm, sq_for(scheme), scheme)
        hooks = kv_capture(vlm, kv_q)
        try:
            vf.run(policy, eval_b, noise)
        finally:
            for x in hooks:
                x.remove()
            h.remove()
        res["E_kv_rel_error"] = {"scheme": scheme}
        for (i, n), outs in sorted(kv_ref.items()):
            e = float(np.mean([((q - f).norm() / f.norm()).item() for f, q in zip(outs, kv_q[(i, n)])]))
            res["E_kv_rel_error"][f"L{i}_{n}"] = e
        print("[E KV rel error] " + " ".join(
            f"L{i}:{res['E_kv_rel_error'][f'L{i}_k']:.3f}/{res['E_kv_rel_error'][f'L{i}_v']:.3f}"
            for i in range(len(vlm.layers))), flush=True)
        save()

    back = vf.run(policy, eval_b[:2], noise)
    res["restore_max_diff"] = float((back - ref[:2]).abs().max())
    save()
    print(f"[done] restore max diff {res['restore_max_diff']:.2e}; wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
