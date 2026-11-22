"""Replay the 20 SO-101 frames through one or more GGUFs and compare against the bf16 baseline.

Same frames, task, state, camera order and noise seed as
vla.cpp-official/logs/so101-original-replay/baseline (task 1 ep 0, frames 0..190
stride 10, seed 42), through the real LeRobot client and vla-server. No robot access:
the server binds tcp://127.0.0.1:15555 only while a run is going.

Metrics per GGUF vs baseline:
  cosine   per frame on the MEAN_STD-normalized 50x6 chunk (the policy's own space;
           raw degrees give ~0.9999 for everything because absolute angles dominate)
  arm_mean mean |diff| over the 5 arm joints, degrees; arm_max its max; grip mean, 0-100
  latency  client round-trip mean / p90 excluding the first call

    ~/vinrobototics/vla.cpp-official/.venv-replay/bin/python eval_gguf.py \
        --label q8_0 --gguf ~/vinrobototics/vla.cpp-official/models/gguf/smolvla-3tasks-q8_0.gguf
    eval_gguf.py --summarize   # recompute the table from saved runs (also folds in the 11-11 sweep)
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

OFFICIAL = Path.home() / "vinrobototics" / "vla.cpp-official"
HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "runtime_eval"
BASE = OFFICIAL / "logs/so101-original-replay/baseline/actions.npz"
SWEEP = OFFICIAL / "logs/so101-quant-sweep"
STATS = OFFICIAL / "models/hf-so101-left-arm-3tasks/policy_postprocessor_step_0_unnormalizer_processor.safetensors"
DEFAULT_SERVER = Path.home() / "projects/vla.cpp/build-cuda/vla-server"
REPO = "hungho77/so101-left_arm_task_red_cube_out_of_pot_into_the_orange_hollow_cube"
REV = "3eab5b85634d5dcd7c3d870560feebf25c4e3750"
TOKENIZER = ("/home/doris/.cache/huggingface/hub/models--HuggingFaceTB--SmolVLM2-500M-Instruct/"
             "snapshots/7b375e1b73b11138ff12fe22c8f2822d8fe03467")
ADDR = "tcp://127.0.0.1:15555"


def replay(label, gguf, server, server_args):
    folder = OUT / label
    folder.mkdir(parents=True, exist_ok=False)
    logpath = folder / "server.log"
    cmd = [str(server), "--warmup", "0", "--bind", ADDR, *server_args, str(gguf)]
    (folder / "cmd.json").write_text(json.dumps({"server": cmd}, indent=2) + "\n")
    with logpath.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ))
    try:
        deadline = time.monotonic() + 120
        while "ready." not in logpath.read_text():
            if proc.poll() is not None:
                raise RuntimeError(f"server exited: {logpath}")
            if time.monotonic() > deadline:
                raise TimeoutError("server readiness timeout")
            time.sleep(0.2)
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HOME=str(OFFICIAL / "models/replay-hf-cache"))
        with (folder / "client.log").open("w") as client_log:
            subprocess.run([sys.executable, str(OFFICIAL / "scripts/replay_so101_quantization.py"),
                            "--server-address", ADDR, "--repo-id", REPO, "--revision", REV,
                            "--root", str(OFFICIAL / "models/replay-source-task1"), "--tokenizer", TOKENIZER,
                            "--steps", "20", "--stride", "10", "--seed", "42", "--out", str(folder / "replay")],
                           env=env, stdout=client_log, stderr=subprocess.STDOUT, check=True, timeout=900)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def metrics(run_dir, base, mean, std):
    q = np.load(run_dir / "actions.npz")
    assert np.array_equal(base["states"], q["states"]), "state mismatch: not the same frames"
    p, b = q["predicted"], base["predicted"]
    assert p.shape == b.shape and np.isfinite(p).all()
    pn, bn = ((p - mean) / std).reshape(len(p), -1), ((b - mean) / std).reshape(len(b), -1)
    cos = (pn * bn).sum(1) / np.linalg.norm(pn, axis=1) / np.linalg.norm(bn, axis=1)
    d = np.abs(p - b)
    s = json.loads((run_dir / "summary.json").read_text())
    return {"cos_median": float(np.median(cos)), "cos_min": float(cos.min()),
            "arm_mean": float(d[:, :, :5].mean()), "arm_max": float(d[:, :, :5].max()),
            "grip_mean": float(d[:, :, 5].mean()),
            "ms_mean": s.get("mean_ms_excluding_first"), "ms_p90": s.get("p90_ms_excluding_first")}


def summarize():
    from safetensors.numpy import load_file
    st = load_file(str(STATS))
    mean, std = st["action.mean"], st["action.std"]
    base = np.load(BASE)
    rows = {}
    for label in ("q8_0", "q8_0-vision", "q5_0", "q4_0"):  # stock repacks, 2026-11-11 sweep
        if (SWEEP / label / "replay/actions.npz").exists():
            rows[f"stock {label} (11-11)"] = metrics(SWEEP / label / "replay", base, mean, std)
    for d in sorted(OUT.glob("*/replay/actions.npz")):
        rows[d.parent.parent.name] = metrics(d.parent, base, mean, std)
    lines = ["| variant | cos median | cos min | arm mean ° | arm max ° | grip mean | ms mean | ms p90 |",
             "|---|--:|--:|--:|--:|--:|--:|--:|"]
    for k, m in rows.items():
        lines.append(f"| {k} | {m['cos_median']:.6f} | {m['cos_min']:.6f} | {m['arm_mean']:.3f} | "
                     f"{m['arm_max']:.2f} | {m['grip_mean']:.3f} | {m['ms_mean'] or 0:.1f} | {m['ms_p90'] or 0:.1f} |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "table.json").write_text(json.dumps(rows, indent=2) + "\n")
    (OUT / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label")
    ap.add_argument("--gguf", type=Path)
    ap.add_argument("--server", type=Path, default=DEFAULT_SERVER)
    ap.add_argument("--server-arg", action="append", default=[], help="extra vla-server flag (repeatable)")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if not args.summarize:
        if not (args.label and args.gguf):
            ap.error("--label and --gguf are required unless --summarize")
        (OFFICIAL / ".cache").mkdir(exist_ok=True)
        lock = (OFFICIAL / ".cache/gpu-check.lock").open("w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        replay(args.label, args.gguf.resolve(), args.server, args.server_arg)
    summarize()


if __name__ == "__main__":
    main()
