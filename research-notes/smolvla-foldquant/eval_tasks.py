"""Action deviation of the SO-101 GGUFs on all 3 tasks (open-loop replay, no robot).

For each task: episode 0, 20 frames spread over the whole episode, fixed noise seed 42,
through the real LeRobot client (scripts/replay_so101_quantization.py) and vla-server.
Reference = bf16 baseline GGUF, stock build, default flags (same as eval_gguf.py).
Noise floor = the same baseline with seed 43 instead of 42.

    ~/vinrobototics/vla.cpp-official/.venv-replay/bin/python eval_tasks.py [--summarize]
"""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HOME = Path.home()
OFFICIAL = HOME / "vinrobototics/vla.cpp-official"
OUT = HOME / "so101-work/results/task_eval"
STATS = OFFICIAL / "models/hf-so101-left-arm-3tasks/policy_postprocessor_step_0_unnormalizer_processor.safetensors"
TOKENIZER = ("/home/doris/.cache/huggingface/hub/models--HuggingFaceTB--SmolVLM2-500M-Instruct/"
             "snapshots/7b375e1b73b11138ff12fe22c8f2822d8fe03467")
ADDR = "tcp://127.0.0.1:15555"
STOCK = HOME / "projects/vla.cpp/build-cuda/vla-server"
VISION = HOME / "so101-work/vla.cpp-vision/build/vla-server"
GG = OFFICIAL / "models/gguf"
ROBOT = ["--flash-attn", "1", "--mm-prec", "default"]

TASKS = {  # name: (repo, revision, root, episode length)
    "task1": ("hungho77/so101-left_arm_task_red_cube_out_of_pot_into_the_orange_hollow_cube",
              "3eab5b85634d5dcd7c3d870560feebf25c4e3750", OFFICIAL / "models/replay-source-task1", 697),
    "task2": ("hungho77/so101-left_arm_task_drawer_placing_red_squre_block",
              "1bf3312f3fd1f95604a6361b778013543f158619", HOME / "so101-work/data/task2", 1196),
    "task3": ("hungho77/so101_left_arm_open_drawer_pick_red_cube_stack_on_blue_cube",
              "16943465b231465b0261dd515bed68382ee84c1f", HOME / "so101-work/data/task3", 852),
}
VARIANTS = {  # label: (server, gguf, flags, seed)
    "ref_bf16": (STOCK, GG / "smolvla-3tasks-baseline.gguf", [], 42),
    "noise_seed43": (STOCK, GG / "smolvla-3tasks-baseline.gguf", [], 43),
    "bf16_robotflags": (VISION, GG / "smolvla-3tasks-baseline.gguf", ROBOT, 42),
    "q8_0": (STOCK, GG / "smolvla-3tasks-q8_0.gguf", ROBOT, 42),
    "fq_w8a8": (VISION, GG / "smolvla-3tasks-fq-w8a8-full.gguf", ROBOT, 42),
    "fq_vit_w8a8": (VISION, HOME / "so101-work/vision/smolvla-fq-w8a8-full-vit-sq.gguf", ROBOT, 42),
}
STEPS = 20


def run(task, label):
    repo, rev, root, n = TASKS[task]
    server, gguf, flags, seed = VARIANTS[label]
    folder = OUT / task / label
    if (folder / "replay/actions.npz").exists():
        print(f"[skip] {task}/{label}", flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    stride = n // STEPS
    cmd = [str(server), "--warmup", "0", "--bind", ADDR, *flags, str(gguf)]
    (folder / "cmd.json").write_text(json.dumps({"server": cmd, "stride": stride, "seed": seed}, indent=2) + "\n")
    logpath = folder / "server.log"
    with logpath.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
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
        t0 = time.time()
        with (folder / "client.log").open("w") as client_log:
            subprocess.run([sys.executable, str(OFFICIAL / "scripts/replay_so101_quantization.py"),
                            "--server-address", ADDR, "--repo-id", repo, "--revision", rev, "--root", str(root),
                            "--tokenizer", TOKENIZER, "--steps", str(STEPS), "--stride", str(stride),
                            "--seed", str(seed), "--out", str(folder / "replay")],
                           env=env, stdout=client_log, stderr=subprocess.STDOUT, check=True, timeout=900)
        print(f"[done] {task}/{label} {time.time() - t0:.0f}s", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def metrics(q, b, mean, std):
    assert np.array_equal(b["states"], q["states"]), "state mismatch: not the same frames"
    p, r = q["predicted"], b["predicted"]
    assert p.shape == r.shape and np.isfinite(p).all()
    pn, rn = ((p - mean) / std).reshape(len(p), -1), ((r - mean) / std).reshape(len(r), -1)
    cos = (pn * rn).sum(1) / np.linalg.norm(pn, axis=1) / np.linalg.norm(rn, axis=1)
    d = np.abs(p - r)
    return {"cos_min": float(cos.min()), "arm_mean": float(d[:, :, :5].mean()),
            "arm_max": float(d[:, :, :5].max()), "grip_mean": float(d[:, :, 5].mean())}


def summarize():
    from safetensors.numpy import load_file
    st = load_file(str(STATS))
    mean, std = st["action.mean"], st["action.std"]
    rows = {}
    for task in TASKS:
        ref = OUT / task / "ref_bf16/replay/actions.npz"
        if not ref.exists():
            continue
        b = np.load(ref)
        labels = list(VARIANTS) + sorted({p.parent.parent.name for p in (OUT / task).glob("*/replay/actions.npz")} - set(VARIANTS))
        for label in labels:
            f = OUT / task / label / "replay/actions.npz"
            if label != "ref_bf16" and f.exists():
                rows.setdefault(label, {})[task] = metrics(np.load(f), b, mean, std)
    lines = ["| variant | " + " | ".join(f"{t} arm mean ° | {t} arm max ° | {t} grip" for t in TASKS) + " |",
             "|---|" + "--:|" * (3 * len(TASKS))]
    for label, per in rows.items():
        cells = []
        for t in TASKS:
            m = per.get(t)
            cells += [f"{m['arm_mean']:.3f}", f"{m['arm_max']:.2f}", f"{m['grip_mean']:.3f}"] if m else ["", "", ""]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    (OUT / "table.json").write_text(json.dumps(rows, indent=2) + "\n")
    (OUT / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--add", action="append", default=[], metavar="LABEL=GGUF",
                    help="extra variant on the vision build with robot flags; only these run if given")
    args = ap.parse_args()
    for spec in args.add:
        label, path = spec.split("=", 1)
        VARIANTS[label] = (VISION, Path(path).expanduser(), ROBOT, 42)
    if not args.summarize:
        (OFFICIAL / ".cache").mkdir(exist_ok=True)
        lock = (OFFICIAL / ".cache/gpu-check.lock").open("w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        labels = [s.split("=", 1)[0] for s in args.add] or list(VARIANTS)
        for task in TASKS:
            for label in labels:
                run(task, label)
    summarize()


if __name__ == "__main__":
    main()
