#!/usr/bin/env python3
"""Run the docs/benchmark/rtx-3060.md protocol for one model on this machine.

Screen: 2 warmups + 5 reps, one process per flag set.
Full:   3 warmups + 20 reps per process, 3 processes, for the defaults and for
        the fastest flag set (if it beats the defaults by >3% in screen and full run).
Reported: the process with the lowest mean; peak VRAM / host RSS over the 3 processes.

VRAM: on WSL2 nvidia-smi does not list per-process memory, so we sample the
GPU's total memory.used every 0.5 s and subtract the idle reading taken before
the run (the GPU must be otherwise idle).
"""
import argparse
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "build-cuda" / "vla-bench"

FLAG_SETS = {
    "defaults": [],
    "fa": ["--flash-attn", "1"],
    "mmdef": ["--mm-prec", "default"],
    "fa+mmdef": ["--flash-attn", "1", "--mm-prec", "default"],
    "bf16": ["--weight-dtype", "bf16"],
    "bf16+fa": ["--weight-dtype", "bf16", "--flash-attn", "1"],
    "f16": ["--weight-dtype", "f16"],
    "f16+fa": ["--weight-dtype", "f16", "--flash-attn", "1"],
}
LINE = re.compile(r"min ([\d.]+) ms\s+mean ([\d.]+) ms\s+p50 ([\d.]+) ms\s+p90 ([\d.]+) ms(?:\s+vision ([\d.]+) ms)?")


def smi(fields):
    out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout.strip()
    return [x.strip() for x in out.split(",")]


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop = threading.Event()
        self.rows = []

    def run(self):
        while not self.stop.is_set():
            try:
                mem, clk, temp, pw = smi("memory.used,clocks.sm,temperature.gpu,power.draw")
                self.rows.append((float(mem), float(clk), float(temp), float(pw)))
            except Exception:
                pass
            time.sleep(0.5)


def run_once(base_args, flags, warmup, reps, log):
    idle = float(smi("memory.used")[0])
    s = Sampler()
    s.start()
    cmd = [str(BENCH), *base_args, "--warmup", str(warmup), "--reps", str(reps), *flags]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.stdout.read()
    _, status, ru = os.wait4(p.pid, 0)
    s.stop.set()
    s.join()
    log.write(f"$ {' '.join(cmd)}\n{out}\n")
    log.flush()
    m = LINE.search(out)
    if os.waitstatus_to_exitcode(status) != 0 or not m:
        return {"ok": False, "cmd": cmd, "tail": out[-800:]}
    r = dict(zip(["min", "mean", "p50", "p90", "vision"], [float(x) if x else None for x in m.groups()]))
    rows = s.rows or [(idle, 0, 0, 0)]
    r.update(ok=True, vram_mib=max(x[0] for x in rows) - idle, rss_mib=ru.ru_maxrss / 1024,
             max_temp=max(x[2] for x in rows), min_clk_busy=min((x[1] for x in rows if x[3] > 30), default=None))
    return r


def full(base_args, flags, log, procs=3):
    runs = [run_once(base_args, flags, 3, 20, log) for _ in range(procs)]
    good = [r for r in runs if r["ok"]]
    if not good:
        return {"ok": False, "runs": runs}
    best = dict(min(good, key=lambda r: r["mean"]))
    best["vram_mib"] = max(r["vram_mib"] for r in good)
    best["rss_mib"] = max(r["rss_mib"] for r in good)
    best["all_means"] = [r["mean"] for r in good]
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--flag-sets", default=",".join(FLAG_SETS))
    ap.add_argument("bench_args", nargs=argparse.REMAINDER, help="after --: args for vla-bench (ckpt, images, size...)")
    a = ap.parse_args()
    base = [x for x in a.bench_args if x != "--"]
    a.out.mkdir(parents=True, exist_ok=True)
    log = open(a.out / f"{a.label}.log", "a")
    res = {"label": a.label, "bench_args": base, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "screen": {}}

    for name in a.flag_sets.split(","):
        r = run_once(base, FLAG_SETS[name], 2, 5, log)
        res["screen"][name] = r
        print(f"[screen] {name:10s} " + (f"mean {r['mean']:.1f} ms" if r["ok"] else "FAILED"), flush=True)

    ok = {k: v for k, v in res["screen"].items() if v["ok"]}
    res["full_defaults"] = full(base, [], log)
    print(f"[full] defaults mean {res['full_defaults'].get('mean')}", flush=True)
    d_screen = ok.get("defaults", {}).get("mean")
    best = min(ok, key=lambda k: ok[k]["mean"]) if ok else "defaults"
    if best != "defaults" and d_screen and ok[best]["mean"] < 0.97 * d_screen:
        r = full(base, FLAG_SETS[best], log)
        if r.get("ok") and r["mean"] < 0.97 * res["full_defaults"]["mean"]:
            res["fastest"] = {"flags": best, **r}
        print(f"[full] {best} mean {r.get('mean')}", flush=True)
    res.setdefault("fastest", {"flags": "defaults", **res["full_defaults"]})
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (a.out / f"{a.label}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("full_defaults", "fastest")}, indent=2))


if __name__ == "__main__":
    main()
