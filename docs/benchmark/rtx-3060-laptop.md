# RTX 3060 Laptop GPU (CUDA)

`vla-bench` times `predict()` in-process on synthetic inputs. It measures the
engine only: no transport, no simulator, and no claim about task success.

This report covers SmolVLA only, to compare the laptop RTX 3060 against the
desktop RTX 3060 in [rtx-3060.md](rtx-3060.md).

## Test setup

| | |
|---|---|
| Device | NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB GDDR6, Ampere (sm_86) |
| Host | Intel Core i9-12900H (14 cores: 6P + 8E, 20 threads), 15.7 GiB RAM; WSL2 sees all 20 threads and 7.6 GiB (the WSL2 default of half the RAM) |
| Power | AC power, Windows power mode "Best performance", every other application closed (see [WSL2 and background processes](#wsl2-and-background-processes)). SM clock under load 1425-1987 MHz (max 2100), peak GPU temperature 63 °C |
| OS | Ubuntu 26.04.1 LTS on WSL2 (Windows host), kernel 6.18.33.2-microsoft-standard-WSL2 |
| Driver / toolkit | 610.62 (Windows host driver) / CUDA 13.3, GCC 15.2 |
| Commit | `66d790d` (branch `research/smolvla-optimization`; runtime sources identical to `4a542ed` on `main`) |
| llama.cpp | `b11223` |
| Date | 2026-11-20 11:29 (UTC+07); flag screen over all 8 sets on 2026-11-19 14:44 |
| Build | `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release` (`GGML_NATIVE=ON`) |
| Runtime flags | defaults; the fastest flags are in the second table |
| Method | 3 warmups + 20 timed reps per process, 3 processes. The process with the lowest mean is reported, and memory is the peak over all three. |

**Peak VRAM** is the GPU's `memory.used` from `nvidia-smi`, sampled every
0.5 s, minus the idle reading taken just before the process starts (WSL2 does
not report per-process device memory, so `--query-compute-apps` is empty; the
GPU was otherwise idle). **Peak host RSS** is the process's peak resident set
(`getrusage`, via `wait4`).

## Model configuration

The checkpoint is the same file the desktop report uses. Settings not listed
are the defaults.

| Model | Checkpoint | Views | Input | Lang tokens | Action chunk | Action dim | Action head | Steps |
|---|---|--:|--:|--:|--:|--:|---|--:|
| SmolVLA | `smolvla-libero-gguf` | 2 | 512 | 16 | 50 | 7 | flow matching | 10 |

`smolvla-libero.gguf` sha256:
`6fb2d475c98b4c2cef3e27c4eff4e67b483740cbf983fff320a3b8a5e5f74fe8`.

## Latency and memory

| Model | Views | Input | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak VRAM MiB | Peak host RSS MiB |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| SmolVLA | 2 | 512 | 111.2 | 112.2 | 112.1 | 112.9 | 55.7 | 2071 | 891 |

Means of the three processes: 112.2, 112.8, 113.5 ms.

### Fastest configuration

We screen over these runtime flag sets, then re-run the fastest set under the
full protocol:

- the defaults;
- `--flash-attn` and `--mm-prec default`, alone and together;
- `--weight-dtype bf16` and `--weight-dtype f16`, each alone and with
  `--flash-attn`.

The screen runs 2 warmups and 5 reps in one process per flag set. A flag set
replaces the defaults only if its mean is more than 3% lower, both in the screen
and in the full re-run.

Flash attention and lower-precision weights can move the action chunk. Success
rates measured at the defaults therefore do not carry over to this row.

| Model | Fastest flags | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak VRAM MiB | Peak host RSS MiB | vs defaults |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| SmolVLA | `--flash-attn --mm-prec default` | 90.4 | 91.5 | 91.5 | 92.1 | 43.3 | 1235 | 827 | -18% |

Means of the three processes: 91.5, 92.2, 92.2 ms.

The screen over all eight flag sets ran on 2026-11-19 with background
processes still open (run A below); the full runs above are from the clean
run on 2026-11-20, which re-screened the two winning sets (defaults 113.4 ms,
`--flash-attn --mm-prec default` 91.8 ms).

<details><summary>Screen means (ms) per flag set (2026-11-19)</summary>

| Model | defaults | `--flash-attn` | `--mm-prec default` | `--flash-attn --mm-prec default` | `--weight-dtype bf16` | `--weight-dtype bf16 --flash-attn` | `--weight-dtype f16` | `--weight-dtype f16 --flash-attn` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| SmolVLA | 116.0 | 104.6 | 106.3 | 91.8 | 131.9 | 119.6 | 133.8 | 116.8 |

</details>

## Laptop vs desktop RTX 3060

Desktop numbers are from [rtx-3060.md](rtx-3060.md). "Non-vision" is mean
minus vision: the language prefix and the 10 flow-matching steps.

| Config | Device | min ms | mean ms | p90 ms | vision ms | non-vision ms | Peak VRAM MiB |
|---|---|--:|--:|--:|--:|--:|--:|
| defaults | desktop | 125.1 | 126.0 | 128.0 | 71.6 | 54.4 | 2038 |
| defaults | laptop | 111.2 | 112.2 | 112.9 | 55.7 | 56.5 | 2071 |
| | *laptop vs desktop* | | *-11.0%* | | *-22.2%* | *+3.9%* | |
| `--flash-attn --mm-prec default` | desktop | 91.3 | 92.7 | 94.8 | 45.4 | 47.3 | 1228 |
| `--flash-attn --mm-prec default` | laptop | 90.4 | 91.5 | 92.1 | 43.3 | 48.2 | 1235 |
| | *laptop vs desktop* | | *-1.3%* | | *-4.6%* | *+1.9%* | |

- Both machines pick the same fastest flags, and with them run at about the
  same speed (91.5 vs 92.7 ms).
- At the defaults the laptop is 11% faster, and the whole gap is in the vision
  stage (55.7 vs 71.6 ms). Outside vision the laptop is 2-4% slower, which is
  what its lower clocks would predict.
- The two runs are not at the same commit or toolchain: the desktop ran `c93ca0a`
  with CUDA 12.8 / GCC 11.4 on native Ubuntu, the laptop `66d790d` with
  CUDA 13.3 / GCC 15.2 on WSL2. The vision gap at the defaults may come from
  code or compiler changes rather than the GPU; telling them apart needs a
  rebuild at `c93ca0a`, which was not done.
- The two GPUs are close on paper: the laptop part has more CUDA cores (3840 vs
  3584) at lower clocks and power, both on a 192-bit GDDR6 bus. Its 6 GB of
  VRAM is not a constraint for SmolVLA (2.1 GB peak).

## WSL2 and background processes

WSL2 runs Linux in a VM under Windows and shares the CPU and GPU with Windows
applications, which native Ubuntu does not. To check whether that skews the
numbers, SmolVLA was measured twice:

- **Run A** (2026-11-19): normal working state; VS Code, a browser, Teams and the
  SO-101 web console with its camera worker were running.
- **Run B** (2026-11-20, the numbers reported above): every application and the
  robot console closed, Windows power mode "Best performance", 1-2 min idle
  before starting. During the run the GPU was sampled every 0.5 s
  (`nvidia-smi`) and the Windows CPU load every 1 s (`typeperf`).

| Config | Run A mean ms | Run B mean ms | Change |
|---|--:|--:|--:|
| defaults | 112.8 | 112.2 | -0.5% |
| `--flash-attn --mm-prec default` | 92.3 | 91.5 | -0.9% |

| Trace (run B) | Reading |
|---|---|
| CPU threads visible to WSL2 | 20 of 20 |
| RAM visible to WSL2 | 7.6 of 15.7 GiB (default half); the process peaks at 0.9 GiB |
| Windows CPU load, 2 min before the run | 3.6% average (max 16.9%): an idle host |
| Windows CPU load, during the run | 10.0% average (max 19.5%), the benchmark itself included (WSL2's CPU time counts in the Windows total) |
| GPU before the first process starts | 0% utilization, 210 MHz, 10 W: no other GPU user |
| GPU while busy | 1425-1987 MHz, peak 63 °C |

Closing everything moves the means by under 1%, about the spread between the
three processes of one run. WSL2 is not short of CPU or memory for this model,
and Windows background load does not measurably change SmolVLA's latency on
this machine. The traces are in
`research-notes/rtx3060-laptop-bench/results/smolvla-clean-{gpu,cpu}-trace.csv`.

## Not run

- **All other models in [rtx-3060.md](rtx-3060.md)**: not attempted; this report
  only compares SmolVLA.

## Reproducing

```bash
cmake -S . -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda -j

# one process at the defaults
./build-cuda/vla-bench --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20

# the full protocol (screen + 3 processes for the defaults and the fastest set)
python3 research-notes/rtx3060-laptop-bench/run_bench.py --label smolvla \
  --out research-notes/rtx3060-laptop-bench/results \
  -- --ckpt smolvla-libero.gguf --images 2 --size 512

# run B: only the two winning sets, with a GPU trace alongside
nvidia-smi --query-gpu=timestamp,clocks.sm,temperature.gpu,utilization.gpu,power.draw \
  --format=csv -lms 500 > trace-gpu.csv &
python3 research-notes/rtx3060-laptop-bench/run_bench.py --label smolvla-clean \
  --out research-notes/rtx3060-laptop-bench/results --flag-sets defaults,fa+mmdef \
  -- --ckpt smolvla-libero.gguf --images 2 --size 512
kill %1
# Windows side, in PowerShell: typeperf "\Processor(_Total)\% Processor Time" -si 1 -o trace-cpu.csv
```
