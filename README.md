# CBCT WebGPU vs WebGL2 Benchmark

A reproducible benchmark that compares **WebGPU** and **WebGL2** for browser-based 3D direct volume
rendering of dental cone-beam CT (CBCT).

Two ray-casting renderers are matched as closely as possible. They share the same shader logic, transfer functions,
sampling step, early ray termination and data pipeline, so the graphics API is the only variable.
The benchmark runs every condition in Chrome, records per-frame GPU times, checks that both
renderers produce the same image, and generates statistics, figures and LaTeX tables.

This code accompanies the paper *"WebGPU vs WebGL for Browser-Based 3D Volume Rendering of Dental
CBCT"* (Megat Mohd Amirul Ikmal Bin Mohd Nur, in preparation).

## Quick start (Linux)

```bash
# Requirements: python3 + python3-venv, Node.js 18+, Google Chrome, a GPU with Vulkan drivers
sudo apt install -y python3-venv python3-pip mesa-vulkan-drivers vulkan-tools

# 2-minute smoke test on a built-in synthetic jaw phantom
bash run_experiment.sh --quick

# Full experiment on ToothFairy2 volumes (about 4 hours with default settings)
bash run_experiment.sh --data ~/data/ToothFairy2/imagesTr --device my-laptop
```

`run_experiment.sh` is self-contained: it writes the code into `~/cbct-bench`, creates a Python
virtual environment, installs Playwright, checks that both APIs run on the real GPU (not a software
renderer), runs the benchmark and analyses the results. Run `bash run_experiment.sh --help` for all
options.

The same code is also in `src/` for reading and review. `run_experiment.sh` is the version that runs.

## Dataset

The benchmark uses the public **ToothFairy2** CBCT dataset (Bolelli et al., CVPR 2025):
<https://ditto.ing.unimore.it/toothfairy2/> (free registration). The scans are **not** included in this
repository; download them yourself and pass the `imagesTr` folder with `--data`. Label files are
skipped automatically.

## Experimental design

| Factor | Levels |
|---|---|
| Graphics API | WebGL2, WebGPU |
| Volume resolution | 100%, 75%, 50% |
| Sampling step | 0.5, 1.0 voxel |
| Rendering mode | Bone DVR, teeth DVR, MIP |

Each run uses a fresh browser context at a 1920×1080 canvas. It has a 2 s warm-up, then one full 360° orbit
recorded over 20 s. There are 3 repetitions, and condition order is shuffled with a fixed seed so the APIs are interleaved.

### Frame timing
- Every frame waits for the GPU before the next starts (WebGL2: 1-pixel `readPixels`; WebGPU:
  `queue.onSubmittedWorkDone()`), so frame times measure GPU work and are not capped by vsync.
- Between frames the loop yields to the browser through a `MessageChannel` task. Earlier versions used
  `setTimeout(0)`. Browsers clamp nested timeouts to at least 4 ms, and the clamp applied to the WebGL
  loop but not the WebGPU loop. The two APIs therefore had different GPU idle time per frame
  (≈4.2 ms vs ≈0.1 ms). The analysis report now prints the idle gap per API and warns if it differs by more
  than 1 ms.

## Output

Everything goes to `~/cbct-bench/results/`:

| File | Content |
|---|---|
| `summary_<device>.csv` | one row per run (frame-time median/p95/p99, FPS, time to first render, memory) |
| `raw/` | per-frame times for every run |
| `shots/` | fixed-view renders from both APIs for SSIM |
| `machine_<device>.txt`, `environment_<device>.json` | hardware, driver, browser version and flags |
| `analysis/` | `report.md`, Wilcoxon tests, SSIM, figures (`fig_*.png`) and LaTeX tables |

To combine several machines, copy their `results/` folders into one, then run
`bash run_experiment.sh --analyze-only`.

To view a volume interactively, start the server in `~/cbct-bench/web` and open
`index.html?api=webgpu&vol=<texture id>&mode=bone&interactive=1`.

## Repository layout

```
run_experiment.sh   self-contained setup + benchmark + analysis (use this)
src/                the same code, extracted for reading
  preprocess.py     NIfTI -> 8-bit 3D textures at several resolutions
  web/bench.js      matched WebGL2 (GLSL ES 3.00) and WebGPU (WGSL) ray casters + timing
  run_bench.mjs     Playwright runner for all conditions
  probe.mjs         checks that both APIs use the hardware GPU
  analyze.py        statistics, SSIM, figures, LaTeX tables
results/            published results (added after the experiment)
```

## Citation

If you use this benchmark, please cite the paper (details will be added on publication).

## License

Code: MIT (see `LICENSE`). The ToothFairy2 dataset has its own licence and is not redistributed here.
