#!/usr/bin/env bash
# =============================================================================
#  run_experiment.sh  -  WebGPU vs WebGL2 volume rendering of dental CBCT
#  Sets up, runs and analyses the full benchmark on a Linux laptop.
#
#  Quick test (synthetic phantom, about 2 minutes):
#      bash run_experiment.sh --quick
#  Real experiment with ToothFairy2 CBCT volumes (NIfTI .nii.gz):
#      bash run_experiment.sh --data ~/Downloads/ToothFairy2/imagesTr --device my-laptop
#  Only re-run the analysis:
#      bash run_experiment.sh --analyze-only
#
#  Options
#    --data DIR        folder with CBCT .nii/.nii.gz/.mha files (searched recursively)
#    --synthetic       use the built-in synthetic jaw phantom instead of real data
#    --quick           short smoke test (synthetic, 1 rep, 3 s per run)
#    --device NAME     label for this machine in the results (default: hostname)
#    --volumes N       how many volumes to use from --data (default 5)
#    --reps N          repetitions per condition (default 3)
#    --duration S      measured seconds per run (default 20)
#    --warmup S        warm-up seconds per run (default 2)
#    --size WxH        canvas size (default 1920x1080)
#    --apis "a b"      default "webgl webgpu"
#    --scales "a b"    default "1 0.75 0.5"
#    --steps "a b"     sampling step in voxels, default "0.5 1.0"
#    --modes "a b"     default "bone teeth mip"
#    --headless        run Chrome headless (NOT recommended: may fall back to a software GPU)
#    --workdir DIR     where everything is written (default ~/cbct-bench)
#    --yes             do not ask for confirmation before the long run
#    --skip-probe      skip the GPU check
#    --analyze-only    only run the analysis on existing results
#
#  Requirements: Ubuntu/Debian-like Linux, python3 (+venv), Node.js 18+, Google Chrome.
#    sudo apt install python3-venv python3-pip
#    Node 18+:  https://nodejs.org  (or: sudo apt install nodejs npm, if the version is 18+)
#    Chrome:    https://www.google.com/chrome/  (.deb)
#  Dataset: ToothFairy2 from https://ditto.ing.unimore.it/toothfairy2/ (free registration).
# =============================================================================
set -euo pipefail

DATA_DIR=""; SYNTHETIC=0; QUICK=0; DEVICE="$(hostname)"; NVOL=5; REPS=3; DURATION=20; WARMUP=2
SIZE="1920x1080"; APIS="webgl webgpu"; SCALES="1 0.75 0.5"; STEPS="0.5 1.0"; MODES="bone teeth mip"
HEADLESS=0; WORKDIR="$HOME/cbct-bench"; YES=0; PROBE=1; ANALYZE_ONLY=0; PORT=8765

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data) DATA_DIR="$(realpath "$2")"; shift 2;;
    --synthetic) SYNTHETIC=1; shift;;
    --quick) QUICK=1; shift;;
    --device) DEVICE="$2"; shift 2;;
    --volumes) NVOL="$2"; shift 2;;
    --reps) REPS="$2"; shift 2;;
    --duration) DURATION="$2"; shift 2;;
    --warmup) WARMUP="$2"; shift 2;;
    --size) SIZE="$2"; shift 2;;
    --apis) APIS="$2"; shift 2;;
    --scales) SCALES="$2"; shift 2;;
    --steps) STEPS="$2"; shift 2;;
    --modes) MODES="$2"; shift 2;;
    --headless) HEADLESS=1; shift;;
    --workdir) WORKDIR="$2"; shift 2;;
    --yes|-y) YES=1; shift;;
    --skip-probe) PROBE=0; shift;;
    --analyze-only) ANALYZE_ONLY=1; shift;;
    -h|--help) sed -n '2,40p' "$0"; exit 0;;
    *) echo "Unknown option: $1 (see --help)"; exit 1;;
  esac
done
DEVICE="${DEVICE//[^A-Za-z0-9.-]/-}"   # safe for file names
if [[ $QUICK -eq 1 ]]; then
  if [[ -z "$DATA_DIR" ]]; then SYNTHETIC=1; fi
  NVOL=1; REPS=1; DURATION=3; WARMUP=1; SCALES="0.5"; STEPS="1.0"; MODES="bone mip"; SIZE="1280x720"; YES=1
fi
WIDTH="${SIZE%x*}"; HEIGHT="${SIZE#*x}"

c_ok="\033[32m"; c_warn="\033[33m"; c_err="\033[31m"; c_off="\033[0m"
say()  { echo -e "${c_ok}==>${c_off} $*"; }
warn() { echo -e "${c_warn}!! $*${c_off}"; }
die()  { echo -e "${c_err}ERROR: $*${c_off}"; exit 1; }

mkdir -p "$WORKDIR/web/data" "$WORKDIR/results"
cd "$WORKDIR"

# ----------------------------------------------------------------------------- files
write_files() {
cat > 'preprocess.py' <<'__CBCT_EOF__'
#!/usr/bin/env python3
"""Convert CBCT NIfTI volumes into raw 8-bit textures for the browser benchmark.

Output per volume and scale (in OUT_DIR):
  <name>_s<scale>.raw   uint8, x fastest (index = x + X*(y + Y*z))
  <name>_s<scale>.json  {"dims":[X,Y,Z], "spacing":[sx,sy,sz], ...}
plus volumes.json listing every prepared volume.

Usage:
  python3 preprocess.py --in DIR_WITH_NII --out web/data --scales 1.0 0.75 0.5 --max 10
  python3 preprocess.py --synthetic --out web/data --scales 1.0 0.5
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy import ndimage

# Hounsfield window mapped to 0..255. CBCT "HU" is only approximate, so the
# window is wide; the renderer's transfer functions work on the normalised value.
HU_MIN, HU_MAX = -1000.0, 3000.0


def to_uint8(vol):
    v = (vol.astype(np.float32) - HU_MIN) / (HU_MAX - HU_MIN)
    return (np.clip(v, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def resample(vol, scale):
    if abs(scale - 1.0) < 1e-6:
        return vol
    # order=1 (trilinear) after a light pre-filter approximates box downsampling
    sm = ndimage.uniform_filter(vol.astype(np.float32), size=max(1, round(1 / scale)))
    return ndimage.zoom(sm, scale, order=1, mode="nearest")


def synthetic_phantom(shape=(320, 320, 200)):
    """Jaw-like phantom: soft-tissue ellipsoid, a U-shaped bone arch, 'teeth'
    cylinders of higher density and one metal-like implant. Values in HU."""
    X, Y, Z = shape
    x, y, z = np.meshgrid(np.linspace(-1, 1, X), np.linspace(-1, 1, Y),
                          np.linspace(-1, 1, Z), indexing="ij")
    vol = np.full(shape, -1000.0, np.float32)
    vol[(x / 0.9) ** 2 + (y / 0.85) ** 2 + (z / 0.95) ** 2 < 1] = 40.0  # soft tissue
    r = np.sqrt(x ** 2 + (y + 0.2) ** 2)
    arch = (np.abs(r - 0.55) < 0.12) & (y > -0.45) & (np.abs(z) < 0.35)
    vol[arch] = 1200.0  # bone
    for i in range(14):  # teeth along the arch
        a = np.pi * (0.08 + 0.84 * i / 13)
        cx, cy = 0.55 * np.cos(a), 0.55 * np.sin(a) - 0.2
        tooth = ((x - cx) ** 2 + (y - cy) ** 2 < 0.05 ** 2) & (z > 0.1) & (z < 0.6)
        vol[tooth] = 2200.0
    implant = ((x - 0.0) ** 2 + (y - 0.35) ** 2 < 0.025 ** 2) & (z > -0.2) & (z < 0.4)
    vol[implant] = 3000.0
    rng = np.random.default_rng(0)
    vol += rng.normal(0, 30, shape).astype(np.float32)  # CBCT-like noise
    return vol, (0.3, 0.3, 0.3)


def load_volume(path):
    """Return (array indexed [x, y, z] in HU, spacing (sx, sy, sz) in mm).
    NIfTI via nibabel; MetaImage (.mha/.mhd, used by ToothFairy2 nnU-Net
    releases) and NRRD via SimpleITK."""
    low = path.lower()
    if low.endswith((".nii", ".nii.gz")):
        import nibabel as nib
        img = nib.load(path)
        vol = np.asarray(img.dataobj, dtype=np.float32)
        if vol.ndim == 4:
            vol = vol[..., 0]
        return vol, tuple(float(z) for z in img.header.get_zooms()[:3])
    import SimpleITK as sitk
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img).astype(np.float32)  # [z, y, x]
    if arr.ndim == 4:
        arr = arr[..., 0]
    return arr.transpose(2, 1, 0), tuple(float(z) for z in img.GetSpacing()[:3])


def save(out_dir, name, vol, spacing, scale, src):
    u8 = to_uint8(vol)
    X, Y, Z = u8.shape
    base = f"{name}_s{scale:g}"
    # (X,Y,Z) array -> C-order bytes with x fastest
    u8.transpose(2, 1, 0).copy(order="C").tofile(os.path.join(out_dir, base + ".raw"))
    sp = [float(s) / scale for s in spacing]
    meta = {"id": base, "volume": name, "scale": scale, "dims": [X, Y, Z],
            "spacing": sp, "bytes": int(u8.nbytes), "source": src}
    with open(os.path.join(out_dir, base + ".json"), "w") as f:
        json.dump(meta, f)
    print(f"  {base}: {X}x{Y}x{Z} ({u8.nbytes / 1e6:.1f} MB)")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", help="folder with .nii/.nii.gz/.mha CBCT volumes (searched recursively)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scales", nargs="+", type=float, default=[1.0, 0.75, 0.5])
    ap.add_argument("--max", type=int, default=10, help="max number of volumes")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    metas = []

    if a.synthetic:
        print("Generating synthetic jaw phantom")
        vol, sp = synthetic_phantom()
        for s in a.scales:
            metas.append(save(a.out, "phantom", resample(vol, s), sp, s, "synthetic"))
    else:
        exts = ("*.nii", "*.nii.gz", "*.mha", "*.mhd", "*.nrrd")
        files = sorted({f for e in exts
                        for f in glob.glob(os.path.join(a.inp, "**", e), recursive=True)})
        # ToothFairy folders also hold label maps; keep only image volumes
        files = [f for f in files if not any(k in os.path.relpath(f, a.inp).lower()
                                             for k in ("label", "seg", "mask"))]
        if not files:
            sys.exit(f"No .nii/.nii.gz/.mha/.mhd/.nrrd volumes found under {a.inp}")
        # spread the selection across the sorted list (different sizes/scanners)
        if len(files) > a.max:
            idx = np.linspace(0, len(files) - 1, a.max).round().astype(int)
            files = [files[i] for i in idx]
        for f in files:
            name = os.path.basename(f).split(".")[0].replace(" ", "_")
            print(f"Loading {f}")
            vol, sp = load_volume(f)
            for s in a.scales:
                metas.append(save(a.out, name, resample(vol, s), sp, s, os.path.basename(f)))

    with open(os.path.join(a.out, "volumes.json"), "w") as f:
        json.dump(metas, f, indent=1)
    print(f"Prepared {len(metas)} textures in {a.out}")


if __name__ == "__main__":
    main()
__CBCT_EOF__
cat > 'analyze.py' <<'__CBCT_EOF__'
#!/usr/bin/env python3
"""Analyse benchmark results: statistics, SSIM, figures and LaTeX tables.

Reads results/summary_<device>.csv (all devices) (+ raw/ and shots/), writes into results/analysis/:
  conditions.csv     per-condition aggregates (median over repetitions)
  paired.csv         WebGL vs WebGPU per matched condition
  tests.csv          Wilcoxon signed-rank test per device and render mode
  ssim.csv           image fidelity WebGPU vs WebGL
  fig_fps_scale.png  fig_frametime_box.png  fig_speedup.png
  table_results.tex  table_ssim.tex   (paste into the IEEE paper)
  report.md          plain summary
Usage: python3 analyze.py [results_dir]
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

R = sys.argv[1] if len(sys.argv) > 1 else "results"
A = os.path.join(R, "analysis")
os.makedirs(A, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "figure.dpi": 200,
                     "axes.spines.top": False, "axes.spines.right": False})
COL = {"webgl": "#4C72B0", "webgpu": "#DD8452"}
LBL = {"webgl": "WebGL2", "webgpu": "WebGPU"}
COLW = 3.5  # IEEE single column width (inches)

files = sorted(glob.glob(os.path.join(R, "summary*.csv")))
if not files:
    sys.exit(f"No summary*.csv in {R}")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
fail = df[df["error"].notna() & (df["error"].astype(str) != "")]
ok = df[df["frames"].notna()].copy()
if ok.empty:
    sys.exit("No successful runs in the summary files. Check the 'error' column.")
out = []
out.append(f"# CBCT WebGL2 vs WebGPU benchmark report\n")
out.append(f"Runs: {len(df)} total, {len(ok)} successful, {len(fail)} failed.\n")
if len(fail):
    out.append("Failures by API: " + ", ".join(f"{k}: {v}" for k, v in fail.groupby('api').size().items()) +
               f". First error: `{fail['error'].iloc[0]}`\n")

keys = ["device", "api", "volume", "texture", "scale", "step", "mode"]
cond = ok.groupby(keys).agg(
    gpu=("gpu", "first"), dims=("dims", "first"), reps=("rep", "count"),
    fps=("fps_median", "median"), ft_med=("ft_median_ms", "median"), ft_p95=("ft_p95_ms", "median"),
    ttfr=("ttfr_ms", "median"), first_frame=("first_frame_ms", "median"), tex_mb=("tex_mb", "first"),
    rep_cv=("fps_median", lambda x: float(np.std(x, ddof=1) / np.mean(x)) if len(x) > 1 else np.nan),
).reset_index()
cond["interactive"] = cond["fps"] >= 30
cond.to_csv(os.path.join(A, "conditions.csv"), index=False)

# ---- paired comparison ----
pk = ["device", "volume", "texture", "scale", "step", "mode"]
piv = cond.pivot_table(index=pk, columns="api", values=["ft_med", "ft_p95", "fps", "ttfr"]).dropna()
paired = None
if ("ft_med", "webgl") in piv.columns and ("ft_med", "webgpu") in piv.columns:
    paired = pd.DataFrame({
        "webgl_fps": piv[("fps", "webgl")], "webgpu_fps": piv[("fps", "webgpu")],
        "webgl_ft_ms": piv[("ft_med", "webgl")], "webgpu_ft_ms": piv[("ft_med", "webgpu")],
        "webgl_p95_ms": piv[("ft_p95", "webgl")], "webgpu_p95_ms": piv[("ft_p95", "webgpu")],
        "webgl_ttfr_ms": piv[("ttfr", "webgl")], "webgpu_ttfr_ms": piv[("ttfr", "webgpu")],
    }).reset_index()
    paired["speedup"] = paired["webgl_ft_ms"] / paired["webgpu_ft_ms"]  # >1 means WebGPU faster
    paired.to_csv(os.path.join(A, "paired.csv"), index=False)

def wilcoxon(a, b):
    d = np.asarray(a) - np.asarray(b)
    n = int(np.sum(d != 0))
    if n < 2:
        return np.nan, np.nan, n
    p = stats.wilcoxon(a, b).pvalue
    r = d[d != 0]; ranks = stats.rankdata(np.abs(r))
    rbc = (ranks[r > 0].sum() - ranks[r < 0].sum()) / ranks.sum()  # rank-biserial correlation
    return p, rbc, n

tests = []
if paired is not None:
    for (dev, mode), g in list(paired.groupby(["device", "mode"])) + [((d, "all"), g) for d, g in paired.groupby("device")]:
        p, rbc, n = wilcoxon(g["webgl_ft_ms"], g["webgpu_ft_ms"])
        tests.append({"device": dev, "mode": mode, "pairs": len(g),
                      "webgl_fps_median": g["webgl_fps"].median(), "webgpu_fps_median": g["webgpu_fps"].median(),
                      "speedup_geomean": float(np.exp(np.log(g["speedup"]).mean())),
                      "webgpu_faster_pct": float((g["speedup"] > 1).mean() * 100),
                      "wilcoxon_p": p, "rank_biserial": rbc})
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(A, "tests.csv"), index=False)
    out.append("\n## WebGL2 vs WebGPU (frame time, paired by condition)\n")
    out.append("speedup = WebGL frame time / WebGPU frame time (above 1 = WebGPU faster)\n")
    out.append(tests.round(4).to_markdown(index=False))

# ---- idle time between frames (should be similar for both APIs) ----
ok["gap_ms"] = 1000 / ok["fps_wall"] - ok["ft_mean_ms"]
gap = ok.groupby(["device", "api"])["gap_ms"].median().unstack("api").round(2)
out.append("\n\n## Median idle time between frames (ms); should be similar for both APIs\n")
out.append(gap.to_markdown())
if gap.shape[1] == 2 and (gap.max(axis=1) - gap.min(axis=1)).max() > 1.0:
    out.append("\nWARNING: idle gap differs by more than 1 ms between APIs; the comparison is biased.\n")

# ---- interactive threshold ----
thr = cond.groupby(["device", "api", "scale", "mode"])["interactive"].mean().unstack("api").round(2)
out.append("\n\n## Share of conditions at 30 FPS or more\n")
out.append(thr.to_markdown())

# ---- SSIM ----
ssim_rows = []
try:
    from skimage.io import imread
    from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr
    for f in sorted(glob.glob(os.path.join(R, "shots", "*_webgl_*.png"))):
        g = f.replace("_webgl_", "_webgpu_")
        if not os.path.exists(g):
            continue
        a, b = imread(f)[..., :3], imread(g)[..., :3]
        if a.shape != b.shape:
            continue
        m = re.search(r"_webgl_(.+)_st([\d.]+)_(\w+)_a(\d+)\.png$", os.path.basename(f))
        ssim_rows.append({"device": os.path.basename(f).split("_webgl_")[0], "texture": m.group(1),
                          "step": float(m.group(2)), "mode": m.group(3), "angle": int(m.group(4)),
                          "ssim": ssim(a, b, channel_axis=2, data_range=255),
                          "psnr": psnr(a, b, data_range=255)})
except ImportError:
    pass
if ssim_rows:
    ss = pd.DataFrame(ssim_rows)
    ss.to_csv(os.path.join(A, "ssim.csv"), index=False)
    sm = ss.groupby("mode").agg(ssim_mean=("ssim", "mean"), ssim_min=("ssim", "min"),
                                psnr_mean=("psnr", lambda x: np.mean(np.clip(x, 0, 99)))).reset_index()
    out.append("\n\n## Image fidelity, WebGPU vs WebGL2\n")
    out.append(sm.round(4).to_markdown(index=False))
    with open(os.path.join(A, "table_ssim.tex"), "w") as f:
        f.write("\\begin{table}[t]\n\\centering\n\\caption{Image fidelity of WebGPU against WebGL2 renders}\n"
                "\\label{tab:ssim}\n\\begin{tabular}{lccc}\n\\toprule\n"
                "Mode & Mean SSIM & Min SSIM & Mean PSNR (dB) \\\\\n\\midrule\n")
        for _, r in sm.iterrows():
            f.write(f"{r['mode'].upper() if r['mode']=='mip' else r['mode'].capitalize()} & {r.ssim_mean:.4f} & "
                    f"{r.ssim_min:.4f} & {r.psnr_mean:.1f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# ---- figures ----
modes = [m for m in ["bone", "teeth", "mip"] if m in set(cond["mode"])]
devices = sorted(cond["device"].unique())
for dev in devices:
    c = cond[cond["device"] == dev]
    fig, axs = plt.subplots(1, len(modes), figsize=(COLW * 2, 2.0), sharey=True, squeeze=False)
    for ax, mode in zip(axs[0], modes):
        for api in ["webgl", "webgpu"]:
            for step, ls in zip(sorted(c["step"].unique()), ["-", "--", ":"]):
                g = c[(c["api"] == api) & (c["mode"] == mode) & (c["step"] == step)]
                if g.empty:
                    continue
                gg = g.groupby("scale")["fps"].median()
                ax.plot(gg.index * 100, gg.values, ls, marker="o", ms=3, color=COL[api],
                        label=f"{LBL[api]}, step {step:g}")
        ax.axhline(30, color="0.6", lw=0.6, ls=":")
        ax.set_title(mode.upper() if mode == "mip" else mode.capitalize())
        ax.set_xlabel("Volume resolution (%)")
    axs[0][0].set_ylabel("Median FPS")
    axs[0][-1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(A, f"fig_fps_scale_{dev}.png"))
    plt.close(fig)

# per-frame time distribution, full resolution, finest step
rows = []
for f in glob.glob(os.path.join(R, "raw", "*.json")):
    j = json.load(open(f))
    if not j.get("ok"):
        continue
    dev = os.path.basename(f).split(f"_{j['api']}_")[0]
    rows.append((dev, j["api"], j["vol"], j["mode"], float(j["step"]), np.array(j["frameTimes"])))
if rows:
    smin = min(r[4] for r in rows)
    smax_tex = set(cond.loc[cond["scale"] == cond["scale"].max(), "texture"])
    fig, ax = plt.subplots(figsize=(COLW, 2.2))
    data, cols, positions, ticks, tl, gx = [], [], [], [], [], 0
    for dev in devices:
        for mode in modes:
            got = False
            for k, api in enumerate(["webgl", "webgpu"]):
                ft = [r[5] for r in rows if r[0] == dev and r[1] == api and r[3] == mode and r[4] == smin
                      and r[2] in smax_tex]
                if ft:
                    data.append(np.concatenate(ft)); cols.append(COL[api]); positions.append(gx + k); got = True
            if got:
                ticks.append(gx + 0.5); tl.append(f"{mode}\n{dev}" if len(devices) > 1 else mode)
                gx += 3
    if data:
        bp = ax.boxplot(data, positions=positions, widths=0.8, showfliers=False, patch_artist=True,
                        medianprops={"color": "k", "lw": 0.8})
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c); patch.set_alpha(0.8)
        ax.set_xticks(ticks); ax.set_xticklabels(tl)
        ax.set_ylabel("Frame time (ms)")
        ax.set_title(f"Per-frame times, largest volume, step {smin:g}", fontsize=8)
        ax.legend([plt.Rectangle((0, 0), 1, 1, fc=COL[a], alpha=0.8) for a in COL], [LBL[a] for a in COL],
                  fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(A, "fig_frametime_box.png"))
    plt.close(fig)

if paired is not None and not paired.empty:
    g = paired.groupby(["device", "mode"])["speedup"].apply(lambda x: float(np.exp(np.log(x).mean()))).unstack("mode")
    fig, ax = plt.subplots(figsize=(COLW, 1.9))
    w = 0.8 / max(1, len(g.columns))
    for i, mode in enumerate(g.columns):
        ax.bar(np.arange(len(g)) + i * w, g[mode].values, w, label=mode)
    ax.axhline(1, color="k", lw=0.6)
    ax.set_xticks(np.arange(len(g)) + w * (len(g.columns) - 1) / 2)
    ax.set_xticklabels(g.index, rotation=20, ha="right")
    ax.set_ylabel("Speedup (WebGL / WebGPU time)")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(A, "fig_speedup.png"))
    plt.close(fig)

# ---- LaTeX results table ----
if isinstance(tests, pd.DataFrame) and len(tests):
    with open(os.path.join(A, "table_results.tex"), "w") as f:
        f.write("\\begin{table}[t]\n\\centering\n\\caption{Median FPS and WebGPU speedup per device and mode}\n"
                "\\label{tab:results}\n\\begin{tabular}{llrrrr}\n\\toprule\n"
                "Device & Mode & WebGL2 & WebGPU & Speedup & $p$ \\\\\n\\midrule\n")
        for _, r in tests.iterrows():
            p = "--" if pd.isna(r.wilcoxon_p) else ("$<$0.001" if r.wilcoxon_p < 0.001 else f"{r.wilcoxon_p:.3f}")
            f.write(f"{str(r.device).replace('_', '-')} & {r['mode']} & {r.webgl_fps_median:.1f} & "
                    f"{r.webgpu_fps_median:.1f} & {r.speedup_geomean:.2f}$\\times$ & {p} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

with open(os.path.join(A, "report.md"), "w") as f:
    f.write("\n".join(out) + "\n")
print("\n".join(out))
print(f"\nAnalysis written to {A}/")
__CBCT_EOF__
cat > 'run_bench.mjs' <<'__CBCT_EOF__'
// Drives Chrome through every benchmark condition and saves the results.
// Environment variables (all optional):
//   BASE_URL   http://127.0.0.1:8765      DURATION 30     WARMUP 3     REPS 5
//   APIS "webgl webgpu"   STEPS "0.5 1.0"   MODES "bone teeth mip"   SCALES "1 0.75 0.5"
//   WIDTH 1920  HEIGHT 1080   HEADLESS 0   CHROME_PATH (auto)   CHROME_FLAGS (extra)
//   DEVICE_LABEL (name for this machine in the results)   OUT results
import { chromium } from "playwright";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";

const E = process.env;
const list = (v, d) => (v || d).split(/[ ,]+/).filter(Boolean);
const cfg = {
  base: E.BASE_URL || "http://127.0.0.1:8765",
  dur: +(E.DURATION || 30), warmup: +(E.WARMUP || 3), reps: +(E.REPS || 5),
  apis: list(E.APIS, "webgl webgpu"), steps: list(E.STEPS, "0.5 1.0"),
  modes: list(E.MODES, "bone teeth mip"), scales: list(E.SCALES, "1 0.75 0.5").map(Number),
  w: +(E.WIDTH || 1920), h: +(E.HEIGHT || 1080),
  headless: E.HEADLESS === "1", out: E.OUT || "results",
  device: E.DEVICE_LABEL || os.hostname(),
};

// Linux Chrome needs these to expose WebGPU (Vulkan) and to ignore GPU blocklists.
const flags = [
  "--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPUDeveloperFeatures",
  "--ignore-gpu-blocklist", "--enable-gpu-rasterization",
  "--disable-gpu-vsync", "--disable-frame-rate-limit",
  "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
  "--disable-backgrounding-occluded-windows",
  ...list(E.CHROME_FLAGS, ""),
];

function findChrome() {
  if (E.CHROME_PATH) return E.CHROME_PATH;
  for (const p of ["/usr/bin/google-chrome-stable", "/usr/bin/google-chrome", "/opt/google/chrome/chrome",
    "/usr/bin/chromium", "/usr/bin/chromium-browser", "/snap/bin/chromium"]) if (fs.existsSync(p)) return p;
  return undefined; // fall back to Playwright's bundled Chromium
}

const stats = (a) => {
  const s = [...a].sort((x, y) => x - y), q = (p) => s[Math.min(s.length - 1, Math.floor(p * (s.length - 1)))];
  const mean = s.reduce((x, y) => x + y, 0) / s.length;
  const sd = Math.sqrt(s.reduce((x, y) => x + (y - mean) ** 2, 0) / Math.max(1, s.length - 1));
  return { median: q(0.5), p95: q(0.95), p99: q(0.99), mean, sd };
};

const main = async () => {
  const volumes = JSON.parse(fs.readFileSync("web/data/volumes.json", "utf8"))
    .filter(v => cfg.scales.some(s => Math.abs(s - v.scale) < 1e-6));
  if (!volumes.length) throw new Error("No prepared volumes match SCALES; run preprocessing first.");
  const raw = path.join(cfg.out, "raw"), shots = path.join(cfg.out, "shots");
  fs.mkdirSync(raw, { recursive: true }); fs.mkdirSync(shots, { recursive: true });
  const csvPath = path.join(cfg.out, `summary_${cfg.device}.csv`);
  const header = "device,gpu,api,volume,texture,scale,dims,step,mode,rep,frames,fps_wall,ft_median_ms,ft_p95_ms,ft_p99_ms,ft_mean_ms,ft_sd_ms,fps_median,ttfr_ms,first_frame_ms,fetch_ms,tex_mb,js_heap_mb,error\n";
  if (!fs.existsSync(csvPath)) fs.writeFileSync(csvPath, header);

  const exe = findChrome();
  console.log(`Chrome: ${exe || "Playwright bundled Chromium"}  headless=${cfg.headless}`);
  const browser = await chromium.launch({ executablePath: exe, headless: cfg.headless, args: flags });
  const env = { device: cfg.device, os: `${os.type()} ${os.release()}`, cpu: os.cpus()[0]?.model,
    ramGB: Math.round(os.totalmem() / 1e9), browser: browser.version(), flags, cfg, started: new Date().toISOString() };
  fs.writeFileSync(path.join(cfg.out, `environment_${cfg.device}.json`), JSON.stringify(env, null, 1));

  const conds = [];
  for (const v of volumes) for (const step of cfg.steps) for (const mode of cfg.modes) for (const api of cfg.apis)
    conds.push({ v, step, mode, api });
  // Interleave APIs and shuffle order per repetition to spread thermal/drift effects.
  let seed = 42; const rnd = () => (seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31;
  const total = conds.length * cfg.reps; let n = 0;
  const t0 = Date.now();

  for (let rep = 1; rep <= cfg.reps; rep++) {
    const order = [...conds].sort(() => rnd() - 0.5);
    for (const c of order) {
      n++;
      const tag = `${cfg.device}_${c.api}_${c.v.id}_st${c.step}_${c.mode}`;
      const url = `${cfg.base}/index.html?api=${c.api}&vol=${c.v.id}&step=${c.step}&mode=${c.mode}` +
        `&w=${cfg.w}&h=${cfg.h}&dur=${cfg.dur}&warmup=${cfg.warmup}`;
      const ctx = await browser.newContext({ viewport: { width: cfg.w, height: cfg.h }, deviceScaleFactor: 1 });
      const page = await ctx.newPage();
      page.on("console", m => { if (m.type() === "error") console.log("   [page]", m.text()); });
      let res;
      try {
        await page.goto(url);
        await page.waitForFunction(() => window.__result, null, { timeout: (cfg.dur + cfg.warmup + 120) * 1000, polling: 500 });
        res = await page.evaluate(() => window.__result);
        if (res.ok && rep === 1) { // fixed views for image-quality comparison (SSIM)
          for (const deg of [0, 90]) {
            const url64 = await page.evaluate(d => window.captureView(d), deg);
            fs.writeFileSync(path.join(shots, `${tag}_a${deg}.png`), Buffer.from(url64.split(",")[1], "base64"));
          }
        }
      } catch (e) { res = { ok: false, error: String(e.message).split("\n")[0] }; }
      await ctx.close();

      const eta = ((Date.now() - t0) / n) * (total - n) / 60000;
      const row = [cfg.device, `"${(res.gpu || "").replace(/"/g, "'")}"`, c.api, c.v.volume, c.v.id, c.v.scale,
        c.v.dims.join("x"), c.step, c.mode, rep];
      if (res.ok) {
        const s = stats(res.frameTimes);
        fs.writeFileSync(path.join(raw, `${tag}_r${rep}.json`), JSON.stringify(res));
        row.push(res.frames, res.fpsWall.toFixed(2), s.median.toFixed(3), s.p95.toFixed(3), s.p99.toFixed(3),
          s.mean.toFixed(3), s.sd.toFixed(3), (1000 / s.median).toFixed(2), res.ttfrMs.toFixed(1),
          res.firstFrameMs.toFixed(1), res.fetchMs.toFixed(1), (res.texBytes / 1e6).toFixed(2),
          res.jsHeapMB == null ? "" : res.jsHeapMB.toFixed(1), "");
        console.log(`[${n}/${total}] ${c.api.padEnd(6)} ${c.v.id} step ${c.step} ${c.mode.padEnd(5)} rep ${rep}: ` +
          `${(1000 / s.median).toFixed(1)} FPS (p95 ${s.p95.toFixed(1)} ms)  ETA ${eta.toFixed(0)} min`);
      } else {
        row.push(...Array(13).fill(""), `"${(res.error || "").replace(/"/g, "'")}"`);
        console.log(`[${n}/${total}] ${c.api} ${c.v.id} ${c.mode} rep ${rep}: FAILED - ${res.error}`);
      }
      fs.appendFileSync(csvPath, row.join(",") + "\n");
    }
  }
  await browser.close();
  console.log(`Done. Results in ${csvPath}`);
};

main().catch(e => { console.error(e); process.exit(1); });
__CBCT_EOF__
cat > 'probe.mjs' <<'__CBCT_EOF__'
// Quick check: does Chrome on this machine run both renderers on the real GPU?
import { chromium } from "playwright";
import fs from "node:fs";

const E = process.env;
const list = (v) => (v || "").split(/[ ,]+/).filter(Boolean);
const flags = ["--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPUDeveloperFeatures", "--ignore-gpu-blocklist",
  "--enable-gpu-rasterization", "--disable-gpu-vsync", "--disable-frame-rate-limit", ...list(E.CHROME_FLAGS)];
const exe = E.CHROME_PATH || ["/usr/bin/google-chrome-stable", "/usr/bin/google-chrome", "/opt/google/chrome/chrome",
  "/usr/bin/chromium", "/usr/bin/chromium-browser", "/snap/bin/chromium"].find(p => fs.existsSync(p));
const vols = JSON.parse(fs.readFileSync("web/data/volumes.json", "utf8"));
const v = vols.reduce((a, b) => (a.bytes <= b.bytes ? a : b));
const browser = await chromium.launch({ executablePath: exe, headless: E.HEADLESS === "1", args: flags });
console.log(`Browser: ${exe || "Playwright Chromium"} ${browser.version()}`);
let bad = 0;
for (const api of ["webgl", "webgpu"]) {
  const page = await browser.newPage({ viewport: { width: 640, height: 360 } });
  await page.goto(`${E.BASE_URL || "http://127.0.0.1:8765"}/index.html?api=${api}&vol=${v.id}&step=1&mode=bone&w=640&h=360&dur=1&warmup=0.2`);
  const r = await page.waitForFunction(() => window.__result, null, { timeout: 60000 }).then(h => h.jsonValue())
    .catch(e => ({ ok: false, error: e.message }));
  const soft = /swiftshader|llvmpipe|software|basic render/i.test(r.gpu || "");
  if (!r.ok || soft) bad++;
  console.log(`  ${api.padEnd(6)} ${r.ok ? "OK " : "FAIL"} ${r.ok ? `${r.gpu}  (${r.fpsWall.toFixed(0)} FPS at 640x360)` : r.error}` +
    (soft ? "   <-- SOFTWARE renderer, results would not reflect your GPU" : ""));
  await page.close();
}
await browser.close();
process.exit(bad ? 2 : 0);
__CBCT_EOF__
cat > 'web/index.html' <<'__CBCT_EOF__'
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<link rel="icon" href="data:,">
<title>CBCT WebGL2 vs WebGPU benchmark</title>
<style>
  html, body { margin: 0; background: #000; overflow: hidden; }
  canvas { display: block; }
  #hud { position: fixed; top: 4px; left: 6px; color: #8f8; font: 12px monospace; pointer-events: none; }
</style>
</head>
<body>
<canvas id="c"></canvas>
<div id="hud"></div>
<script type="module" src="bench.js"></script>
</body>
</html>
__CBCT_EOF__
cat > 'web/bench.js' <<'__CBCT_EOF__'
// CBCT direct volume rendering benchmark: WebGL2 vs WebGPU.
// Both back ends run the same fragment-shader ray caster (same transfer
// functions, step size, early ray termination, gradient shading), so the
// graphics API is the only difference.
//
// URL parameters:
//   api=webgl|webgpu  vol=<texture id, e.g. phantom_s1>  step=<voxels, e.g. 0.5>
//   mode=bone|teeth|mip  w=<px> h=<px>  dur=<seconds>  warmup=<seconds>
//   interactive=1  (free orbit with the mouse, no timing)
//
// Timing: every frame is synchronised with the GPU before the next one
// (WebGL: 1-pixel readPixels, WebGPU: queue.onSubmittedWorkDone), so frame
// times measure real GPU work and are not capped by the display's vsync.

const P = new URLSearchParams(location.search);
const cfg = {
  api: P.get("api") || "webgl",
  vol: P.get("vol") || "phantom_s1",
  step: parseFloat(P.get("step") || "0.5"),
  mode: P.get("mode") || "bone",
  w: parseInt(P.get("w") || "1920"),
  h: parseInt(P.get("h") || "1080"),
  dur: parseFloat(P.get("dur") || "30"),
  warmup: parseFloat(P.get("warmup") || "3"),
  interactive: P.get("interactive") === "1",
};
const MODES = { mip: 0, bone: 1, teeth: 2 };
// [lo, hi, opacity] on the 0..1 value scale (HU -1000..3000 mapped to 0..1)
const TF = { mip: [0, 1, 1], bone: [0.38, 0.55, 0.06], teeth: [0.6, 0.75, 0.10] };
const MAX_STEPS = 4096;

const hud = document.getElementById("hud");
const canvas = document.getElementById("c");
canvas.width = cfg.w; canvas.height = cfg.h;
canvas.style.width = cfg.w + "px"; canvas.style.height = cfg.h + "px";
const T0 = performance.now();

// ---------- small matrix helpers (column-major, like GL/WGSL) ----------
function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
}
function lookAt(e, c, up) {
  let zx = e[0] - c[0], zy = e[1] - c[1], zz = e[2] - c[2];
  let l = Math.hypot(zx, zy, zz); zx /= l; zy /= l; zz /= l;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  l = Math.hypot(xx, xy, xz); xx /= l; xy /= l; xz /= l;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  return [xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
    -(xx * e[0] + xy * e[1] + xz * e[2]), -(yx * e[0] + yy * e[1] + yz * e[2]), -(zx * e[0] + zy * e[1] + zz * e[2]), 1];
}
function mul(a, b) {
  const o = new Array(16).fill(0);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
    for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return o;
}
function invert(m) {
  const inv = new Array(16);
  inv[0] = m[5]*m[10]*m[15]-m[5]*m[11]*m[14]-m[9]*m[6]*m[15]+m[9]*m[7]*m[14]+m[13]*m[6]*m[11]-m[13]*m[7]*m[10];
  inv[4] = -m[4]*m[10]*m[15]+m[4]*m[11]*m[14]+m[8]*m[6]*m[15]-m[8]*m[7]*m[14]-m[12]*m[6]*m[11]+m[12]*m[7]*m[10];
  inv[8] = m[4]*m[9]*m[15]-m[4]*m[11]*m[13]-m[8]*m[5]*m[15]+m[8]*m[7]*m[13]+m[12]*m[5]*m[11]-m[12]*m[7]*m[9];
  inv[12] = -m[4]*m[9]*m[14]+m[4]*m[10]*m[13]+m[8]*m[5]*m[14]-m[8]*m[6]*m[13]-m[12]*m[5]*m[10]+m[12]*m[6]*m[9];
  inv[1] = -m[1]*m[10]*m[15]+m[1]*m[11]*m[14]+m[9]*m[2]*m[15]-m[9]*m[3]*m[14]-m[13]*m[2]*m[11]+m[13]*m[3]*m[10];
  inv[5] = m[0]*m[10]*m[15]-m[0]*m[11]*m[14]-m[8]*m[2]*m[15]+m[8]*m[3]*m[14]+m[12]*m[2]*m[11]-m[12]*m[3]*m[10];
  inv[9] = -m[0]*m[9]*m[15]+m[0]*m[11]*m[13]+m[8]*m[1]*m[15]-m[8]*m[3]*m[13]-m[12]*m[1]*m[11]+m[12]*m[3]*m[9];
  inv[13] = m[0]*m[9]*m[14]-m[0]*m[10]*m[13]-m[8]*m[1]*m[14]+m[8]*m[2]*m[13]+m[12]*m[1]*m[10]-m[12]*m[2]*m[9];
  inv[2] = m[1]*m[6]*m[15]-m[1]*m[7]*m[14]-m[5]*m[2]*m[15]+m[5]*m[3]*m[14]+m[13]*m[2]*m[7]-m[13]*m[3]*m[6];
  inv[6] = -m[0]*m[6]*m[15]+m[0]*m[7]*m[14]+m[4]*m[2]*m[15]-m[4]*m[3]*m[14]-m[12]*m[2]*m[7]+m[12]*m[3]*m[6];
  inv[10] = m[0]*m[5]*m[15]-m[0]*m[7]*m[13]-m[4]*m[1]*m[15]+m[4]*m[3]*m[13]+m[12]*m[1]*m[7]-m[12]*m[3]*m[5];
  inv[14] = -m[0]*m[5]*m[14]+m[0]*m[6]*m[13]+m[4]*m[1]*m[14]-m[4]*m[2]*m[13]-m[12]*m[1]*m[6]+m[12]*m[2]*m[5];
  inv[3] = -m[1]*m[6]*m[11]+m[1]*m[7]*m[10]+m[5]*m[2]*m[11]-m[5]*m[3]*m[10]-m[9]*m[2]*m[7]+m[9]*m[3]*m[6];
  inv[7] = m[0]*m[6]*m[11]-m[0]*m[7]*m[10]-m[4]*m[2]*m[11]+m[4]*m[3]*m[10]+m[8]*m[2]*m[7]-m[8]*m[3]*m[6];
  inv[11] = -m[0]*m[5]*m[11]+m[0]*m[7]*m[9]+m[4]*m[1]*m[11]-m[4]*m[3]*m[9]-m[8]*m[1]*m[7]+m[8]*m[3]*m[5];
  inv[15] = m[0]*m[5]*m[10]-m[0]*m[6]*m[9]-m[4]*m[1]*m[10]+m[4]*m[2]*m[9]+m[8]*m[1]*m[6]-m[8]*m[2]*m[5];
  let det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
  det = 1 / det;
  return inv.map(v => v * det);
}

// Camera orbits the volume around its z axis (axial direction), 15 deg elevation.
function camera(angleDeg, elevDeg = 15) {
  const a = angleDeg * Math.PI / 180, el = elevDeg * Math.PI / 180, d = 1.9;
  const eye = [d * Math.cos(el) * Math.cos(a), d * Math.cos(el) * Math.sin(a), d * Math.sin(el)];
  const vp = mul(perspective(40 * Math.PI / 180, cfg.w / cfg.h, 0.1, 10), lookAt(eye, [0, 0, 0], [0, 0, 1]));
  return { invVP: invert(vp), eye };
}

// ---------- uniforms shared by both back ends ----------
// invVP mat4 | camPos vec4 | box vec4 (xyz scale, w stepLen) | tf vec4 (lo, hi, opacity, mode)
// | res vec4 (w, h, maxSteps, refStep) | tex vec4 (1/X, 1/Y, 1/Z, 0)   = 144 bytes
function uniforms(meta, angleDeg) {
  const { invVP, eye } = camera(angleDeg);
  const phys = meta.dims.map((d, i) => d * meta.spacing[i]);
  const m = Math.max(...phys);
  const box = phys.map(p => p / m);
  // Use the same axis for the step's voxel normalization as for the box's
  // physical normalization, so "cfg.step voxels" means the same real-world
  // distance regardless of anisotropic spacing.
  const maxDim = meta.dims[phys.indexOf(m)];
  const stepLen = cfg.step / maxDim;
  const maxSteps = Math.min(MAX_STEPS, Math.ceil(Math.sqrt(3) / stepLen) + 1);
  const [lo, hi, op] = TF[cfg.mode];
  const u = new Float32Array(36);
  u.set(invVP, 0);
  u.set([eye[0], eye[1], eye[2], 1], 16);
  u.set([box[0], box[1], box[2], stepLen], 20);
  u.set([lo, hi, op, MODES[cfg.mode]], 24);
  u.set([cfg.w, cfg.h, maxSteps, 1 / 512], 28);
  u.set([1 / meta.dims[0], 1 / meta.dims[1], 1 / meta.dims[2], 0], 32);
  return u;
}

// ---------- shaders (identical logic) ----------
const GLSL_VS = `#version 300 es
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;
const GLSL_FS = `#version 300 es
precision highp float;
precision highp sampler3D;
uniform sampler3D vol;
layout(std140) uniform U { mat4 invVP; vec4 camPos; vec4 box; vec4 tf; vec4 res; vec4 tex; };
out vec4 outColor;
vec3 grad(vec3 p) {
  vec3 d = tex.xyz;
  return vec3(texture(vol, p + vec3(d.x,0,0)).r - texture(vol, p - vec3(d.x,0,0)).r,
              texture(vol, p + vec3(0,d.y,0)).r - texture(vol, p - vec3(0,d.y,0)).r,
              texture(vol, p + vec3(0,0,d.z)).r - texture(vol, p - vec3(0,0,d.z)).r);
}
void main() {
  vec2 ndc = vec2(gl_FragCoord.x / res.x * 2.0 - 1.0, gl_FragCoord.y / res.y * 2.0 - 1.0);
  vec4 wp = invVP * vec4(ndc, 1.0, 1.0); wp /= wp.w;
  vec3 ro = camPos.xyz, rd = normalize(wp.xyz - ro);
  vec3 bmin = -0.5 * box.xyz, bmax = 0.5 * box.xyz;
  vec3 t0 = (bmin - ro) / rd, t1 = (bmax - ro) / rd;
  vec3 tmin = min(t0, t1), tmax = max(t0, t1);
  float tn = max(max(tmin.x, tmin.y), max(tmin.z, 0.0)), tf_ = min(min(tmax.x, tmax.y), tmax.z);
  if (tn >= tf_) { outColor = vec4(0, 0, 0, 1); return; }
  float stepLen = box.w; int maxSteps = int(res.z); int mode = int(tf.w);
  float alphaExp = stepLen / res.w;
  vec3 L = normalize(-rd + vec3(0.0, 0.0, 0.3));
  vec4 acc = vec4(0.0); float mx = 0.0; float t = tn;
  for (int i = 0; i < ${MAX_STEPS}; i++) {
    if (i >= maxSteps || t > tf_) break;
    vec3 p = (ro + rd * t) / box.xyz + 0.5;
    float v = texture(vol, p).r;
    if (mode == 0) { mx = max(mx, v); }
    else {
      float a = smoothstep(tf.x, tf.y, v) * tf.z;
      if (a > 0.002) {
        a = 1.0 - pow(1.0 - a, alphaExp);
        vec3 n = grad(p); float gl = length(n);
        float diff = gl > 1e-4 ? abs(dot(n / gl, L)) : 1.0;
        vec3 base = mode == 1 ? vec3(0.93, 0.88, 0.78) : vec3(0.98, 0.97, 0.95);
        vec3 c = base * (0.25 + 0.75 * diff);
        acc.rgb += (1.0 - acc.a) * a * c; acc.a += (1.0 - acc.a) * a;
        if (acc.a > 0.95) break;
      }
    }
    t += stepLen;
  }
  outColor = mode == 0 ? vec4(vec3(mx), 1.0) : vec4(acc.rgb, 1.0);
}`;

const WGSL = /* wgsl */`
struct U { invVP: mat4x4f, camPos: vec4f, box: vec4f, tf: vec4f, res: vec4f, tex: vec4f };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var vol: texture_3d<f32>;
@group(0) @binding(2) var samp: sampler;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
fn s(p: vec3f) -> f32 { return textureSampleLevel(vol, samp, p, 0.0).r; }
fn grad(p: vec3f) -> vec3f {
  let d = u.tex.xyz;
  return vec3f(s(p + vec3f(d.x,0,0)) - s(p - vec3f(d.x,0,0)),
               s(p + vec3f(0,d.y,0)) - s(p - vec3f(0,d.y,0)),
               s(p + vec3f(0,0,d.z)) - s(p - vec3f(0,0,d.z)));
}
@fragment fn fs(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  // WebGPU framebuffer y points down; flip so rays match WebGL exactly
  let ndc = vec2f(fc.x / u.res.x * 2.0 - 1.0, 1.0 - fc.y / u.res.y * 2.0);
  var wp = u.invVP * vec4f(ndc, 1.0, 1.0); wp = wp / wp.w;
  let ro = u.camPos.xyz; let rd = normalize(wp.xyz - ro);
  let bmin = -0.5 * u.box.xyz; let bmax = 0.5 * u.box.xyz;
  let t0 = (bmin - ro) / rd; let t1 = (bmax - ro) / rd;
  let tmin = min(t0, t1); let tmax = max(t0, t1);
  let tn = max(max(tmin.x, tmin.y), max(tmin.z, 0.0)); let tfar = min(min(tmax.x, tmax.y), tmax.z);
  if (tn >= tfar) { return vec4f(0, 0, 0, 1); }
  let stepLen = u.box.w; let maxSteps = i32(u.res.z); let mode = i32(u.tf.w);
  let alphaExp = stepLen / u.res.w;
  let L = normalize(-rd + vec3f(0.0, 0.0, 0.3));
  var acc = vec4f(0.0); var mx = 0.0; var t = tn;
  for (var i = 0; i < ${MAX_STEPS}; i++) {
    if (i >= maxSteps || t > tfar) { break; }
    let p = (ro + rd * t) / u.box.xyz + 0.5;
    let v = s(p);
    if (mode == 0) { mx = max(mx, v); }
    else {
      var a = smoothstep(u.tf.x, u.tf.y, v) * u.tf.z;
      if (a > 0.002) {
        a = 1.0 - pow(1.0 - a, alphaExp);
        let n = grad(p); let gl = length(n);
        var diff = 1.0; if (gl > 1e-4) { diff = abs(dot(n / gl, L)); }
        var base = vec3f(0.98, 0.97, 0.95); if (mode == 1) { base = vec3f(0.93, 0.88, 0.78); }
        let c = base * (0.25 + 0.75 * diff);
        acc = vec4f(acc.rgb + (1.0 - acc.a) * a * c, acc.a + (1.0 - acc.a) * a);
        if (acc.a > 0.95) { break; }
      }
    }
    t += stepLen;
  }
  if (mode == 0) { return vec4f(vec3f(mx), 1.0); }
  return vec4f(acc.rgb, 1.0);
}`;

// ---------- back ends ----------
async function initWebGL(meta, data) {
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, powerPreference: "high-performance" });
  if (!gl) throw new Error("WebGL2 not available");
  const sh = (type, src) => {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, GLSL_VS));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, GLSL_FS));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  gl.useProgram(prog);
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_3D, tex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, meta.dims[0], meta.dims[1], meta.dims[2], 0, gl.RED, gl.UNSIGNED_BYTE, data);
  for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.uniform1i(gl.getUniformLocation(prog, "vol"), 0);
  const ubo = gl.createBuffer();
  gl.bindBuffer(gl.UNIFORM_BUFFER, ubo);
  gl.bufferData(gl.UNIFORM_BUFFER, 144, gl.DYNAMIC_DRAW);
  gl.uniformBlockBinding(prog, gl.getUniformBlockIndex(prog, "U"), 0);
  gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, ubo);
  gl.viewport(0, 0, cfg.w, cfg.h);
  const px = new Uint8Array(4);
  const dbg = gl.getExtension("WEBGL_debug_renderer_info");
  const gpu = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  return {
    gpu,
    async frame(angle) {
      gl.bufferSubData(gl.UNIFORM_BUFFER, 0, uniforms(meta, angle));
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); // wait for the GPU
    },
    async capture(angle) { // full-frame RGBA, top row first
      gl.bufferSubData(gl.UNIFORM_BUFFER, 0, uniforms(meta, angle));
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      const buf = new Uint8Array(cfg.w * cfg.h * 4);
      gl.readPixels(0, 0, cfg.w, cfg.h, gl.RGBA, gl.UNSIGNED_BYTE, buf);
      const out = new Uint8ClampedArray(buf.length), row = cfg.w * 4;
      for (let y = 0; y < cfg.h; y++) out.set(buf.subarray((cfg.h - 1 - y) * row, (cfg.h - y) * row), y * row);
      return out;
    },
  };
}

async function initWebGPU(meta, data) {
  if (!navigator.gpu) throw new Error("WebGPU not available (navigator.gpu missing)");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("WebGPU adapter not available");
  const device = await adapter.requestDevice();
  const ctx = canvas.getContext("webgpu");
  const format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: "opaque",
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const mod = device.createShaderModule({ code: WGSL });
  const info = await mod.getCompilationInfo();
  const errs = info.messages.filter(m => m.type === "error");
  if (errs.length) throw new Error(errs.map(m => m.message).join("\n"));
  const pipe = device.createRenderPipeline({
    layout: "auto",
    vertex: { module: mod, entryPoint: "vs" },
    fragment: { module: mod, entryPoint: "fs", targets: [{ format }] },
    primitive: { topology: "triangle-list" },
  });
  const tex = device.createTexture({
    dimension: "3d", size: meta.dims, format: "r8unorm",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture({ texture: tex }, data,
    { bytesPerRow: meta.dims[0], rowsPerImage: meta.dims[1] }, meta.dims);
  const samp = device.createSampler({ magFilter: "linear", minFilter: "linear",
    addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge", addressModeW: "clamp-to-edge" });
  const ubo = device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: ubo } },
    { binding: 1, resource: tex.createView() },
    { binding: 2, resource: samp },
  ] });
  const ai = adapter.info || {};
  const gpu = [ai.vendor, ai.architecture, ai.device, ai.description].filter(Boolean).join(" ") || "unknown";
  return {
    gpu,
    async frame(angle) {
      device.queue.writeBuffer(ubo, 0, uniforms(meta, angle));
      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({ colorAttachments: [{
        view: ctx.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store",
        clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.draw(3); pass.end();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone(); // wait for the GPU
    },
    async capture(angle) { // full-frame RGBA, top row first
      device.queue.writeBuffer(ubo, 0, uniforms(meta, angle));
      const tex = ctx.getCurrentTexture();
      const bpr = Math.ceil(cfg.w * 4 / 256) * 256;
      const rb = device.createBuffer({ size: bpr * cfg.h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({ colorAttachments: [{
        view: tex.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.draw(3); pass.end();
      enc.copyTextureToBuffer({ texture: tex }, { buffer: rb, bytesPerRow: bpr }, [cfg.w, cfg.h]);
      device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const src = new Uint8Array(rb.getMappedRange());
      const out = new Uint8ClampedArray(cfg.w * cfg.h * 4), bgra = format === "bgra8unorm";
      for (let y = 0; y < cfg.h; y++) for (let x = 0; x < cfg.w; x++) {
        const i = y * bpr + x * 4, o = (y * cfg.w + x) * 4;
        out[o] = src[i + (bgra ? 2 : 0)]; out[o + 1] = src[i + 1]; out[o + 2] = src[i + (bgra ? 0 : 2)]; out[o + 3] = 255;
      }
      rb.unmap(); rb.destroy();
      return out;
    },
  };
}

// ---------- benchmark ----------
// Yield to the browser between frames with a MessageChannel task. Do NOT use
// setTimeout(0): browsers clamp nested timeouts to >= 4 ms, which hit the WebGL
// loop (synchronous frame) but not the WebGPU loop (awaits the GPU), giving the
// two APIs different GPU idle time per frame and biasing the comparison.
const yieldChannel = new MessageChannel();
let yieldResolve = null;
yieldChannel.port1.onmessage = () => { const r = yieldResolve; yieldResolve = null; if (r) r(); };
const yieldTask = () => new Promise(r => { yieldResolve = r; yieldChannel.port2.postMessage(0); });

async function run() {
  const tf0 = performance.now();
  const meta = await (await fetch(`data/${cfg.vol}.json`)).json();
  const data = new Uint8Array(await (await fetch(`data/${cfg.vol}.raw`)).arrayBuffer());
  const fetchMs = performance.now() - tf0;
  const tu0 = performance.now();
  const r = cfg.api === "webgpu" ? await initWebGPU(meta, data) : await initWebGL(meta, data);
  await r.frame(0); // first frame (includes texture upload and shader compile)
  const ttfrMs = performance.now() - T0;
  const firstFrameMs = performance.now() - tu0;
  // Fixed-view capture for the image-quality (SSIM) comparison: returns a PNG data URL.
  window.captureView = async (deg) => {
    const px = await r.capture(deg);
    const c2 = document.createElement("canvas"); c2.width = cfg.w; c2.height = cfg.h;
    c2.getContext("2d").putImageData(new ImageData(px, cfg.w, cfg.h), 0, 0);
    return c2.toDataURL("image/png");
  };

  if (cfg.interactive) {
    let ang = 0, drag = false, lx = 0;
    canvas.onmousedown = e => { drag = true; lx = e.clientX; };
    onmouseup = () => { drag = false; };
    onmousemove = e => { if (drag) { ang -= (e.clientX - lx) * 0.4; lx = e.clientX; } };
    const loop = async () => {
      const t = performance.now(); await r.frame(ang);
      hud.textContent = `${cfg.api} ${r.gpu} | ${cfg.vol} ${cfg.mode} step ${cfg.step} | ${(performance.now() - t).toFixed(1)} ms`;
      requestAnimationFrame(loop);
    };
    loop();
    return;
  }

  // warm-up: orbit without recording
  let ws = performance.now();
  while (performance.now() - ws < cfg.warmup * 1000) {
    await r.frame(((performance.now() - ws) / (cfg.warmup * 1000)) * 360);
    await yieldTask();
  }
  // measured run: one full orbit spread over `dur` seconds
  const times = [];
  const start = performance.now();
  let now = start;
  while (now - start < cfg.dur * 1000) {
    const angle = ((now - start) / (cfg.dur * 1000)) * 360;
    const t = performance.now();
    await r.frame(angle);
    times.push(performance.now() - t);
    await yieldTask(); // let the browser present the frame
    now = performance.now();
    if (times.length % 30 === 0) hud.textContent = `${cfg.api} ${cfg.vol} ${cfg.mode} ${times.length} frames`;
  }
  const wall = (performance.now() - start) / 1000;
  hud.textContent = "";
  window.__result = {
    ok: true, ...cfg, gpu: r.gpu, dims: meta.dims, texBytes: meta.bytes,
    frames: times.length, wallSec: wall, fpsWall: times.length / wall,
    fetchMs, firstFrameMs, ttfrMs,
    jsHeapMB: performance.memory ? performance.memory.usedJSHeapSize / 1e6 : null,
    frameTimes: times.map(t => Math.round(t * 1000) / 1000),
  };
}

run().catch(e => { console.error(e); hud.textContent = "ERROR: " + e.message; window.__result = { ok: false, error: String(e.message || e), ...cfg }; });
__CBCT_EOF__
[[ -f package.json ]] || echo '{"name":"cbct-bench","private":true,"type":"module"}' > package.json
}
write_files

# ----------------------------------------------------------------------------- dependencies
say "Checking dependencies"
command -v python3 >/dev/null || die "python3 not found (sudo apt install python3)"
CHROME=""
if [[ $ANALYZE_ONLY -eq 0 ]]; then
  command -v node >/dev/null || die "Node.js not found. Install Node 18+ from https://nodejs.org"
  NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]')"
  [[ "$NODE_MAJOR" -ge 18 ]] || die "Node.js 18+ needed (found $(node -v))"
  for c in google-chrome-stable google-chrome chromium chromium-browser; do
    if command -v "$c" >/dev/null; then CHROME="$(command -v "$c")"; break; fi
  done
  if [[ -n "$CHROME" ]]; then say "Browser: $CHROME ($("$CHROME" --version 2>/dev/null || true))"
  else warn "Google Chrome not found; Playwright's Chromium will be used. Installing Chrome is recommended."; fi
  if [[ $HEADLESS -eq 0 && -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
    warn "No display found; switching to headless mode (GPU may not be used)."; HEADLESS=1
  fi
fi

if [[ ! -x .venv/bin/python ]]; then
  say "Creating Python environment (.venv)"
  python3 -m venv .venv || die "python3-venv missing: sudo apt install python3-venv"
fi
PY="$WORKDIR/.venv/bin/python"
if ! "$PY" -c "import numpy, scipy, nibabel, SimpleITK, pandas, matplotlib, skimage, tabulate" 2>/dev/null; then
  say "Installing Python packages"
  "$PY" -m pip install -q --upgrade pip
  "$PY" -m pip install -q numpy scipy nibabel SimpleITK pandas matplotlib scikit-image tabulate
fi
if [[ $ANALYZE_ONLY -eq 0 ]]; then
  if [[ ! -d node_modules/playwright ]]; then
    say "Installing Playwright"
    [[ -f package.json ]] || echo '{"name":"cbct-bench","private":true,"type":"module"}' > package.json
    npm install --silent --no-fund --no-audit playwright
  fi
  if [[ -z "$CHROME" ]]; then npx playwright install chromium; fi
  if [[ -n "$CHROME" ]]; then export CHROME_PATH="$CHROME"; fi
fi

# ----------------------------------------------------------------------------- analysis only
if [[ $ANALYZE_ONLY -eq 1 ]]; then
  "$PY" analyze.py results; say "Done. See $WORKDIR/results/analysis/"; exit 0
fi

# ----------------------------------------------------------------------------- data
if [[ $SYNTHETIC -eq 1 ]]; then
  say "Preparing synthetic phantom"
  rm -f web/data/*.raw web/data/*.json
  "$PY" preprocess.py --synthetic --out web/data --scales $SCALES
elif [[ -n "$DATA_DIR" ]]; then
  say "Preparing up to $NVOL CBCT volumes from $DATA_DIR"
  rm -f web/data/*.raw web/data/*.json
  "$PY" preprocess.py --in "$DATA_DIR" --out web/data --scales $SCALES --max "$NVOL"
elif [[ -f web/data/volumes.json ]]; then
  say "Reusing prepared volumes in web/data"
else
  die "No data. Use --data DIR (ToothFairy2 .nii.gz) or --synthetic or --quick."
fi

# ----------------------------------------------------------------------------- web server
if ss -ltn 2>/dev/null | grep -q ":$PORT "; then die "Port $PORT is busy. Stop the other program and retry."; fi
( cd web && exec "$PY" -m http.server "$PORT" --bind 127.0.0.1 >/dev/null 2>&1 ) &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
sleep 1
export BASE_URL="http://127.0.0.1:$PORT" HEADLESS

# ----------------------------------------------------------------------------- machine info
say "Machine information"
{
  echo "device: $DEVICE"; echo "date: $(date -Iseconds)"; uname -a
  grep -m1 "model name" /proc/cpuinfo || true
  free -h | head -2
  command -v lspci >/dev/null && lspci | grep -Ei "vga|3d|display" || true
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv || true
  command -v vulkaninfo >/dev/null && vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverInfo|apiVersion" || true
  command -v powerprofilesctl >/dev/null && echo "power profile: $(powerprofilesctl get)" || true
  for b in /sys/class/power_supply/AC*/online /sys/class/power_supply/ADP*/online; do
    if [[ -f $b ]]; then echo "on AC power: $(cat "$b")"; fi; done
  true
} | tee "results/machine_${DEVICE}.txt"
if command -v powerprofilesctl >/dev/null && [[ "$(powerprofilesctl get)" != "performance" ]]; then
  warn "Power profile is not 'performance'. For stable results run: powerprofilesctl set performance"
fi
for b in /sys/class/power_supply/AC*/online /sys/class/power_supply/ADP*/online; do
  if [[ -f $b && "$(cat "$b")" == "0" ]]; then warn "Laptop is on battery. Plug in the charger for the experiment."; fi
done

# ----------------------------------------------------------------------------- GPU probe
if [[ $PROBE -eq 1 ]]; then
  say "Checking that WebGL2 and WebGPU run on your GPU (a Chrome window will open briefly)"
  if ! node probe.mjs; then
    warn "A renderer failed or is running in software."
    warn "Tips: update the GPU driver and Chrome; check chrome://gpu (WebGPU: Hardware accelerated);"
    warn "      NVIDIA laptops: try --use-angle=vulkan via CHROME_FLAGS; Intel/AMD: install mesa-vulkan-drivers."
    if [[ $YES -eq 0 ]]; then read -r -p "Continue anyway? [y/N] " a; [[ "$a" =~ ^[Yy]$ ]] || exit 1; fi
  fi
fi

# ----------------------------------------------------------------------------- run
NTEX=$("$PY" -c "
import json, sys
scales = {float(s) for s in sys.argv[1:]}
vols = json.load(open('web/data/volumes.json'))
print(len([v for v in vols if any(abs(v['scale'] - s) < 1e-6 for s in scales)]))
" $SCALES)
NRUNS=$(( NTEX * $(wc -w <<<"$STEPS") * $(wc -w <<<"$MODES") * $(wc -w <<<"$APIS") * REPS ))
MIN=$(( NRUNS * (DURATION + WARMUP + 4) / 60 ))
say "Plan: $NRUNS runs ($NTEX textures x steps [$STEPS] x modes [$MODES] x APIs [$APIS] x $REPS reps), about $MIN minutes"
echo "    Keep the laptop plugged in, close other apps, do not use it during the run."
if [[ $YES -eq 0 ]]; then read -r -p "Start now? [Y/n] " a; if [[ "$a" =~ ^[Nn]$ ]]; then exit 0; fi; fi

export DURATION WARMUP REPS APIS STEPS MODES SCALES WIDTH HEIGHT
export DEVICE_LABEL="$DEVICE" OUT="results"
node run_bench.mjs 2>&1 | tee "results/log_${DEVICE}_$(date +%Y%m%d_%H%M).txt"

# ----------------------------------------------------------------------------- analysis
say "Analysing results"
"$PY" analyze.py results
say "Finished. Results:   $WORKDIR/results/summary_${DEVICE}.csv"
say "Figures and tables:  $WORKDIR/results/analysis/  (fig_*.png, table_*.tex, report.md)"
echo "    Run this script on each test device with a different --device name, copy every"
echo "    device's results/ folder into one, then run: bash run_experiment.sh --analyze-only"
echo "    To look at a volume yourself: start the server and open"
echo "    http://127.0.0.1:$PORT/index.html?api=webgpu&vol=<texture id>&mode=bone&interactive=1"
