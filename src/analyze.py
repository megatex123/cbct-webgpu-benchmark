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
