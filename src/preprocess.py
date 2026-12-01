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
