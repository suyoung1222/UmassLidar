#!/usr/bin/env python
"""Post-process a 3DGRUT checkpoint and export NuRec: crop to the site, and/or strip the ground splats (hybrid twin).

- --crop <site config>: keep only Gaussians over the site bbox (+ --crop-margin) and inside --z-band. Aerial runs
  leave ~10 % of the Gaussians far away (areas seen at the edges of a few photos), some beyond the float16 range the
  NuRec export stores positions in; cropping removes them.
- --twin <name>: hybrid twin. A Gaussian is dropped when it lies on a ground cell of the twin's semantic grid and
  below the twin ground + --band, so the twin's ortho-textured ground mesh draws the terrain and the splats draw only
  what stands on it (stage.add_gaussians(..., keep_twin="ground")). Building / vegetation cells keep everything.
Dropped Gaussians are removed from the checkpoint (not just made transparent).

Runs with the 3DGRUT venv python (it loads the checkpoint and calls 3DGRUT's NuRec export):
    third_party/3dgrut/.venv/bin/python scripts/gs_strip_ground.py <run>/ckpt_last.pt --crop configs/education.json \
        --out <run>/export_crop_nurec.usdz
    third_party/3dgrut/.venv/bin/python scripts/gs_strip_ground.py <run>/ckpt_last.pt --twin blue_wall_ee \
        --offset DX DY DZ --out <run>/export_hybrid_nurec.usdz
offset = translation from the checkpoint's frame into the twin's frame (0 when the splats were trained in it).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
GRUT = ROOT / "third_party/3dgrut"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--crop", default=None, help="site config: keep Gaussians over its bbox (+ --crop-margin)")
    ap.add_argument("--crop-margin", type=float, default=20.0, help="m around the site bbox kept by --crop")
    ap.add_argument("--z-band", type=float, nargs=2, default=[-30.0, 120.0],
                    help="with --crop: keep z in [lo, hi] of the twin frame (m)")
    ap.add_argument("--twin", default=None, help="hybrid: twin name (assets/twin/<name>/ground_*) whose ground "
                                                 "cells lose their splats below ground + --band")
    ap.add_argument("--offset", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    ap.add_argument("--band", type=float, default=0.5, help="drop ground-cell splats below ground + band (m)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.crop is None and a.twin is None:
        ap.error("nothing to do: give --crop and/or --twin")

    c = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    N = len(c["positions"])
    p = c["positions"].detach().numpy().astype(np.float64) + np.asarray(a.offset)
    keep = np.ones(N, bool)
    if a.crop:
        site = json.loads(Path(a.crop).read_text())
        o, b, m = np.array(site["origin"], float), np.array(site["bbox_utm"], float), a.crop_margin
        x0, y0, x1, y1 = b[0] - o[0] - m, b[1] - o[1] - m, b[2] - o[0] + m, b[3] - o[1] + m
        ins = (p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1) & \
              (p[:, 2] >= a.z_band[0]) & (p[:, 2] <= a.z_band[1])
        print(f"[post] crop to {site['name']} bbox + {m} m, z in {a.z_band}: {(~ins).sum()} of {N} outside "
              f"({(np.abs(p) > 65504).any(1).sum()} beyond float16)", flush=True)
        keep &= ins
    if a.twin:
        g = ROOT / "assets/twin" / a.twin
        meta = json.loads((g / "ground.json").read_text())
        h = np.load(g / "ground_height.npy")
        sem = np.load(g / "ground_semantic.npy")
        res = float(meta.get("mesh_res", 0.25))
        ix, iy = np.floor(p[:, 0] / res).astype(np.int64), np.floor(p[:, 1] / res).astype(np.int64)
        ins = (ix >= 0) & (iy >= 0) & (ix < h.shape[1]) & (iy < h.shape[0])
        drop = np.zeros(N, bool)
        k = np.nonzero(ins)[0]
        drop[k] = (sem[iy[k], ix[k]] == 0) & (p[k, 2] < h[iy[k], ix[k]] + a.band)
        print(f"[post] {drop.sum()} of {N} splats on ground cells below ground + {a.band} m removed", flush=True)
        keep &= ~drop
    kt = torch.from_numpy(keep)
    for key, v in list(c.items()):
        if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == N:
            w = v.detach()[kt].clone()
            c[key] = torch.nn.Parameter(w, requires_grad=v.requires_grad) if isinstance(v, torch.nn.Parameter) else w
    c.pop("optimizer", None)                          # the export loads without an optimizer
    print(f"[post] {int(keep.sum())} of {N} Gaussians kept", flush=True)
    tmp = Path(a.out).resolve().with_suffix(".ckpt.pt")          # absolute: the export runs from the 3DGRUT folder
    torch.save(c, tmp)
    env = dict(os.environ, PATH=f"{GRUT / '.venv/bin'}:{os.environ['PATH']}")
    r = subprocess.call([sys.executable, "-m", "threedgrut.export.scripts.export_usd", "-c", str(tmp), "-o",
                         str(Path(a.out).resolve()), "--format", "nurec"], cwd=GRUT, env=env)
    tmp.unlink()
    sys.exit(r)


if __name__ == "__main__":
    main()
