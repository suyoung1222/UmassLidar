#!/usr/bin/env python
"""Hybrid twin: remove the ground splats of a 3DGRUT checkpoint and export NuRec, so a twin's ortho-textured ground
mesh draws the terrain and the splats draw only what stands on it (stage.add_gaussians(..., keep_twin="ground")).

A Gaussian is dropped (opacity 0) when it lies on a ground cell of the twin's semantic grid and below the twin ground
+ --band. Building / vegetation cells keep everything (roofs, canopies, the parts of walls near the ground).

Runs with the 3DGRUT venv python (it loads the checkpoint and calls 3DGRUT's NuRec export):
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
    ap.add_argument("--twin", required=True, help="twin name (assets/twin/<name>/ground_*)")
    ap.add_argument("--offset", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    ap.add_argument("--band", type=float, default=0.5, help="drop ground-cell splats below ground + band (m)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    g = ROOT / "assets/twin" / a.twin
    meta = json.loads((g / "ground.json").read_text())
    h = np.load(g / "ground_height.npy")
    sem = np.load(g / "ground_semantic.npy")
    res = float(meta.get("mesh_res", 0.25))
    c = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    with torch.no_grad():
        p = c["positions"].numpy() + np.asarray(a.offset)
        ix, iy = np.floor(p[:, 0] / res).astype(np.int64), np.floor(p[:, 1] / res).astype(np.int64)
        ins = (ix >= 0) & (iy >= 0) & (ix < h.shape[1]) & (iy < h.shape[0])
        drop = np.zeros(len(p), bool)
        k = np.nonzero(ins)[0]
        drop[k] = (sem[iy[k], ix[k]] == 0) & (p[k, 2] < h[iy[k], ix[k]] + a.band)
        d = c["density"].clone()
        d[torch.from_numpy(drop)] = -20.0
        c["density"].data = d
    print(f"[strip] {drop.sum()} of {len(p)} splats on ground cells below ground + {a.band} m removed", flush=True)
    tmp = Path(a.out).resolve().with_suffix(".ckpt.pt")          # absolute: the export runs from the 3DGRUT folder
    torch.save(c, tmp)
    env = dict(os.environ, PATH=f"{GRUT / '.venv/bin'}:{os.environ['PATH']}")
    r = subprocess.call([sys.executable, "-m", "threedgrut.export.scripts.export_usd", "-c", str(tmp), "-o",
                         str(Path(a.out).resolve()), "--format", "nurec"], cwd=GRUT, env=env)
    tmp.unlink()
    sys.exit(r)


if __name__ == "__main__":
    main()
