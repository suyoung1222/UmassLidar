#!/usr/bin/env python
"""Lighter copy of a twin's visual for rendering: the 3D structure tiles (s_*.glb) decimated, everything else linked.

A large twin (campus: 1447 structure tiles, ~85 M faces) does not fit in 24 GB of GPU memory once Isaac Gym also
renders a camera; scripts/replay_trajectories.py then segfaults on the first frame. This writes the variant
assets/twin/<name>/<out>/ with every structure tile reduced to --keep of its faces (quadric decimation that keeps
each texture chart's border, UVs carried over), the same textures, a sky dome large enough for the site, and
symlinks to all other files of the source variant (ground tiles, twin_visual.urdf, structure_top.npy, collision files).

    conda activate umasstwin
    python scripts/make_lite_twin.py --config configs/campus.json                  # -> assets/twin/campus/lite
    python scripts/replay_trajectories.py <mission> --variant lite ...
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from umass_lidar.sim_assets import resolve_twin  # noqa: E402


def decimate_tile(job):
    src, dst, keep, min_faces = job
    import fast_simplification
    import trimesh
    scene = trimesh.load(src, process=False)
    n0 = n1 = 0
    geoms = scene.geometry if hasattr(scene, "geometry") else {"mesh": scene}
    for name, m in list(geoms.items()):
        F = np.asarray(m.faces)
        n0 += len(F)
        uv = getattr(m.visual, "uv", None)
        if len(F) < min_faces or uv is None:
            n1 += len(F)
            continue
        V = np.ascontiguousarray(m.vertices, np.float32)        # the replay extension wants float32 / int64
        F = np.ascontiguousarray(F, np.int64)
        _, _, coll = fast_simplification.simplify(V, F, target_reduction=1.0 - keep, return_collapses=True)
        V2, F2, idx = fast_simplification.replay_simplification(V, F, coll)
        ok = idx >= 0
        cnt = np.bincount(idx[ok], minlength=len(V2)).astype(np.float64)
        uv2 = np.column_stack([np.bincount(idx[ok], uv[ok, k], minlength=len(V2)) for k in (0, 1)]) / np.maximum(cnt, 1)[:, None]
        m2 = trimesh.Trimesh(V2, F2, process=False,
                             visual=trimesh.visual.TextureVisuals(uv=uv2, material=m.visual.material))
        n1 += len(F2)
        if hasattr(scene, "geometry"):
            scene.geometry[name] = m2
        else:
            scene = m2
    scene.export(dst, file_type="glb")
    return n0, n1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--variant", default="full", help="source variant")
    ap.add_argument("--out", default="lite", help="name of the new variant")
    ap.add_argument("--keep", type=float, default=0.5, help="fraction of the structure faces to keep")
    ap.add_argument("--min-faces", type=int, default=300, help="smaller meshes are copied as they are")
    ap.add_argument("--sky-radius", type=float, default=None,
                    help="sky dome radius [m] (default: 0.75 x the site diagonal, at least 400; the built twins use 400, "
                         "smaller than a large site, so its rim shows in a top view and outside it the sky is black)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    src, cfg = resolve_twin(a.config, a.variant)
    dst = src.parent / a.out
    dst.mkdir(exist_ok=True)
    tiles = sorted(src.glob("s_*.glb"))
    for f in src.iterdir():                              # link everything except the structure tiles
        if (f.name.startswith("s_") and f.suffix == ".glb") or f.name == "sky.glb":
            continue
        link = dst / f.name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(f.resolve())
    import json
    from umass_lidar import texture
    sx, sy = json.loads((src.parent / "ground.json").read_text())["size_xy"]
    r_sky = a.sky_radius or max(400.0, 0.75 * float(np.hypot(sx, sy)))
    if (dst / "sky.glb").is_symlink():
        (dst / "sky.glb").unlink()
    texture.write_sky(dst / "sky.glb", [sx / 2, sy / 2, 0.0], radius=r_sky)
    print(f"[lite] sky dome radius {r_sky:.0f} m (site {sx:.0f} x {sy:.0f} m)", flush=True)
    t0 = time.time()
    jobs = [(str(f), str(dst / f.name), a.keep, a.min_faces) for f in tiles]
    tot0 = tot1 = 0
    with Pool(a.jobs) as pool:
        for i, (n0, n1) in enumerate(pool.imap_unordered(decimate_tile, jobs, chunksize=4)):
            tot0 += n0; tot1 += n1
            if (i + 1) % 200 == 0 or i + 1 == len(jobs):
                print(f"[lite] {i + 1}/{len(jobs)} tiles, faces {tot0 / 1e6:.1f} M -> {tot1 / 1e6:.1f} M "
                      f"({time.time() - t0:.0f} s)", flush=True)
    mb = lambda fs: sum(os.path.getsize(f) for f in fs) / 1e6  # noqa: E731
    print(f"[lite] {cfg['name']}/{a.out}: structure tiles {mb(tiles):.0f} MB -> {mb(dst.glob('s_*.glb')):.0f} MB, "
          f"faces {tot0 / 1e6:.1f} M -> {tot1 / 1e6:.1f} M ({tot1 / max(tot0, 1):.0%})", flush=True)


if __name__ == "__main__":
    main()
