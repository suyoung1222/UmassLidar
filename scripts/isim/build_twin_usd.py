#!/usr/bin/env python
"""Convert a built twin to USD for the Isaac Sim backend (cached in assets/twin/<name>/usd/<variant>/).

    conda activate umasstwin-isim
    python scripts/isim/build_twin_usd.py --config configs/blue_wall.json                 # visual + mesh collision
    python scripts/isim/build_twin_usd.py --config configs/blue_wall.json --collision voxel --robots
    python scripts/isim/build_twin_usd.py --config configs/blue_wall.json --render top.png  # check: one top view

The isim entry scripts call the same cache check, so this is only needed to build ahead of time or to look at
the result (open assets/twin/<name>/usd/<variant>/twin_mesh.usda in the Isaac Sim GUI).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from umass_lidar.isim import close_app, start_app  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="twin config (default configs/blue_wall.json)")
    ap.add_argument("--variant", default="full")
    ap.add_argument("--collision", choices=("mesh", "voxel", "none"), default="mesh")
    ap.add_argument("--robots", action="store_true", help="also convert the UGV / UAV URDFs (assets/robots/usd/)")
    ap.add_argument("--force", action="store_true", help="rebuild even if the cache is fresh")
    ap.add_argument("--render", default=None, help="write one top-view PNG of the twin to this path")
    a = ap.parse_args()

    start_app(headless=True)
    from umass_lidar.isim import twin_usd as TU
    from umass_lidar.sim_assets import load_terrain_data, resolve_twin
    twin, cfg = resolve_twin(a.config, a.variant)
    meta, h = load_terrain_data(twin.parent / "ground")
    paths = TU.ensure_twin_usd(twin, meta, a.collision, force=a.force)
    print(f"[usd] root: {paths['root']}", flush=True)
    if a.robots:
        from umass_lidar.isim import robots_usd as RU
        for kind, model in (("ugv", "warthog"), ("uav", "starling")):
            for rigid in (False, True):
                print(f"[usd] {model}{' (rigid)' if rigid else ''}: {RU.ensure_robot_usd(kind, model, rigid)}",
                      flush=True)
    if a.render:
        import cv2
        import numpy as np
        from umass_lidar.isim import stage as ST
        world = ST.open_twin(paths)
        size = np.array(meta["size_xy"], float)
        top = ST.TopDownCamera(world, size / 2, size, float(np.median(h)), width=1080, height=1080, hfov=30.0,
                               far=4000.0)
        world.capture(subframes=8)
        cv2.imwrite(a.render, top.image()[..., ::-1])
        print(f"[usd] top view -> {a.render}", flush=True)
    close_app()


if __name__ == "__main__":
    main()
