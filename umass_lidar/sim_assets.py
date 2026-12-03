"""Asset glue that must work in both envs (no isaacgym / laspy imports)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Isaac Gym also renders the static collision trimesh (flat grey); the textured ground copy is
# lifted slightly so it always wins the depth test.
VISUAL_Z_OFFSET = 0.015


def write_visual_urdf(twin_dir, ground, structure, name="twin_visual"):
    """One fixed link whose visuals are all tile GLBs (GLB is Y-up -> rotate back to Z-up)."""
    twin_dir = Path(twin_dir)
    vis = []
    for n in ground:
        vis.append(f'<visual><origin xyz="0 0 {VISUAL_Z_OFFSET}" rpy="1.5707963 0 0"/>'
                   f'<geometry><mesh filename="{n}.glb"/></geometry></visual>')
    for n in structure:
        vis.append('<visual><origin xyz="0 0 0" rpy="1.5707963 0 0"/>'
                   f'<geometry><mesh filename="{n}.glb"/></geometry></visual>')
    urdf = twin_dir / f"{name}.urdf"
    urdf.write_text(f'<robot name="{name}"><link name="world_visual">\n' + "\n".join(vis) +
                    "\n</link></robot>\n")
    return urdf


def resolve_twin(config=None, variant="full"):
    """(twin_dir, cfg) for a session config; the twin must have been built with
    scripts/build_twin.py in the processing env."""
    path = Path(config or ROOT / "configs/blue_wall.json")
    cfg = json.loads(path.read_text())
    twin = ROOT / "assets/twin" / cfg["name"] / variant
    if not (twin / "twin_visual.urdf").exists():
        raise FileNotFoundError(
            f"{twin} not built. Run (processing env):  python scripts/build_twin.py --config {path}")
    return twin, cfg


def load_terrain_data(prefix):
    prefix = Path(prefix)
    meta = json.loads(prefix.with_suffix(".json").read_text())
    h = np.load(str(prefix) + "_height.npy")
    return meta, h


def robot_config(name):
    reg = json.loads((ROOT / "assets/robots/robots.json").read_text())
    if name not in reg:
        raise KeyError(f"robot '{name}' not prepared; run scripts/prepare_robots.py "
                       f"(available: {list(reg)})")
    return reg[name]


# one colour per robot (viewer trails, maps, waypoint window)
FLEET_COLORS = [(1.0, 0.15, 0.15), (0.0, 0.85, 1.0), (1.0, 0.85, 0.0), (1.0, 0.2, 1.0), (0.2, 1.0, 0.2),
                (1.0, 0.55, 0.0), (0.45, 0.45, 1.0), (1.0, 1.0, 1.0), (0.0, 0.9, 0.6)]
