"""Robot URDF -> USD (Isaac Sim URDF importer), cached in assets/robots/usd/. Needs a running app (start_app).

    <model>.usd         articulation: wheels / rotors as joints, velocity drives on the wheels (physics runs)
    <model>_rigid.usd   every joint fixed and merged: one rigid body (kinematic replay, resting-height settle)

The UGV URDFs come from scripts/prepare_robots.py (assets/robots/robots.json), the UAV URDF from
uav.write_quad_urdf (Starling meshes when fetched).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets/robots/usd"
VERSION = 1


def source_urdf(kind, model):
    from ..sim_assets import robot_config
    if kind == "ugv":
        return ROOT / "assets/robots" / robot_config(model)["urdf"]
    from .. import uav as U
    return Path(U.write_quad_urdf(p=U.MODELS[model]))


def _staged_urdf(urdf, dest_dir, rigid):
    """Copy of the URDF the importer accepts: mesh files linked under USD-safe names (the importer names prims after
    the mesh file, and "e-stop.stl" is not a valid prim name), every joint fixed when rigid."""
    src = dest_dir / "src"
    (src / "meshes").mkdir(parents=True, exist_ok=True)
    text = urdf.read_text()

    def relink(m):
        f = (urdf.parent / m.group(1)).resolve()
        safe = src / "meshes" / re.sub(r"[^A-Za-z0-9_.]", "_", f.name)
        if safe.is_symlink() or safe.exists():
            safe.unlink()
        safe.symlink_to(f)
        return f'filename="meshes/{safe.name}"'
    text = re.sub(r'filename="([^"]+)"', relink, text)
    if rigid:
        text = re.sub(r'type="(continuous|revolute|prismatic|floating|planar)"', 'type="fixed"', text)
    out = src / f"{urdf.stem}{'_rigid' if rigid else ''}.urdf"
    out.write_text(text)
    return out


def _import(urdf, dest, rigid):
    from isaacsim.core.utils.extensions import enable_extension
    enable_extension("isaacsim.asset.importer.urdf")
    import omni.kit.commands
    from isaacsim.asset.importer.urdf import _urdf
    _, cfg = omni.kit.commands.execute("URDFCreateImportConfig")
    cfg.merge_fixed_joints = rigid
    cfg.fix_base = False
    cfg.make_default_prim = True
    cfg.create_physics_scene = False
    cfg.import_inertia_tensor = True
    cfg.self_collision = False
    cfg.distance_scale = 1.0
    cfg.density = 10.0                  # links without <inertial> (decorations) must not add fake mass (as Isaac Gym)
    cfg.convex_decomp = False
    cfg.default_drive_type = _urdf.UrdfJointTargetType.JOINT_DRIVE_VELOCITY
    cfg.default_drive_strength = 0.0    # stiffness 0 = velocity drive; damping / effort set at spawn
    cfg.default_position_drive_damping = 0.0
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.unlink(missing_ok=True)
    ok, prim = omni.kit.commands.execute("URDFParseAndImportFile", urdf_path=str(urdf), import_config=cfg,
                                         dest_path=str(dest))
    if not ok or not dest.exists():
        raise RuntimeError(f"URDF import failed: {urdf} -> {dest} ({ok}, {prim})")


def ensure_robot_usd(kind, model, rigid=False, force=False):
    """Path of the robot's USD (converted when missing or older than its URDF)."""
    urdf = source_urdf(kind, model)
    dest = OUT / model / f"{model}{'_rigid' if rigid else ''}.usd"
    man_path = OUT / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    # content hash, not mtime: write_quad_urdf rewrites the UAV URDF on every call
    stamp = [VERSION, hashlib.md5(urdf.read_bytes()).hexdigest()]
    key = dest.name
    if force or not dest.exists() or man.get(key) != stamp:
        _import(_staged_urdf(urdf, dest.parent, rigid), dest, rigid)
        man[key] = stamp
        OUT.mkdir(parents=True, exist_ok=True)
        man_path.write_text(json.dumps(man, indent=1))
        print(f"[usd] {urdf.name}{' (rigid)' if rigid else ''} -> {dest}", flush=True)
    return dest
