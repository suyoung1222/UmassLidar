#!/usr/bin/env python
"""Self-contained Isaac Sim demo of a twin: one folder (and zip) that opens in a stock Isaac Sim 5.x, no repo needed.

    <out>/<name>/
      scene.usda       open this, press Play: the robots replay the mission over the splat twin (kinematic)
      twin/            the twin USD (visual tiles + ortho ground + collision + sky), textures localized next to it
      gs/              the NuRec USDZ of the Gaussian splats (hybrid: no ground splats)
      robots/          warthog.usdc (visual only, physics stripped), uav.usdc (plain quadrotor, see below)
      mission/         tracks_local.csv (poses in the twin frame), the planner's plan.json
      set_render_settings.py, README.md

What scene.usda carries that the repo's scripts otherwise do at run time (umass_lidar/isim/stage.py):
- the NuRec Volume transform reset to identity (the export's "normalizing" transform misplaces the splats);
- the twin's structure tiles hidden, its ortho ground tiles and sky kept (hybrid twin, add_gaussians keep_twin="ground");
- the render settings (linear tone mapping, NuRec compositing) in customLayerData.renderSettings, also given as a
  Script Editor snippet (set_render_settings.py) in case the app does not apply them on open;
- the mission as time samples (robot poses, visibility, chase cameras); timeCodesPerSecond = --speed, so Play runs
  the mission at that speed (planner seconds per real second).

The UAV is a plain quadrotor built here: the Starling 2 Max meshes come from a repo with no licence and are not
redistributed (scripts/prepare_robots.py).

Runs with the 3DGRUT venv python (usd-core):
    third_party/3dgrut/.venv/bin/python scripts/isim/export_demo_bundle.py --twin education \\
        --gs data/gs/runs/edu_geo_n5k/<run>/export_hybrid_nurec.usdz \\
        --tracks outputs/replay/education_gs_hybrid_x30/tracks_local.csv \\
        --plan data/trajectories/UAV_UGV_trajectories/education_15tasks_9601001_plan.json \\
        --name umass_education_demo --zip
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdUtils, Vt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from umass_lidar import traj_replay as TR  # noqa: E402

# stage.py _render_settings() + add_gaussians(): the settings the replay renders with
RENDER_SETTINGS = {
    "rtx:post:motionblur:enabled": False,
    "rtx:post:dlss:execMode": 0,
    "rtx:post:histogram:enabled": False,
    "rtx:post:tonemap:op": 1,
    "rtx:post:tonemap:filmIso": 100.0,
    "rtx:post:tonemap:cm2Factor": 1.0,
    "rtx:post:tonemap:fNumber": 1.0,
    "rtx:post:tonemap:whitepoint": Gf.Vec3f(1.0, 1.0, 1.0),
    "rtx:sceneDb:ambientLightIntensity": 0.0,
    "rtx:directLighting:sampledLighting:enabled": True,
    "rtx:post:registeredCompositing:invertToneMap": True,
    "rtx:post:registeredCompositing:invertColorCorrection": True,
    "rtx:matteObject:visibility:secondaryRays": True,
    "rtx:rendermode": "RaytracedLighting",
}
COLORS = [(0.90, 0.30, 0.20), (0.20, 0.55, 0.95), (0.95, 0.75, 0.10), (0.30, 0.80, 0.35), (0.75, 0.35, 0.85)]
SKY_CLIP_M = 150.0                     # stage.SKY_CLIP_M: a camera above the sky dome clips it with its near plane
CHASE = dict(ugv=8.0, uav=6.0)         # replay_trajectories.py --chase-dist-ugv / --chase-dist-uav
CHASE_SMOOTH_PER_S = 0.15              # yaw smoothing per planner second (the 30x replay: 0.15 per video frame)


def log(*a):
    print("[demo]", *a, flush=True)


def look_R(eye, target, up=(0.0, 0.0, 1.0)):
    """stage.look_R: world rotation of a USD camera at eye looking at target (-Z towards it, +Y up)."""
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(f, (0.0, 1.0, 0.0))
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return np.stack([x, y, -f], 1)


def quat_of_R(R):
    q = Gf.Matrix3d(*np.asarray(R, float).T.ravel()).ExtractRotation().GetQuat()      # Gf is row-vector: pass R^T
    return Gf.Quatd(q.GetReal(), *q.GetImaginary())


def quat_xyzw(q):
    return Gf.Quatd(float(q[3]), float(q[0]), float(q[1]), float(q[2]))


def xform_ops(prim):
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    return x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble), x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)


def check_local(path, root):
    """Every dependency of the layer at path resolves inside root (relative paths only)."""
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(path))
    outside = [p for p in [lay.realPath for lay in layers] + list(assets) if p and not Path(p).resolve().is_relative_to(root)]
    unresolved = [u for u in unresolved if not u.endswith(".mdl")]                  # OmniPBR.mdl etc. ship with Kit
    if outside or unresolved:
        raise SystemExit(f"{path}: outside the bundle {outside[:3]}, unresolved {unresolved[:3]}")
    return len(layers), len(assets)


# ------------------------------------------------------------------ assets

def localize_twin(twin, variant, dst):
    src = ROOT / "assets/twin" / twin / "usd" / variant / "twin_mesh.usda"
    if not src.exists():
        raise SystemExit(f"{src} missing: build it with scripts/isim/build_twin_usd.py --config configs/{twin}.json")
    dst.mkdir(parents=True, exist_ok=True)
    UsdUtils.LocalizeAsset(str(src), str(dst))
    root = dst / src.name
    nl, na = check_local(root, dst)
    log(f"twin: {nl} layers, {na} textures -> {dst}")
    return root


def visual_robot(src, dst):
    """Robot USD without physics: the URDF importer's layers flattened, collisions / joints / physics schemas dropped
    (the demo only poses it)."""
    st = Usd.Stage.Open(str(src))
    flat = Usd.Stage.Open(st.Flatten())
    drop = [p.GetPath() for p in flat.Traverse()
            if p.GetName() in ("collisions", "joints") or p.GetTypeName().startswith("Physics")]
    for path in sorted(drop, key=lambda p: -p.pathElementCount):
        flat.RemovePrim(path)
    for p in flat.Traverse():
        keep = [s for s in p.GetAppliedSchemas() if not s.startswith(("Physics", "Physx"))]
        if keep != list(p.GetAppliedSchemas()):
            p.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(keep))
        for a in p.GetAuthoredAttributes():
            if a.GetName().startswith(("physics:", "physx")):
                p.RemoveProperty(a.GetName())
    flat.GetRootLayer().Export(str(dst))
    check_local(dst, dst.parent)
    chk = Usd.Stage.Open(str(dst))
    nm = sum(1 for p in Usd.PrimRange(chk.GetPseudoRoot(), Usd.TraverseInstanceProxies()) if p.GetTypeName() == "Mesh")
    log(f"robot: {src.name} -> {dst.name} ({nm} meshes, physics stripped)")


def quad_uav(dst, rest=0.04):
    """Plain quadrotor (~0.33 m motor diagonal): body, 4 arms, 4 rotor discs; base origin rest m above the skids."""
    st = Usd.Stage.CreateNew(str(dst))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, "/uav")
    st.SetDefaultPrim(root.GetPrim())

    def mat(name, rgb):
        m = UsdShade.Material.Define(st, f"/uav/Looks/{name}")
        sh = UsdShade.Shader.Define(st, f"/uav/Looks/{name}/pbr")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
        m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return m

    dark, grey = mat("dark", (0.08, 0.08, 0.09)), mat("grey", (0.55, 0.55, 0.58))

    def box(path, c, size, m):
        g = UsdGeom.Cube.Define(st, path)
        g.CreateSizeAttr(1.0)
        x = UsdGeom.Xformable(g)
        x.AddTranslateOp().Set(Gf.Vec3d(*c))
        x.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m)

    box("/uav/body", (0, 0, 0.0), (0.16, 0.09, 0.05), dark)
    box("/uav/skid_l", (0, 0.05, -rest + 0.01), (0.14, 0.01, 0.02), dark)
    box("/uav/skid_r", (0, -0.05, -rest + 0.01), (0.14, 0.01, 0.02), dark)
    r = 0.165                                          # motor distance from the centre
    for k, a in enumerate(np.radians([45, 135, 225, 315])):
        c, s = np.cos(a), np.sin(a)
        arm = UsdGeom.Cube.Define(st, f"/uav/arm{k}")
        arm.CreateSizeAttr(1.0)
        x = UsdGeom.Xformable(arm)
        x.AddTranslateOp().Set(Gf.Vec3d(0.5 * r * c, 0.5 * r * s, 0.01))
        x.AddRotateZOp().Set(float(np.degrees(a)))
        x.AddScaleOp().Set(Gf.Vec3f(r, 0.018, 0.012))
        UsdShade.MaterialBindingAPI.Apply(arm.GetPrim()).Bind(dark)
        disc = UsdGeom.Cylinder.Define(st, f"/uav/rotor{k}")
        disc.CreateRadiusAttr(0.09)
        disc.CreateHeightAttr(0.004)
        disc.CreateAxisAttr("Z")
        UsdGeom.Xformable(disc).AddTranslateOp().Set(Gf.Vec3d(r * c, r * s, 0.035))
        UsdShade.MaterialBindingAPI.Apply(disc.GetPrim()).Bind(grey)
    st.GetRootLayer().Save()
    log(f"robot: plain quadrotor -> {dst.name}")


# ------------------------------------------------------------------ mission

def load_tracks(csv_path):
    import csv
    rows = {}
    for r in csv.DictReader(open(csv_path)):
        rows.setdefault(r["robot"], []).append(r)
    out = {}
    for name, rr in rows.items():
        t = np.array([float(r["t"]) for r in rr])
        o = np.argsort(t, kind="stable")
        out[name] = dict(t=t[o], xyz=np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rr])[o],
                         yaw=np.unwrap(np.array([float(r["yaw"]) for r in rr])[o]),
                         state=np.array([r["state"] for r in rr])[o])
    return out


def bare_ground(twin):
    d = ROOT / "assets/twin" / twin
    meta = json.loads((d / "ground.json").read_text())
    h = np.load(d / "ground_height.npy").astype(np.float64)
    g = d / "ground_ground.npy"
    if g.exists():
        gg = np.load(g).astype(np.float64)
        if gg.shape == h.shape:
            h = np.where(np.isfinite(gg), gg, h)
    sem = np.load(d / "ground_semantic.npy")
    return h, float(meta.get("mesh_res", 0.25)), float(np.median(h[sem == 0]) if (sem == 0).any() else np.median(h))


def build_scene(out, a, twin_root, gs_file, robot_files, tracks, ground, res, gz):
    st = Usd.Stage.CreateNew(str(out / "scene.usda"))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    world = UsdGeom.Xform.Define(st, "/World")
    st.SetDefaultPrim(world.GetPrim())
    t_end = max(float(tr["t"][-1]) for tr in tracks.values())
    st.SetStartTimeCode(0.0)
    st.SetEndTimeCode(t_end)
    st.SetTimeCodesPerSecond(a.speed)
    st.SetFramesPerSecond(30.0)

    # twin (visual + collision), structure tiles hidden: the splats draw them
    tw = st.DefinePrim("/World/Twin", "Xform")
    tw.GetReferences().AddReference("./" + twin_root.relative_to(out).as_posix())
    hidden = 0
    if gs_file is not None and a.gs_twin != "all":
        for c in tw.GetChild("Visual").GetChildren():
            n = c.GetName()
            if n != "sky" and not (a.gs_twin == "ground" and n.startswith("g_")):
                UsdGeom.Imageable(c).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                hidden += 1
    UsdPhysics.Scene.Define(st, "/World/PhysicsScene").CreateGravityMagnitudeAttr(9.81)

    # splats: the NuRec Volume transform set to identity (the export's normalizing transform misplaces them)
    if gs_file is not None:
        gs = st.DefinePrim("/World/GS", "Xform")
        gs.GetReferences().AddReference("./" + gs_file.relative_to(out).as_posix())
        nv = 0
        for p in Usd.PrimRange(gs):
            if p.GetTypeName() == "Volume":
                for op in UsdGeom.Xformable(p).GetOrderedXformOps():
                    if op.GetOpType() == UsdGeom.XformOp.TypeTransform:
                        op.Set(Gf.Matrix4d(1.0))
                nv += 1
            elif p.GetName() == "Cameras" and p.GetParent().GetParent() == gs:
                p.SetActive(False)                      # the training cameras of the export
        log(f"scene: {nv} NuRec volume, {hidden} twin tiles hidden (gs-twin {a.gs_twin})")

    # robots + chase cameras, sampled at --rate Hz of planner time
    T = np.arange(0.0, t_end + 1e-9, 1.0 / a.rate)
    k_smooth = 1.0 - (1.0 - CHASE_SMOOTH_PER_S) ** (1.0 / a.rate)
    UsdGeom.Scope.Define(st, "/World/Robots")
    UsdGeom.Scope.Define(st, "/World/Cameras")
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    for i, (name, tr) in enumerate(sorted(tracks.items())):
        kind = "uav" if name.startswith("uav") else "ugv"
        prim = st.DefinePrim(f"/World/Robots/{name}", "Xform")
        prim.GetReferences().AddReference("./" + robot_files[kind].relative_to(out).as_posix())
        top, ori = xform_ops(prim)
        vis_attr = UsdGeom.Imageable(prim).CreateVisibilityAttr()
        cam = UsdGeom.Camera.Define(st, f"/World/Cameras/{name}_chase")
        f_mm, hfov = 18.0, 70.0
        ha = 2 * f_mm * np.tan(np.radians(hfov) / 2)
        cam.CreateFocalLengthAttr(f_mm)
        cam.CreateHorizontalApertureAttr(float(ha))
        cam.CreateVerticalApertureAttr(float(ha * 9 / 16))
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 2000.0))
        ct, co = xform_ops(cam.GetPrim())
        idx = np.clip(np.searchsorted(tr["t"], T, side="right") - 1, 0, len(tr["t"]) - 1)
        x = np.stack([np.interp(T, tr["t"], tr["xyz"][:, j]) for j in range(3)], 1)
        yaw = np.interp(T, tr["t"], tr["yaw"])
        vis = tr["state"][idx] != "absent"
        last, cyaw, prev_vis = None, None, None
        for t, p, y, v in zip(T, x, yaw, vis):
            if v:
                pos, q = TR.robot_pose(kind, p, y, True, ground, res)
                top.Set(Gf.Vec3d(*map(float, pos)), t)
                ori.Set(quat_xyzw(q), t)
                last = (pos, y)
                lo, hi = np.minimum(lo, pos[:2]), np.maximum(hi, pos[:2])
            if v != prev_vis:
                vis_attr.Set(UsdGeom.Tokens.inherited if v else UsdGeom.Tokens.invisible, t)
                prev_vis = v
            if last is not None:
                cyaw = last[1] if cyaw is None else cyaw + k_smooth * ((last[1] - cyaw + np.pi) % (2 * np.pi) - np.pi)
                d = CHASE[kind]
                eye = np.array([last[0][0] - d * np.cos(cyaw), last[0][1] - d * np.sin(cyaw), last[0][2] + 0.45 * d])
                tgt = np.array([last[0][0], last[0][1], last[0][2] + 0.1 * d])
                ct.Set(Gf.Vec3d(*map(float, eye)), t)
                co.Set(quat_of_R(look_R(eye, tgt)), t)
        log(f"scene: {name} ({kind}) {len(T)} samples, visible {vis.mean() * 100:.0f} % of the mission")

    # top view over the mission + an oblique overview as the opening viewport
    c, span = (lo + hi) / 2, float(max(hi - lo)) * 1.15
    hfov = 40.0
    z = gz + 0.5 * span / np.tan(np.radians(hfov) / 2)
    topc = UsdGeom.Camera.Define(st, "/World/Cameras/top")
    f_mm = 18.0
    ha = 2 * f_mm * np.tan(np.radians(hfov) / 2)
    topc.CreateFocalLengthAttr(f_mm)
    topc.CreateHorizontalApertureAttr(float(ha))
    topc.CreateVerticalApertureAttr(float(ha))
    topc.CreateClippingRangeAttr(Gf.Vec2f(float(max(1.0, z - gz - SKY_CLIP_M)), 4000.0))
    tt, to = xform_ops(topc.GetPrim())
    tt.Set(Gf.Vec3d(float(c[0]), float(c[1]), float(z)))
    to.Set(quat_of_R(np.eye(3)))
    eye = (float(c[0] - 0.55 * span), float(c[1] - 0.55 * span), float(gz + 0.45 * span))
    target = (float(c[0]), float(c[1]), float(gz))
    ov = UsdGeom.Camera.Define(st, "/World/Cameras/overview")
    ov.CreateFocalLengthAttr(18.0)
    ov.CreateHorizontalApertureAttr(float(2 * 18.0 * np.tan(np.radians(60) / 2)))
    ov.CreateVerticalApertureAttr(float(2 * 18.0 * np.tan(np.radians(60) / 2) * 9 / 16))
    ov.CreateClippingRangeAttr(Gf.Vec2f(0.5, 4000.0))
    ot, oo = xform_ops(ov.GetPrim())
    ot.Set(Gf.Vec3d(*eye))
    oo.Set(quat_of_R(look_R(eye, target)))

    rs = dict(RENDER_SETTINGS)
    cam_settings = {"boundCamera": "/OmniverseKit_Persp",
                    "Perspective": {"position": Gf.Vec3d(*eye), "target": Gf.Vec3d(*target)}}
    st.GetRootLayer().customLayerData = {"renderSettings": rs, "cameraSettings": cam_settings}
    st.GetRootLayer().documentation = (f"UMass {a.twin} digital twin demo: Gaussian splats over the twin, mission "
                                       f"replayed at {a.speed:g}x. Open, then press Play.")
    st.GetRootLayer().Save()
    return t_end, len(T)


def write_settings_snippet(path):
    lines = ["# Isaac Sim > Window > Script Editor: paste and run if the colours look washed out / too dark",
             "# (the render settings scene.usda asks for were not applied on open).", "import carb",
             "s = carb.settings.get_settings()"]
    for k, v in RENDER_SETTINGS.items():
        val = list(v) if isinstance(v, Gf.Vec3f) else v
        lines.append(f"s.set({'/' + k.replace(':', '/')!r}, {val!r})")
    path.write_text("\n".join(lines) + "\n")


def write_readme(path, a, t_end, robots, sizes):
    names = ", ".join(f"{n} ({'UAV' if n.startswith('uav') else 'UGV'})" for n in sorted(robots))
    path.write_text(f"""# UMass campus digital twin demo: {a.twin}

A digital twin of part of the UMass Amherst campus for NVIDIA Isaac Sim, with photoreal Gaussian splats trained on
drone photos (April 2023 survey) and a UGV / UAV team replaying a planned mission.

## Run

1. Isaac Sim 5.0 or newer (tested with 5.1 on an RTX 4090, 24 GB). No other software is needed.
2. Unzip, then in Isaac Sim: **File > Open > `scene.usda`** (loading takes a minute: ~{sizes['total_gb']:.1f} GB).
3. Press **Play**. The mission ({t_end:.0f} s planned) runs at {a.speed:g}x: about {t_end / a.speed / 60:.1f} min.
4. Cameras (viewport > camera menu): `/World/Cameras/overview`, `top`, and a chase camera per robot
   (`<robot>_chase`). Robots: {names}.

If the colours look wrong (washed out or too dark), run `set_render_settings.py` in Window > Script Editor once.

## What is in it

| path | content |
|---|---|
| `scene.usda` | the scene: twin, splats, robots, cameras, mission animation (time samples), render settings |
| `twin/` | the twin built from the campus photogrammetry point cloud: 3 cm ortho-textured ground, structures, sky, collision mesh |
| `gs/` | Gaussian splats (NVIDIA NuRec volume, trained with 3DGRUT); the ground splats are removed, the twin's ortho ground is drawn instead |
| `robots/` | Clearpath Warthog (visual only, BSD-licensed description) and a plain quadrotor |
| `mission/` | the robots' poses in the twin frame (`tracks_local.csv`: robot, t, x, y, z, yaw, state, UTM) and the planner's plan |

- Frame: metres, Z up, origin at UTM 18N {sizes['origin'][0]:.2f} E, {sizes['origin'][1]:.2f} N (twin local frame).
- The replay is kinematic: robots follow the recorded poses, physics is not driving them. The twin has a collision
  mesh and a physics scene, so objects dropped into it rest on the ground and buildings.
- Splats are visual only: no collision, and no depth in RGB-D sensors (NuRec volumes do not write depth). Buildings
  and trees come from the splats; the structure meshes are hidden but still collide.
- Seen from a few metres above the ground the splats get blurry (the training photos were taken ~120 m up).
""")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--twin", required=True)
    ap.add_argument("--variant", default="full")
    ap.add_argument("--gs", default=None, help="NuRec USDZ (hybrid: gs_strip_ground.py --twin)")
    ap.add_argument("--gs-twin", default="ground", choices=["none", "ground", "all"],
                    help="twin visual tiles kept under the splats (ground: hybrid twin)")
    ap.add_argument("--tracks", required=True, help="tracks_local.csv of a replay (replay_trajectories.py)")
    ap.add_argument("--plan", default=None, help="the planner's plan.json, copied to mission/")
    ap.add_argument("--rate", type=float, default=2.0, help="pose samples per planner second")
    ap.add_argument("--speed", type=float, default=30.0, help="planner seconds per real second at Play")
    ap.add_argument("--ugv-usd", default=str(ROOT / "assets/robots/usd/warthog/warthog_rigid.usd"))
    ap.add_argument("--uav-rest", type=float, default=0.04, help="UAV base height above its skids (m), as the tracks")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=str(ROOT / "data/demo"))
    ap.add_argument("--zip", action="store_true")
    a = ap.parse_args()

    out = Path(a.out) / a.name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    twin_root = localize_twin(a.twin, a.variant, out / "twin")
    gs_file = None
    if a.gs:
        (out / "gs").mkdir()
        gs_file = out / "gs" / f"{a.twin}_splats_nurec.usdz"
        shutil.copy2(a.gs, gs_file)
        log(f"splats: {Path(a.gs).stat().st_size / 1e9:.2f} GB -> {gs_file.relative_to(out)}")
    (out / "robots").mkdir()
    robot_files = dict(ugv=out / "robots/warthog.usdc", uav=out / "robots/uav.usdc")
    visual_robot(Path(a.ugv_usd), robot_files["ugv"])
    quad_uav(robot_files["uav"], a.uav_rest)
    (out / "mission").mkdir()
    shutil.copy2(a.tracks, out / "mission/tracks_local.csv")
    if a.plan:
        shutil.copy2(a.plan, out / "mission/plan.json")

    tracks = load_tracks(a.tracks)
    ground, res, gz = bare_ground(a.twin)
    t_end, n = build_scene(out, a, twin_root, gs_file, robot_files, tracks, ground, res, gz)
    nl, na = check_local(out / "scene.usda", out)
    log(f"scene.usda: {len(tracks)} robots, {n} samples each over {t_end:.0f} s; {nl} layers, {na} assets, all inside")
    write_settings_snippet(out / "set_render_settings.py")
    meta = json.loads((ROOT / "assets/twin" / a.twin / "ground.json").read_text())
    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    write_readme(out / "README.md", a, t_end, tracks, dict(total_gb=total / 1e9, origin=meta["origin"]))
    log(f"bundle: {total / 1e9:.2f} GB -> {out}")
    if a.zip:
        z = out.with_suffix(".zip")
        z.unlink(missing_ok=True)
        subprocess.run(["zip", "-r", "-1", "-q", z.name, out.name], cwd=out.parent, check=True)
        log(f"zip: {z.stat().st_size / 1e9:.2f} GB -> {z}")


if __name__ == "__main__":
    main()
