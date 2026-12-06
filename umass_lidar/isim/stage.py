"""Isaac Sim runtime: the twin stage, robots, cameras and synchronous rendering. Needs a running app (start_app).

Frames: USD cameras look along -Z with +Y up (x right). The robot camera prims are children of the camera link,
so they follow the body; their OpenCV optical pose (x right, y down, z forward) is camera_world @ USD_CAM_TO_CV.
Cameras render through Replicator render products; capture() renders the current state synchronously, so a pose set
just before is in the image (no one-frame lag).
"""
from __future__ import annotations

import numpy as np
import omni.usd
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from .. import rig
from ..rig import D455

# USD camera axes (x right, y up, z back) -> OpenCV optical axes (x right, y down, z forward)
USD_CAM_TO_CV = np.diag([1.0, -1.0, -1.0])
# robot link axes (x forward, y left, z up) -> USD camera axes looking along the link's +x, image up = link +z
LINK_TO_USDCAM = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=np.float64)
SKY_CLIP_M = 150.0
WARMUP_FRAMES = 10


def _rep():
    import omni.replicator.core as rep
    return rep


class World:
    """The open stage, optional physics (isaacsim.core.api.World), and capture()."""

    def __init__(self, stage, physics=None):
        self.stage, self.physics = stage, physics
        self._cams = []
        self._warm = False

    def capture(self, subframes=1):
        """Render every camera for the current state (robots posed / physics stepped) and fetch the images. The first
        call renders WARMUP_FRAMES extra frames first (textures / shaders finish loading)."""
        rep = _rep()
        if not self._warm:
            for _ in range(WARMUP_FRAMES):
                rep.orchestrator.step(rt_subframes=subframes, delta_time=0.0, pause_timeline=False)
            self._warm = True
        rep.orchestrator.step(rt_subframes=subframes, delta_time=0.0, pause_timeline=False)
        for c in self._cams:
            c._fetch()

    def step(self, render=False):
        """One physics step (physics worlds only); render=True also refreshes the viewport."""
        self.physics.step(render=render)


def new_stage():
    ctx = omni.usd.get_context()
    ctx.new_stage()
    st = ctx.get_stage()
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.Xform.Define(st, "/World")
    st.SetDefaultPrim(st.GetPrimAtPath("/World"))
    return st


def open_twin(paths, physics=False, dt=1 / 240):
    """New stage with the twin (twin_usd.ensure_twin_usd paths) at /World/Twin. physics=True adds a physics scene
    (isaacsim.core.api.World: gravity -Z 9.81, TGS, PhysX step dt) whose reset / steps the caller drives
    (physics.PhysicsWorld)."""
    st = new_stage()
    tw = st.DefinePrim("/World/Twin", "Xform")
    tw.GetReferences().AddReference(str(paths["root"]))
    rep = _rep()
    rep.orchestrator.set_capture_on_play(False)
    _render_settings()
    phys = None
    if physics:
        from isaacsim.core.api import World as CoreWorld
        phys = CoreWorld(stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=dt, backend="numpy", device="cpu")
        ps = phys.get_physics_context()
        ps.set_gravity(-9.81)
        ps.enable_gpu_dynamics(False)
        ps.set_solver_type("TGS")
    return World(st, phys)


def add_gaussians(world, usdz, keep_twin=False, path="/World/GS", offset=None):
    """Gaussian splatting (3DGRUT NuRec USDZ, scripts/train_gs.py) as the visual layer of an open twin stage.

    The splats are in the twin's local frame (scripts/export_gs_*.py), so the twin's collision stays exactly under
    them; its visual tiles are hidden (keep_twin=False) except the sky, all kept (True), or only the ground tiles kept
    ("ground": hybrid twin, terrain from the ortho-textured ground mesh, everything above it from the splats; use a
    USDZ without the ground splats, scripts/gs_strip_ground.py). offset: translation (m) of the splats into this twin's
    frame when they were trained in another one. The NuRec export puts a "normalizing" transform on the Volume that
    assumes the cameras' mean down vector is world down (wrong for the aerial photos), so the Volume transform is
    replaced by identity here, on this stage only (the USDZ is not modified). Returns the number of NuRec volumes."""
    from pathlib import Path

    import carb
    st = world.stage
    prim = st.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(str(Path(usdz).resolve()))
    if offset is not None:
        _set_xform(prim, np.asarray(offset, float), np.eye(3))
    vols = [p for p in Usd.PrimRange(prim) if p.GetTypeName() == "Volume"]
    for v in vols:
        for op in UsdGeom.Xformable(v).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTransform:
                op.Set(Gf.Matrix4d(1.0))
    if keep_twin is not True:
        vis = st.GetPrimAtPath("/World/Twin/Visual")
        for child in (vis.GetChildren() if vis else []):
            n = child.GetName()
            if n != "sky" and not (keep_twin == "ground" and n.startswith("g_")):
                UsdGeom.Imageable(child).MakeInvisible()
    s = carb.settings.get_settings()
    # NuRec composites its radiance after tone mapping (the exported layer asks for these): the splat colours stay
    # the photos' colours under the twin's linear tonemap
    s.set("/rtx/post/registeredCompositing/invertToneMap", True)
    s.set("/rtx/post/registeredCompositing/invertColorCorrection", True)
    s.set("/rtx/matteObject/visibility/secondaryRays", True)
    return len(vols)


def _render_settings():
    """Plain, repeatable images: no motion blur / DLSS frame generation / auto exposure drift."""
    import carb
    s = carb.settings.get_settings()
    s.set("/rtx/post/motionblur/enabled", False)
    s.set("/rtx/post/dlss/execMode", 0)
    s.set("/rtx/post/histogram/enabled", False)          # auto exposure off
    s.set("/rtx/post/tonemap/op", 1)                     # linear tone mapping (+ sRGB): see twin_usd.EMISSIVE_SCALE
    s.set("/rtx/post/tonemap/filmIso", 100.0)
    s.set("/rtx/post/tonemap/cm2Factor", 1.0)
    s.set("/rtx/post/tonemap/fNumber", 1.0)
    s.set("/rtx/post/tonemap/whitepoint", [1.0, 1.0, 1.0])
    s.set("/rtx/sceneDb/ambientLightIntensity", 0.0)
    s.set("/rtx/directLighting/sampledLighting/enabled", True)
    s.set("/app/renderer/skipMaterialLoading", False)


# ---------------------------------------------------------------- cameras

def _set_xform(prim, pos, R):
    x = UsdGeom.Xformable(prim)
    ops = x.GetOrderedXformOps()
    if len(ops) != 2:
        x.ClearXformOpOrder()
        ops = [x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble), x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)]
    q = Gf.Matrix3d(*np.asarray(R, float).T.ravel()).ExtractRotation().GetQuat()   # Gf is row-vector: pass R^T
    ops[0].Set(Gf.Vec3d(*map(float, pos)))
    ops[1].Set(Gf.Quatd(q.GetReal(), *q.GetImaginary()))


def look_R(eye, target, up=(0.0, 0.0, 1.0)):
    """World rotation of a USD camera at eye looking at target (-Z towards it, +Y as close to up as possible)."""
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    if np.linalg.norm(x) < 1e-9:                     # looking straight up / down: keep image up = +Y world
        x = np.cross(f, (0.0, 1.0, 0.0))
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return np.stack([x, y, -f], 1)


class Camera:
    """Pinhole camera prim + render product. hfov in degrees, square pixels (vertical fov from the aspect)."""

    def __init__(self, world, path, width, height, hfov, near=0.05, far=2000.0, depth=False, parent_link=None):
        self.world, self.w, self.h, self.hfov = world, width, height, hfov
        st = world.stage
        cam = UsdGeom.Camera.Define(st, path)
        f_mm = 18.0                                   # any focal length; the apertures set the fov
        ha = 2 * f_mm * np.tan(np.radians(hfov) / 2)
        cam.CreateFocalLengthAttr(f_mm)
        cam.CreateHorizontalApertureAttr(float(ha))
        cam.CreateVerticalApertureAttr(float(ha * height / width))
        cam.CreateClippingRangeAttr(Gf.Vec2f(near, far))
        cam.CreateProjectionAttr("perspective")
        self.prim, self.path = cam.GetPrim(), path
        rep = _rep()
        self.rp = rep.create.render_product(path, (width, height))
        self.rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb_ann.attach([self.rp])
        self.depth_ann = None
        if depth:
            self.depth_ann = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
            self.depth_ann.attach([self.rp])
        self._rgb = self._depth = None
        world._cams.append(self)
        self.K = rig.pinhole_K(dict(width=width, height=height, hfov=hfov))

    def set_pose(self, pos, R):
        _set_xform(self.prim, pos, R)

    def look(self, eye, target):
        self.set_pose(eye, look_R(eye, target))

    def _fetch(self):
        d = self.rgb_ann.get_data()
        self._rgb = np.asarray(d)[..., :3].copy() if d is not None and np.size(d) else None
        if self.depth_ann is not None:
            self._depth = np.asarray(self.depth_ann.get_data(), np.float32).copy()

    def image(self):
        """uint8 HxWx3 of the last World.capture()."""
        return self._rgb

    def world_pose(self):
        """4x4 camera-to-world of the USD camera (x right, y up, z back)."""
        M = np.array(UsdGeom.Xformable(self.prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        return M.T                                        # Gf row-vector convention -> column-vector 4x4

    def optical_pose(self):
        T = self.world_pose().copy()
        T[:3, :3] = T[:3, :3] @ USD_CAM_TO_CV
        return T


class TopDownCamera(rig.TopDownView):
    """Straight-down camera, north up / east right (or turned by theta, rad CCW), with rig.TopDownView's
    world -> pixel projection for overlays."""

    def __init__(self, world, center_xy, span_xy, ground_z, width=1080, height=1080, hfov=40.0, theta=0.0,
                 far=2000.0, path="/World/Cameras/top"):
        super().__init__(center_xy, span_xy, ground_z, width, height, hfov, theta)
        # RTX draws back faces, so the sky dome (texture.write_sky, r 400 m) is opaque from outside: a camera above it
        # clips everything higher than SKY_CLIP_M above the ground (Isaac Gym culls the dome's back faces instead)
        near = max(1.0, self.z - ground_z - SKY_CLIP_M)
        self.cam = Camera(world, path, width, height, hfov, near=near, far=far)
        c, s = np.cos(self.theta), np.sin(self.theta)
        self.cam.set_pose([self.cx, self.cy, self.z], np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]))

    def image(self):
        return self.cam.image()


class ChaseCamera:
    """Third-person camera behind a robot (same framing as the Isaac Gym backend), yaw smoothed."""

    def __init__(self, world, dist, width=960, height=540, hfov=70.0, path="/World/Cameras/chase"):
        self.dist, self.w, self.h = dist, width, height
        self.cam = Camera(world, path, width, height, hfov, near=0.05, far=2000.0)
        self.yaw = None

    def place(self, pos, yaw, smooth=0.15):
        self.yaw = rig.smooth_yaw(self.yaw, yaw, smooth)
        self.look(*rig.chase_eye(pos, self.yaw, self.dist))

    def look(self, eye, target):
        self.cam.look(eye, target)

    def image(self):
        return self.cam.image()


class RGBDCamera:
    """D455-like pinhole RGB-D camera on a robot's camera link (ideal depth, saved as uint16 mm, 0 = out of range).
    Mounted like the Isaac Gym backend: 1.5 cm ahead of the link origin, pitched down by pitch_down_deg."""

    def __init__(self, world, robot, pitch_down_deg=0.0, spec=D455):
        self.spec, self.robot = spec, robot
        link = robot.link_path(robot.cfg["camera_link"])
        p = np.radians(pitch_down_deg)
        Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])   # +pitch about link y
        self.cam = Camera(world, f"{link}/d455_cam", spec["width"], spec["height"], spec["hfov"], near=0.05,
                          far=1500.0, depth=True)
        self.cam.set_pose([0.015, 0.0, 0.0], Ry @ LINK_TO_USDCAM)
        self.K = rig.pinhole_K(spec)

    def read(self):
        """(rgb uint8 HxWx3, depth uint16 mm HxW, valid fraction) of the last World.capture()."""
        sp = self.spec
        d = self.cam._depth
        ok = np.isfinite(d) & (d >= sp["depth_min"]) & (d <= sp["depth_max"])
        return self.cam.image(), np.where(ok, d * 1000.0, 0).astype(np.uint16), float(ok.mean())

    def optical_pose(self):
        return self.cam.optical_pose()


# ---------------------------------------------------------------- robots

class PosedRobot:
    """A robot USD referenced under /World/Robots/<name> and posed directly (no physics: kinematic replay)."""

    def __init__(self, world, usd_path, name, kind, cfg=None):
        self.world, self.name, self.kind, self.cfg = world, name, kind, cfg
        self.path = f"/World/Robots/{name}"
        prim = world.stage.DefinePrim(self.path, "Xform")
        prim.GetReferences().AddReference(str(usd_path))
        self.prim = prim
        # the replay never simulates: keep PhysX from treating the robot as a dynamic body
        for p in Usd.PrimRange(prim):
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                p.GetAttribute("physics:rigidBodyEnabled").Set(False)
            if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        self.set(np.array([0.0, 0.0, -500.0]), np.array([0.0, 0.0, 0.0, 1.0]))

    def link_path(self, link):
        for p in Usd.PrimRange(self.prim):
            if p.GetName() == link:
                return str(p.GetPath())
        raise KeyError(f"{self.name}: link {link} not found")

    def set(self, pos, quat):
        """Base pose (xyz, quat xyzw)."""
        _set_xform(self.prim, pos, rig.quat_to_R(quat))

    def world_pose(self):
        """4x4 base-link-to-world as rendered."""
        M = np.array(UsdGeom.Xformable(self.prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        return M.T


def measure_rest(ugv_usd, uav_usd, seconds=1.5, dt=1 / 120):
    """Base-link height above flat ground of the resting UGV and UAV (rigid USDs), from a short settle on a static
    box in a stage of its own (the replay stage has no collision). Leaves an empty stage behind."""
    from isaacsim.core.api import World as CoreWorld
    st = new_stage()
    g = UsdGeom.Cube.Define(st, "/World/Ground")
    g.CreateSizeAttr(1.0)
    gx = UsdGeom.Xformable(g)
    gx.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.5))
    gx.AddScaleOp().Set(Gf.Vec3f(100, 100, 1))
    UsdPhysics.CollisionAPI.Apply(g.GetPrim())
    bodies = []
    for name, usd, xyz in (("ugv", ugv_usd, (0.0, 0.0, 0.9)), ("uav", uav_usd, (5.0, 0.0, 0.3))):
        prim = st.DefinePrim(f"/World/{name}", "Xform")
        prim.GetReferences().AddReference(str(usd))
        _set_xform(prim, xyz, np.eye(3))
        bodies.append(st.GetPrimAtPath(f"/World/{name}/base_link"))
    w = CoreWorld(stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=dt, backend="numpy")
    w.reset()
    for _ in range(int(seconds / dt)):
        w.step(render=False)
    z = [float(UsdGeom.Xformable(b).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()[2])
         for b in bodies]
    w.stop()
    w.clear_instance()
    new_stage()
    return z[0], z[1]
