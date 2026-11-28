"""Isaac Gym helpers shared by the experiment scripts (import isaacgym before torch/this module)."""
from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from isaacgym import gymapi

from .mesh import load_glb_zup

ROOT = Path(__file__).resolve().parents[1]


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


def make_sim(dt=1 / 120):
    gym = gymapi.acquire_gym()
    sp = gymapi.SimParams()
    sp.up_axis = gymapi.UP_AXIS_Z
    sp.gravity = gymapi.Vec3(0, 0, -9.81)
    sp.dt = dt
    sp.substeps = 2
    sp.physx.solver_type = 1
    sp.physx.num_position_iterations = 6
    sp.physx.num_velocity_iterations = 1
    sp.physx.use_gpu = True
    sp.use_gpu_pipeline = False
    sim = gym.create_sim(0, 0, gymapi.SIM_PHYSX, sp)
    assert sim is not None, "create_sim failed"
    return gym, sim, sp


def set_baked_lighting(gym, sim, directional=0.04):
    """Render textures (almost) unlit. Isaac Gym shades as  tex * intensity * (ambient + max(0, n.l))
    (measured), so a tiny intensity with ambient = 1/intensity reproduces the baked colours on
    every surface orientation; `directional` is the residual top-light fraction that keeps the
    robot model readable."""
    i = directional
    gym.set_light_parameters(sim, 0, gymapi.Vec3(i, i, i), gymapi.Vec3(1 / i, 1 / i, 1 / i),
                             gymapi.Vec3(0.3, 0.2, 1.0))
    for k in (1, 2, 3):
        gym.set_light_parameters(sim, k, gymapi.Vec3(0, 0, 0), gymapi.Vec3(0, 0, 0), gymapi.Vec3(0, 0, 1))


@contextlib.contextmanager
def _quiet():
    """Silence C-level stdout / stderr (Isaac Gym asset-loader chatter) inside the block."""
    sys.stdout.flush(); sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1); os.dup2(null, 2)
        yield
    finally:
        os.dup2(saved[0], 1); os.dup2(saved[1], 2)
        for fd in (*saved, null):
            os.close(fd)


def _add_static_mesh(gym, sim, V, F):
    V = np.ascontiguousarray(V, dtype=np.float32)
    F = np.ascontiguousarray(F, dtype=np.uint32)
    tp = gymapi.TriangleMeshParams()
    tp.nb_vertices, tp.nb_triangles = len(V), len(F)
    tp.static_friction = tp.dynamic_friction = 1.0
    tp.restitution = 0.0
    gym.add_triangle_mesh(sim, V.flatten(), F.flatten(), tp)


COLLISION_FILES = {"mesh": "structure_collision.npz", "voxel": "structure_collision_voxel.npz"}


def flatten_cleared(V, twin_root, meta):
    """Lower the collision ground to the bare ground where the drivable-area edits say "this is ground"
    (ignored obstacle speckles, allow polygons; see nav.load_drivable_edits), so the 0.6 m obstacle
    stubs there do not stop a robot the planner sends through. Structure collision is not touched."""
    from . import nav
    gf, sf = twin_root / "ground_ground.npy", twin_root / "ground_semantic.npy"
    if not (gf.exists() and sf.exists()):
        return V
    g, sem = np.load(gf), np.load(sf)
    res = meta["mesh_res"]
    clear = nav.cleared_mask(sem.shape, res, sem != 0, nav.load_drivable_edits(twin_root)) & ((sem == 1) | (sem == 2))
    if not clear.any():
        return V
    ix = np.clip((V[:, 0] / res).astype(np.int64), 0, sem.shape[1] - 1)
    iy = np.clip((V[:, 1] / res).astype(np.int64), 0, sem.shape[0] - 1)
    hit = clear[iy, ix]
    V = V.copy()
    V[hit, 2] = g[iy[hit], ix[hit]]
    print(f"[twin] collision ground flattened on {hit.sum() * res * res:.0f} m2 (drivable-area edits)")
    return V


def drop_outside_ground(V, F, twin_root, meta, margin_m=2.0):
    """Ground collision faces over the no-data area outside the site (no-data connected to the map border),
    farther than margin_m from any data. Nothing can be planned there, and the Isaac Gym viewer crashes
    (segfault in draw_viewer) once all collision meshes together exceed about 21.5 M triangles, which
    the full 0.25 m ground grid plus the voxel structure collision does on a large site."""
    from scipy import ndimage
    sf = twin_root / "ground_semantic.npy"
    if not sf.exists():
        return F
    sem = np.load(sf)
    res = meta["mesh_res"]
    lab, _ = ndimage.label(sem == 3)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    outside = np.isin(lab, edge[edge > 0])
    outside = ndimage.binary_erosion(outside, iterations=max(1, int(round(margin_m / res))), border_value=1)
    c = np.asarray(V)[F].mean(1)
    ix = np.clip((c[:, 0] / res).astype(np.int64), 0, sem.shape[1] - 1)
    iy = np.clip((c[:, 1] / res).astype(np.int64), 0, sem.shape[0] - 1)
    drop = outside[iy, ix]
    if drop.any():
        print(f"[twin] ground collision: {drop.sum()} of {len(F)} faces outside the site (no data) removed")
    return F[~drop]


def drop_low_clutter(V, F, twin_root, meta, below_m=2.0, keep_margin_m=0.5):
    """Structure collision faces lower than below_m above the bare ground, over cells that the planner treats
    as ground (semantic ground, or speckles ignored by the drivable-area edits) and farther than keep_margin_m
    from any obstacle it still avoids. In LiDAR twins these are fragments meshed from a few low-branch or noise
    returns: too sparse to be an obstacle in the semantic grid, but they stop a robot on open paving.
    Only done while the speckle filter is on (nav.load_drivable_edits). Walls, cars, large trunks (still obstacles
    in the planner) and everything above below_m keep their collision; a pole as small as a speckle does not."""
    from scipy import ndimage

    from . import nav
    gf, sf = twin_root / "ground_ground.npy", twin_root / "ground_semantic.npy"
    edits = nav.load_drivable_edits(twin_root)
    if not (gf.exists() and sf.exists()) or not edits[0]["max_m2"]:
        return F
    g, sem = np.load(gf), np.load(sf)
    res = meta["mesh_res"]
    # allow polygons are not counted as ground here: a wall inside one keeps its 3D collision
    avoid = (sem != 0) & ~nav.speckle_mask(sem != 0, res, edits[0]["max_m2"])
    avoid = ndimage.binary_dilation(avoid, iterations=max(1, int(round(keep_margin_m / res))))
    c = V[F].mean(1)
    ix = np.clip((c[:, 0] / res).astype(np.int64), 0, sem.shape[1] - 1)
    iy = np.clip((c[:, 1] / res).astype(np.int64), 0, sem.shape[0] - 1)
    drop = ~avoid[iy, ix] & (c[:, 2] - g[iy, ix] < below_m)
    if drop.any():
        print(f"[twin] structure collision: {drop.sum()} low clutter faces over drivable ground removed "
              f"(speckle filter on; drivable_edits.json speckle_m2 = 0 keeps them)")
    return F[~drop]


def add_twin(gym, sim, twin_dir, meta, structure_collision="mesh"):
    """Collision trimesh (2.5D ground + low obstacle stubs) + textured visual tiles
    (ground tiles and 3D structure tiles, see scripts/build_twin.py). Returns (env, actor).
    structure_collision: which 3D structure collision to add next to the ground, both from
    scripts/build_collision.py -- "mesh" (simplified visual mesh, <variant>/structure_collision.npz),
    "voxel" (closed voxel shell from the point cloud, structure_collision_voxel.npz) or "none".
    True / False are accepted as "mesh" / "none"."""
    twin_dir = Path(twin_dir)
    mesh = load_glb_zup(twin_dir.parent / "ground.glb")
    V = flatten_cleared(np.asarray(mesh.vertices, np.float64), twin_dir.parent, meta)
    _add_static_mesh(gym, sim, V, drop_outside_ground(V, np.asarray(mesh.faces), twin_dir.parent, meta))
    mode = {True: "mesh", False: "none", None: "none"}.get(structure_collision, structure_collision)
    if mode != "none":
        sc = twin_dir / COLLISION_FILES[mode]
        if sc.exists():
            d = np.load(sc)
            F = drop_low_clutter(d["V"], d["F"], twin_dir.parent, meta)
            _add_static_mesh(gym, sim, d["V"], F)
            print(f"[twin] structure collision ({mode}): {len(F)} faces")
        else:
            flag = " --mode voxel" if mode == "voxel" else ""
            print(f"[twin] no {sc.name}; structures are visual-only "
                  f"(run scripts/build_collision.py{flag} in the processing env)")

    o = gymapi.AssetOptions()
    o.fix_base_link = True
    o.disable_gravity = True
    with _quiet():      # one "Multiple textures per material not supported" line per tile otherwise
        vis = gym.load_asset(sim, str(twin_dir), "twin_visual.urdf", o)
    assert vis is not None, "twin visual failed to load"
    env = gym.create_env(sim, gymapi.Vec3(0, 0, 0), gymapi.Vec3(*meta["size_xy"], 60), 1)
    actor = gym.create_actor(env, vis, gymapi.Transform(), "twin_visual", -1, 0xFFFF)
    set_baked_lighting(gym, sim)
    return env, actor


def robot_config(name):
    reg = json.loads((ROOT / "assets/robots/robots.json").read_text())
    if name not in reg:
        raise KeyError(f"robot '{name}' not prepared; run scripts/prepare_robots.py "
                       f"(available: {list(reg)})")
    return reg[name]


class WheeledRobot:
    """Skid-steer robot actor driven by (v, w) commands."""

    def __init__(self, gym, sim, env, name, xy, yaw, h, res, actor_name=None, collision_filter=1):
        """collision_filter: bodies sharing a filter bit never collide, so one bit per robot switches
        self-collision off and keeps robot-robot collision on."""
        self.gym, self.env, self.cfg = gym, env, robot_config(name)
        ro = gymapi.AssetOptions()
        ro.default_dof_drive_mode = int(gymapi.DOF_MODE_VEL)
        ro.collapse_fixed_joints = False
        ro.density = 10.0   # links without <inertial> (decorations) must not add fake mass
        asset = gym.load_asset(sim, str(ROOT / "assets/robots"), self.cfg["urdf"], ro)
        dofs = gym.get_asset_dof_names(asset)
        self.is_left = np.array([n in self.cfg["left_wheels"] for n in dofs])
        self.is_right = np.array([n in self.cfg["right_wheels"] for n in dofs])
        t = gymapi.Transform()
        z = float(h[int(xy[1] / res), int(xy[0] / res)])
        t.p = gymapi.Vec3(xy[0], xy[1], z + self.cfg["wheel_radius"] * 2 + 0.15)
        t.r = gymapi.Quat.from_axis_angle(gymapi.Vec3(0, 0, 1), yaw)
        self.actor = gym.create_actor(env, asset, t, actor_name or name, 0, collision_filter)
        self.mass = sum(b.mass for b in gym.get_actor_rigid_body_properties(env, self.actor))
        props = gym.get_actor_dof_properties(env, self.actor)
        props["driveMode"].fill(gymapi.DOF_MODE_VEL)
        props["stiffness"].fill(0.0)
        props["damping"].fill(max(20.0, self.mass * 3.0))
        # per-wheel torque limit ~ robot weight at the rim: enough to skid-turn, not to climb walls
        props["effort"].fill(self.mass * 9.81 * self.cfg["wheel_radius"] * 1.0)
        gym.set_actor_dof_properties(env, self.actor, props)
        self.base = gym.find_actor_rigid_body_index(env, self.actor, "base_link", gymapi.DOMAIN_ACTOR)
        self.dt, self._wi = gym.get_sim_params(sim).dt, 0.0

    def state(self):
        """(pos xyz, quat xyzw, yaw, forward speed, yaw rate)"""
        st = self.gym.get_actor_rigid_body_states(self.env, self.actor, gymapi.STATE_ALL)
        p, q = st["pose"]["p"][self.base], st["pose"]["r"][self.base]
        lv, av = st["vel"]["linear"][self.base], st["vel"]["angular"][self.base]
        pos = np.array([p["x"], p["y"], p["z"]])
        quat = np.array([q["x"], q["y"], q["z"], q["w"]])
        yaw = np.arctan2(2 * (quat[3] * quat[2] + quat[0] * quat[1]),
                         1 - 2 * (quat[1] ** 2 + quat[2] ** 2))
        v = lv["x"] * np.cos(yaw) + lv["y"] * np.sin(yaw)
        return pos, quat, float(yaw), float(v), float(av["z"])

    def command(self, v, w):
        r, tr = self.cfg["wheel_radius"], self.cfg["track"]
        if self.cfg.get("yaw_feedback") and self.dt:
            # skid-steer scrub: the body yaws far slower than the wheel differential implies, so
            # close the loop on the measured yaw rate (PI, anti-windup clamp on the differential)
            wm = self.state()[4]
            self._wi = float(np.clip(self._wi + 6.0 * (w - wm) * self.dt, -12.0, 12.0))
            if abs(w) < 1e-3 and abs(v) < 1e-3:
                self._wi = 0.0
            w = w + 2.0 * (w - wm) + self._wi
        wl, wr = (v - w * tr / 2) / r, (v + w * tr / 2) / r
        tgt = np.where(self.is_left, wl, np.where(self.is_right, wr, 0.0)).astype(np.float32)
        self.gym.set_actor_dof_velocity_targets(self.env, self.actor, tgt)


class FollowViewer:
    """Interactive viewer whose camera can follow a robot in third person.

    targets: {name: (fn() -> (pos xyz, yaw), distance m)}. Keys: 1..9 follow that target, 0 free
    camera (normal Isaac Gym mouse / WASD control), LEFT/RIGHT orbit, UP/DOWN zoom, P pause,
    T toggles manual driving (I/K forward / back, J/L turn; read it with teleop()).
    The number keys work on the top row and on the numpad.

    overview: optional dict(center=(x, y), span=(sx, sy), ground_z, top_z) -> key M switches to a
    fixed top view of that area (north up; UP/DOWN zoom). follow="top" starts there.
    Trails: call track(name, pos) every step; each robot's travelled path is drawn as a line in its
    own colour (N toggles them). In the top view the lines are drawn above every structure and
    shifted so they still project onto the true ground position, so canopies never hide them."""

    TOP = "top"
    COLORS = [(1.0, 0.15, 0.15), (0.0, 0.85, 1.0), (1.0, 0.85, 0.0), (1.0, 0.2, 1.0), (0.2, 1.0, 0.2),
              (1.0, 0.55, 0.0), (0.45, 0.45, 1.0), (1.0, 1.0, 1.0), (0.0, 0.9, 0.6)]

    def __init__(self, gym, sim, env, targets, follow=None, overview=None, colors=None):
        self.gym, self.sim, self.env = gym, sim, env
        self.viewer = gym.create_viewer(sim, gymapi.CameraProperties())
        self.targets, self.names = targets, list(targets)
        self.overview = overview
        self.cur = follow if follow in targets or (follow == self.TOP and overview) else None
        self.colors = colors or {n: self.COLORS[i % len(self.COLORS)] for i, n in enumerate(self.names)}
        self.trails, self.show_trails = {n: [] for n in self.names}, True
        self.orbit, self.zoom, self.cam_yaw, self.paused = 0.0, 1.0, None, False
        self.manual, self.held = False, set()
        keys = {f"KEY_{i + 1}": f"follow{i}" for i in range(min(9, len(self.names)))}
        keys.update({f"KEY_NUMPAD_{i + 1}": f"follow{i}" for i in range(min(9, len(self.names)))})
        keys.update(KEY_NUMPAD_0="free", KEY_N="trails")
        if overview:
            keys.update(KEY_M="top")
        keys.update(KEY_0="free", KEY_LEFT="orbit+", KEY_RIGHT="orbit-", KEY_UP="zoom-", KEY_DOWN="zoom+",
                    KEY_P="pause", KEY_T="teleop", KEY_I="t_fwd", KEY_K="t_back", KEY_J="t_left", KEY_L="t_right",
                    KEY_U="t_sl", KEY_O="t_sr", KEY_Y="t_up", KEY_H="t_down", KEY_EQUAL="gain+", KEY_MINUS="gain-")
        self.gain = 1.0
        for k, name in keys.items():
            if hasattr(gymapi, k):
                gym.subscribe_viewer_keyboard_event(self.viewer, getattr(gymapi, k), name)
        print("[viewer] keys: " + "  ".join(f"{i + 1}=follow {n}" for i, n in enumerate(self.names)) +
              ("  M=top view (whole map)" if overview else "") +
              "  0=free camera  LEFT/RIGHT=orbit  UP/DOWN=zoom  N=trails on/off  P=pause  "
              "T=manual drive (I/K/J/L)", flush=True)

    def _events(self):
        for e in self.gym.query_viewer_action_events(self.viewer):
            if e.action.startswith("t_"):
                (self.held.add if e.value > 0 else self.held.discard)(e.action)
                continue
            if e.value <= 0:
                continue
            if e.action == "teleop":
                self.manual = not self.manual
                print(f"[viewer] manual drive {'ON (I/K forward/back, J/L turn)' if self.manual else 'OFF'}", flush=True)
            elif e.action.startswith("follow"):
                self.cur, self.cam_yaw, self.orbit = self.names[int(e.action[6:])], None, 0.0
            elif e.action == "free":
                self.cur = None
            elif e.action == "top":
                self.cur, self.zoom = self.TOP, 1.0
            elif e.action == "trails":
                self.show_trails = not self.show_trails
            elif e.action.startswith("orbit"):
                self.orbit += np.radians(15) * (1 if e.action[-1] == "+" else -1)
            elif e.action.startswith("zoom"):
                self.zoom = float(np.clip(self.zoom * (1.25 if e.action[-1] == "+" else 0.8), 0.3, 8.0))
            elif e.action == "pause":
                self.paused = not self.paused
            elif e.action.startswith("gain"):
                self.gain = float(np.clip(self.gain * (1.25 if e.action[-1] == "+" else 0.8), 0.1, 4.0))
                print(f"[viewer] teleop speed x{self.gain:.2f}", flush=True)

    def teleop(self, v_max, w_max=1.2):
        """(v, w) from the held I/K/J/L keys while manual drive is on, else None."""
        if not self.manual:
            return None
        h = self.held
        return (v_max * (("t_fwd" in h) - ("t_back" in h)), w_max * (("t_left" in h) - ("t_right" in h)))

    def axes(self):
        """Held teleop keys as (forward, left, up, yaw-left) in -1..1, times the speed gain (= / - keys):
        I/K forward / back, U/O strafe left / right, Y/H up / down, J/L turn left / right."""
        h, g = self.held, self.gain
        return (g * (("t_fwd" in h) - ("t_back" in h)), g * (("t_sl" in h) - ("t_sr" in h)),
                g * (("t_up" in h) - ("t_down" in h)), float(("t_left" in h) - ("t_right" in h)))

    def track(self, name, pos, min_step=0.25):
        """Append the robot's position to its trail (ignored until it has moved min_step)."""
        tr = self.trails[name]
        if not tr or np.linalg.norm(np.asarray(pos) - tr[-1]) >= min_step:
            tr.append(np.array(pos, dtype=np.float32))

    def _top_camera(self):
        """(camera xyz) of the fixed top view; never below the tallest structure."""
        o = self.overview
        w, hgt = self.gym.get_viewer_size(self.viewer).x, self.gym.get_viewer_size(self.viewer).y
        aspect = w / max(hgt, 1)
        H = max(o["span"][0], o["span"][1] * aspect) / 2 * 1.05 * self.zoom       # horizontal fov 90 deg
        return np.array([o["center"][0], o["center"][1], max(o["ground_z"] + H, o["top_z"] + 30.0)])

    def _draw_trails(self):
        self.gym.clear_lines(self.viewer)
        if not self.show_trails:
            return
        top = self._top_camera() if self.cur == self.TOP else None
        for name, tr in self.trails.items():
            if len(tr) < 2:
                continue
            P = np.array(tr, dtype=np.float32)
            P[:, 2] += 0.4
            offs = [np.zeros(3, np.float32)]
            if top is not None:
                # lift above every structure, scaled towards the camera axis so the projection is unchanged
                zl = self.overview["top_z"] + 5.0
                k = (top[2] - zl) / np.maximum(top[2] - P[:, 2], 1.0)
                P[:, :2] = top[:2] + (P[:, :2] - top[:2]) * k[:, None]
                P[:, 2] = zl
                w = 0.0012 * (top[2] - zl)                                        # ~3 px wide
                offs = [np.array(o, np.float32) * w for o in ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]
                c = P[-1]; r = 0.012 * (top[2] - zl)                              # marker ring at the robot
                a = np.linspace(0, 2 * np.pi, 17)
                ring = np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(17, c[2])]).astype(np.float32)
                segs = [np.hstack([ring[:-1], ring[1:]])]
            else:
                segs = []
            segs += [np.hstack([P[:-1] + o, P[1:] + o]) for o in offs]
            V = np.ascontiguousarray(np.vstack(segs), dtype=np.float32)
            C = np.ascontiguousarray(np.tile(np.array(self.colors[name], np.float32), (len(V), 1)))
            self.gym.add_lines(self.viewer, self.env, len(V), V, C)

    def _draw(self):
        self._draw_trails()
        if self.cur == self.TOP:
            cam = self._top_camera()
            o = self.overview                                   # tiny y offset: north up on screen
            self.gym.viewer_camera_look_at(self.viewer, self.env, gymapi.Vec3(cam[0], cam[1] - 1e-3 * cam[2], cam[2]),
                                           gymapi.Vec3(cam[0], cam[1], o["ground_z"]))
        elif self.cur is not None:
            fn, dist = self.targets[self.cur]
            pos, yaw = fn()
            if self.cam_yaw is None:
                self.cam_yaw = yaw
            self.cam_yaw += 0.03 * ((yaw - self.cam_yaw + np.pi) % (2 * np.pi) - np.pi)
            d, a = dist * self.zoom, self.cam_yaw + self.orbit
            cam = gymapi.Vec3(pos[0] - d * np.cos(a), pos[1] - d * np.sin(a), pos[2] + 0.45 * d)
            self.gym.viewer_camera_look_at(self.viewer, self.env, cam, gymapi.Vec3(pos[0], pos[1], pos[2] + 0.1 * d))
        self.gym.step_graphics(self.sim)
        self.gym.draw_viewer(self.viewer, self.sim, True)

    def step(self, sync=True):
        """Draw one frame. Returns False once the window is closed."""
        while True:
            if self.gym.query_viewer_has_closed(self.viewer):
                return False
            self._events()
            self._draw()
            if not self.paused:
                break
        if sync:
            self.gym.sync_frame_time(self.sim)
        return True

    def close(self):
        self.gym.clear_lines(self.viewer)
        self.gym.destroy_viewer(self.viewer)


class TopDownCamera:
    """Perspective camera looking straight down, north up / east right, with a simple
    world->pixel projection for drawing overlays."""

    def __init__(self, gym, env, center_xy, span_xy, ground_z, width=1080, height=1080, hfov=40.0):
        self.gym, self.env, self.w, self.h = gym, env, width, height
        cp = gymapi.CameraProperties()
        cp.width, cp.height, cp.horizontal_fov = width, height, hfov
        cp.near_plane, cp.far_plane = 1.0, 2000.0
        self.handle = gym.create_camera_sensor(env, cp)
        self.f = width / (2 * np.tan(np.radians(hfov) / 2))
        need = max(span_xy[0] / width, span_xy[1] / height)          # metres per pixel
        self.cx, self.cy = center_xy
        self.z = ground_z + need * self.f
        self.ground_z = ground_z
        t = gymapi.Transform()
        t.p = gymapi.Vec3(self.cx, self.cy, self.z)
        # camera axes (x fwd, y left, z up) -> world: fwd = -Z, left = -X, up = +Y
        t.r = gymapi.Quat(-0.5, 0.5, 0.5, 0.5)
        gym.set_camera_transform(self.handle, env, t)

    def project(self, xyz):
        xyz = np.atleast_2d(np.asarray(xyz, dtype=np.float64))
        z = xyz[:, 2] if xyz.shape[1] > 2 else np.full(len(xyz), self.ground_z)
        d = self.z - z
        u = self.w / 2 + self.f * (xyz[:, 0] - self.cx) / d
        v = self.h / 2 - self.f * (xyz[:, 1] - self.cy) / d
        return np.stack([u, v], 1).astype(np.int32)

    def image(self, sim):
        return self.gym.get_camera_image(sim, self.env, self.handle, gymapi.IMAGE_COLOR) \
            .reshape(self.h, self.w, 4)[..., :3].copy()


D455 = dict(width=1280, height=720, fps=30, hfov=87.0, depth_min=0.52, depth_max=20.0)


class RGBDCamera:
    """RealSense D455-like pinhole RGB-D camera rigidly attached to a robot link
    (ideal depth: no stereo noise / holes; depth saved as uint16 mm, 0 = out of range)."""

    def __init__(self, gym, env, robot, pitch_down_deg=0.0, spec=D455):
        self.gym, self.env, self.spec = gym, env, spec
        cp = gymapi.CameraProperties()
        cp.width, cp.height, cp.horizontal_fov = spec["width"], spec["height"], spec["hfov"]
        cp.near_plane, cp.far_plane = 0.05, 1500.0
        self.handle = gym.create_camera_sensor(env, cp)
        link = robot.cfg["camera_link"]
        body = gym.find_actor_rigid_body_handle(env, robot.actor, link)
        assert body >= 0, f"camera link {link} not found"
        lt = gymapi.Transform()
        lt.p = gymapi.Vec3(0.015, 0, 0)
        lt.r = gymapi.Quat.from_axis_angle(gymapi.Vec3(0, 1, 0), np.radians(pitch_down_deg))
        gym.attach_camera_to_body(self.handle, env, body, lt, gymapi.FOLLOW_TRANSFORM)
        self.lt = lt
        self.body = gym.find_actor_rigid_body_index(env, robot.actor, link, gymapi.DOMAIN_ACTOR)
        self.robot = robot
        fx = spec["width"] / (2 * np.tan(np.radians(spec["hfov"]) / 2))
        self.K = [[fx, 0, spec["width"] / 2], [0, fx, spec["height"] / 2], [0, 0, 1]]

    def read(self, sim):
        """(rgb uint8 HxWx3, depth uint16 mm HxW, valid fraction)"""
        sp = self.spec
        rgb = self.gym.get_camera_image(sim, self.env, self.handle, gymapi.IMAGE_COLOR) \
            .reshape(sp["height"], sp["width"], 4)[..., :3].copy()
        d = -self.gym.get_camera_image(sim, self.env, self.handle, gymapi.IMAGE_DEPTH)
        ok = np.isfinite(d) & (d >= sp["depth_min"]) & (d <= sp["depth_max"])
        return rgb, np.where(ok, d * 1000.0, 0).astype(np.uint16), float(ok.mean())

    def pose(self):
        """(xyz, quat xyzw) of the camera link in the world (not the optical frame, see optical_pose)."""
        st = self.gym.get_actor_rigid_body_states(self.env, self.robot.actor, gymapi.STATE_POS)
        p, q = st["pose"]["p"][self.body], st["pose"]["r"][self.body]
        return [float(p["x"]), float(p["y"]), float(p["z"])], [float(q["x"]), float(q["y"]), float(q["z"]), float(q["w"])]

    # Isaac Gym camera axes (x forward, y left, z up) -> OpenCV optical axes (x right, y down, z forward)
    _GYM_TO_CV = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)

    def optical_pose(self):
        """4x4 camera-to-world of the OpenCV optical frame (x right, y down, z forward), the frame in which
        K and the depth image of read() hold: X_world = T @ [z * K^-1 (u, v, 1), 1]."""
        from scipy.spatial.transform import Rotation
        p, q = self.pose()
        Rb = Rotation.from_quat(q).as_matrix()
        lq = self.lt.r
        Rl = Rotation.from_quat([lq.x, lq.y, lq.z, lq.w]).as_matrix()
        T = np.eye(4)
        T[:3, :3] = Rb @ Rl @ self._GYM_TO_CV
        T[:3, 3] = np.asarray(p) + Rb @ np.array([self.lt.p.x, self.lt.p.y, self.lt.p.z])
        return T


class ChaseCamera:
    """Third-person camera behind a robot (same framing as the viewer's follow mode), yaw smoothed."""

    def __init__(self, gym, env, dist, width=960, height=540, hfov=70.0):
        self.gym, self.env, self.w, self.h, self.dist = gym, env, width, height, dist
        cp = gymapi.CameraProperties()
        cp.width, cp.height, cp.horizontal_fov = width, height, hfov
        cp.near_plane, cp.far_plane = 0.05, 2000.0
        self.handle = gym.create_camera_sensor(env, cp)
        self.yaw = None

    def place(self, pos, yaw, smooth=0.15):
        """Move behind (pos, yaw); call before render_all_camera_sensors."""
        self.yaw = yaw if self.yaw is None else self.yaw + smooth * ((yaw - self.yaw + np.pi) % (2 * np.pi) - np.pi)
        d, a = self.dist, self.yaw
        self.gym.set_camera_location(self.handle, self.env,
                                     gymapi.Vec3(pos[0] - d * np.cos(a), pos[1] - d * np.sin(a), pos[2] + 0.45 * d),
                                     gymapi.Vec3(pos[0], pos[1], pos[2] + 0.1 * d))

    def image(self, sim):
        return self.gym.get_camera_image(sim, self.env, self.handle, gymapi.IMAGE_COLOR) \
            .reshape(self.h, self.w, 4)[..., :3].copy()
