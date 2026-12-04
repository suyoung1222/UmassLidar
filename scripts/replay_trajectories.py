#!/usr/bin/env python
"""Replay a UAV / UGV mission from the external multi-robot planner in a digital twin (kinematic, no controller).

    conda activate umasstwin
    M=~/data/UAV_UGV_trajectories/education_15tasks_9601001         # <M>_poses.csv (+ <M>_plan.json)

    # 1) alignment check only (no Isaac Gym): trajectories, tasks and road nodes on the twin's map
    python scripts/replay_trajectories.py $M --preview
    python scripts/replay_trajectories.py $M --preview --dx 2 --dy -1 --drot 0.5      # fine adjustment

    # 2) replay + videos: top view with every trajectory, and a third-person view of every robot
    python scripts/replay_trajectories.py $M --headless --record --record-chase --speed 30
    python scripts/replay_trajectories.py $M --stills 0 500 1300 2720                  # PNGs at planner times

How it works
    * <M>_poses.csv (robot, t, x, y, z, yaw, state at 10 Hz) drives every robot; <M>_plan.json only adds the
      tasks, road nodes and events to the drawings. The map is meta.map of the plan (or the file name prefix),
      i.e. configs/<map>.json.
    * Planner coordinates -> twin local metres with configs/traj_align/<map>.json (similarity: scale, rotation,
      offset; see umass_lidar/traj_replay.py). --dx/--dy [m], --drot [deg], --dscale adjust it on top.
    * The planner's altitude is not used as a height: a flying UAV is at max(ground + --agl, DSM + --clearance)
      (smoothed over --climb planner seconds), a recharging UAV sits on the UGV's deck, z = 0 on the ground.
      Take-off / landing are blended over --ramp planner seconds. UGVs sit on the ground, tilted to the slope.
    * Planner time = --t-start + video time x --speed. state "absent" hides the robot (moved under the ground).
    * The robots are posed every frame. The twin has no collision; how high a robot rests on the ground is measured
      once in a 1.5 s settle on a flat plane in a separate small sim.

Outputs in --out (default outputs/replay/<mission>_<time>/):
    alignment.png / alignment.json      aligned mission on map_base.png, the transform used
    tracks_local.csv                    every robot at 10 Hz in local metres (+ UTM), as replayed
    topview.mp4                         with --record: top view (--top: the planner's square upright, as in its
                                        figures; or north up), every trajectory in its colour, the robot's
                                        name riding on the head of its trajectory, tasks (white = open,
                                        grey = served), road nodes in use (green: depot, UGV goals, recharges), planner events
    <robot>_chase.mp4                   with --record-chase: third-person view behind every robot
    still_<t>_top.png, still_<t>_<robot>.png   with --stills
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from umass_lidar import fleet_plan as FP, traj_replay as TR  # noqa: E402

HIDE_Z = -500.0


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mission", help="<dir>/<name> or its _poses.csv / _plan.json")
    ap.add_argument("--config", default=None, help="twin config (default configs/<plan meta.map>.json)")
    ap.add_argument("--variant", default="full")
    ap.add_argument("--align", default=None, help="alignment json (default configs/traj_align/<map>.json)")
    ap.add_argument("--dx", type=float, default=0.0, help="extra shift east [m]")
    ap.add_argument("--dy", type=float, default=0.0, help="extra shift north [m]")
    ap.add_argument("--drot", type=float, default=0.0, help="extra rotation [deg, CCW] about the planner square centre")
    ap.add_argument("--dscale", type=float, default=1.0, help="extra scale about the planner square centre")
    ap.add_argument("--preview", action="store_true", help="only write alignment.png / alignment.json (no Isaac Gym)")
    ap.add_argument("--speed", type=float, default=30.0, help="planner seconds per video second")
    ap.add_argument("--fps", type=float, default=10.0, help="frame rate of the replay / videos")
    ap.add_argument("--t-start", type=float, default=0.0, help="planner time to start at [s]")
    ap.add_argument("--t-end", type=float, default=None, help="planner time to stop at [s] (default: mission end)")
    ap.add_argument("--agl", type=float, default=30.0, help="UAV flight height above ground [m]")
    ap.add_argument("--clearance", type=float, default=2.0, help="UAV min height above structures [m]")
    ap.add_argument("--climb", type=float, default=15.0, help="altitude smoothing window [planner s]")
    ap.add_argument("--ramp", type=float, default=30.0, help="vertical take-off / landing time [planner s]")
    ap.add_argument("--no-deconflict", action="store_true", help="UGVs exactly as planned, even where they overlap")
    ap.add_argument("--chase-dist-ugv", type=float, default=8.0, help="third-person camera distance behind a UGV [m]")
    ap.add_argument("--chase-dist-uav", type=float, default=6.0, help="third-person camera distance behind a UAV [m]")
    ap.add_argument("--uav-model", default="starling")
    ap.add_argument("--ugv-model", default="warthog")
    ap.add_argument("--top", choices=("square", "north", "full"), default="square",
                    help="top view framing: square = the planner's map square, turned so it is upright as in the "
                         "planner's figures (default); north = the mission area, north up; full = the whole twin, north up")
    ap.add_argument("--top-margin", type=float, default=0.04, help="margin around the planner square (fraction)")
    ap.add_argument("--record", action="store_true", help="write topview.mp4")
    ap.add_argument("--record-chase", action="store_true", help="write <robot>_chase.mp4 for every robot")
    ap.add_argument("--stills", type=float, nargs="+", default=None,
                    help="write top / chase PNGs at these planner times instead of videos")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--view", default="top", help="viewer camera at start: top, free, or a robot name")
    ap.add_argument("--hold", action="store_true", help="keep the viewer open at the end")
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def main():
    a = parse()
    mission = TR.load_mission(a.mission)
    mp = mission["meta"]["map"]
    config = a.config or str(ROOT / "configs" / f"{mp}.json")
    align = TR.Alignment.load(a.align or TR.default_alignment_path(mp), dx=a.dx, dy=a.dy, drot_deg=a.drot,
                              dscale=a.dscale)
    world = FP.load_world(config, a.variant, need_dsm=True)
    world["ground"] = TR.bare_ground(world)
    names = list(mission["robots"])
    colors = FP.colors_of([dict(name=n) for n in names])
    out = Path(a.out) if a.out else ROOT / "outputs/replay" / f"{mission['name']}_{time.strftime('%y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[replay] {mission['name']}: map {mp}, {', '.join(names)}, {mission['duration']:.0f} s planned; "
          f"{align.m_per_unit:.4f} m per planner unit, rotation {align.rot + align.drot:.2f} deg", flush=True)

    tracks0 = TR.build_tracks(mission, align, world, a.agl, a.clearance, a.ramp, a.climb, deconflict=not a.no_deconflict)
    TR.draw_overlay(world, mission, tracks0, align, colors, out / "alignment.png")
    (out / "alignment.json").write_text(json.dumps(dict(mission=mission["poses"], plan=mission["plan"], config=config,
                                                        alignment=align.as_dict()), indent=2))
    print(f"[replay] alignment -> {out / 'alignment.png'}", flush=True)
    if a.preview:
        return
    run(a, mission, world, align, colors, out)


def _quat_mul(q, r):
    x1, y1, z1, w1 = q
    x2, y2, z2, w2 = r
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def _quat_rot(q, v):
    qv = np.r_[v, 0.0]
    qc = np.array([-q[0], -q[1], -q[2], q[3]])
    return _quat_mul(_quat_mul(q, qv), qc)[:3]


def _quat_rpy(roll, pitch, yaw):
    """xyzw of R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = (np.cos(roll / 2), np.sin(roll / 2), np.cos(pitch / 2), np.sin(pitch / 2),
                              np.cos(yaw / 2), np.sin(yaw / 2))
    return np.array([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy])


def measure_rest(ugv_model, uav_model, seconds=1.5):
    """Base-link height above flat ground of a resting UGV and UAV, from a short settle in a small sim of its own
    (the replay sim has no collision)."""
    from isaacgym import gymapi
    from umass_lidar import sim as S
    gym, sim, sp = S.make_sim()
    pp = gymapi.PlaneParams()
    pp.normal = gymapi.Vec3(0, 0, 1)
    gym.add_ground(sim, pp)
    env = gym.create_env(sim, gymapi.Vec3(-20, -20, 0), gymapi.Vec3(20, 20, 5), 1)
    ugv = spawn_rigid(gym, sim, env, "ugv", ugv_model, np.array([0.0, 0.0, 0.9]), 0.0, "ugv", 1)
    uav = spawn_rigid(gym, sim, env, "uav", uav_model, np.array([5.0, 0.0, 0.3]), 0.0, "uav", 2)
    for _ in range(int(seconds / sp.dt)):
        gym.simulate(sim)
        gym.fetch_results(sim, True)
    z = [float(gym.get_actor_rigid_body_states(env, a, gymapi.STATE_POS)["pose"]["p"][0]["z"]) for a in (ugv, uav)]
    gym.destroy_sim(sim)
    return z[0], z[1]


def spawn_rigid(gym, sim, env, kind, model, xyz, yaw, name, collision_filter):
    """The robot as ONE rigid body: every joint of its URDF made fixed and collapsed. Posing an articulation with
    set_actor_rigid_body_states is unreliable in Isaac Gym (child links of the Warthog's rocker were placed at the
    wrong joint angle), and a replay needs no joints."""
    import re
    from isaacgym import gymapi
    from umass_lidar import uav as U
    from umass_lidar.sim_assets import robot_config
    urdf = ROOT / "assets/robots" / robot_config(model)["urdf"] if kind == "ugv" else U.write_quad_urdf(p=U.MODELS[model])
    rigid = urdf.with_name(urdf.stem + "_rigid.urdf")
    rigid.write_text(re.sub(r'type="(continuous|revolute|prismatic|floating|planar)"', 'type="fixed"', urdf.read_text()))
    o = gymapi.AssetOptions()
    o.collapse_fixed_joints = True
    o.density = 10.0            # links without <inertial> (decorations) must not add fake mass
    asset = gym.load_asset(sim, str(rigid.parent), rigid.name, o)
    t = gymapi.Transform()
    t.p = gymapi.Vec3(*map(float, xyz))
    t.r = gymapi.Quat.from_axis_angle(gymapi.Vec3(0, 0, 1), yaw)
    actor = gym.create_actor(env, asset, t, name, 0, collision_filter)
    assert gym.get_actor_rigid_body_count(env, actor) == 1, f"{rigid}: expected one rigid body"
    return actor


class Posed:
    """A robot actor that is posed every frame (rigid bodies keep their offsets to the base; spawn_rigid gives one)."""

    def __init__(self, gym, env, actor, base, kind, name):
        from isaacgym import gymapi
        self.gym, self.env, self.actor, self.base, self.kind, self.name = gym, env, actor, base, kind, name
        self.STATE_ALL = gymapi.STATE_ALL
        self.pos, self.yaw, self.state, self.visible, self.last = np.zeros(3), 0.0, "", False, None

    def base_pose(self):
        st = self.gym.get_actor_rigid_body_states(self.env, self.actor, self.STATE_ALL)
        p, q = st["pose"]["p"][self.base], st["pose"]["r"][self.base]
        return np.array([p["x"], p["y"], p["z"]], float), np.array([q["x"], q["y"], q["z"], q["w"]], float)

    def freeze(self):
        """Store every body's pose relative to the base, and a zero-velocity state array to write."""
        st = self.gym.get_actor_rigid_body_states(self.env, self.actor, self.STATE_ALL)
        bp, bq = self.base_pose()
        bqi = np.array([-bq[0], -bq[1], -bq[2], bq[3]])
        self.rel = []
        for i in range(len(st)):
            p, q = st["pose"]["p"][i], st["pose"]["r"][i]
            pi = np.array([p["x"], p["y"], p["z"]], float)
            qi = np.array([q["x"], q["y"], q["z"], q["w"]], float)
            self.rel.append((_quat_rot(bqi, pi - bp), _quat_mul(bqi, qi)))
        self.states = st.copy()
        for k in ("x", "y", "z"):
            self.states["vel"]["linear"][k] = 0.0
            self.states["vel"]["angular"][k] = 0.0

    def set(self, pos, quat):
        st = self.states
        for i, (rp, rq) in enumerate(self.rel):
            p = pos + _quat_rot(quat, rp)
            q = _quat_mul(quat, rq)
            st["pose"]["p"][i] = tuple(p)
            st["pose"]["r"][i] = tuple(q)
        self.gym.set_actor_rigid_body_states(self.env, self.actor, st, self.STATE_ALL)


def run(a, mission, world, align, colors, out):
    from isaacgym import gymapi  # noqa: F401  (before anything that pulls in torch)
    import cv2
    from umass_lidar import sim as S

    h, res, sem, size, origin = world["h"], world["res"], world["sem"], world["size_xy"], world["origin"]
    if world["dsm"] is not None:            # chase cameras keep clear of buildings (roof cells), not of tree canopies
        from scipy import ndimage
        roof = ndimage.maximum_filter(sem == 2, size=2 * int(round(1.5 / res)) + 1)
        world["cam_dsm"] = np.where(roof, world["dsm"], h)
    ugv_base, uav_rest = measure_rest(a.ugv_model, a.uav_model)
    print(f"[replay] resting base height above ground: UGV {ugv_base:.3f} m, UAV {uav_rest:.3f} m "
          f"(UAV on the UGV deck at +{ugv_base + TR.UGV_DECK_M + uav_rest:.2f} m)", flush=True)
    gym, sim, sp = S.make_sim()
    env, _ = S.add_twin(gym, sim, world["twin"], world["meta"], collision=False)   # posed, never simulated
    robots = []
    for i, name in enumerate(mission["robots"]):
        kind = mission["robots"][name]["type"]
        actor = spawn_rigid(gym, sim, env, kind, a.ugv_model if kind == "ugv" else a.uav_model,
                            np.array([0.0, 0.0, HIDE_Z]), 0.0, name, 1 << (i % 16))
        p = Posed(gym, env, actor, 0, kind, name)
        p.view_dist = a.chase_dist_ugv if kind == "ugv" else a.chase_dist_uav
        p.freeze()
        robots.append(p)
    tracks = TR.build_tracks(mission, align, world, a.agl, a.clearance, a.ramp, a.climb,
                             ugv_base=ugv_base, uav_rest=uav_rest, deconflict=not a.no_deconflict)
    for nm, tr in tracks.items():
        if tr["type"] == "ugv" and (tr["lag"].max() > 0.05 or np.abs(tr["offset"]).max() > 0.05):
            print(f"[replay] {nm}: kept clear of the UGVs before it: max lag {tr['lag'].max():.0f} s, "
                  f"max sideways {np.abs(tr['offset']).max():.1f} m", flush=True)
    write_tracks(out / "tracks_local.csv", tracks, origin)

    def pose_all(T):
        for p in robots:
            tr = tracks[p.name]
            pos, yaw, state, vis = TR.sample(tr, T)
            p.state, p.visible = state, vis
            if not vis:
                pos = np.r_[pos[:2], HIDE_Z]
                quat = _quat_rpy(0.0, 0.0, yaw)
            elif p.kind == "ugv":
                c, s = np.cos(yaw), np.sin(yaw)
                L, W = 0.7, 0.55
                hz = TR._grid(world["ground"], res, np.array([pos[:2] + [L * c, L * s], pos[:2] - [L * c, L * s],
                                                pos[:2] + [-W * s, W * c], pos[:2] - [-W * s, W * c]]))
                pitch = -np.arctan2(hz[0] - hz[1], 2 * L)
                roll = np.arctan2(hz[2] - hz[3], 2 * W)
                quat = _quat_rpy(roll, pitch, yaw)
            else:
                quat = _quat_rpy(0.0, 0.0, yaw)
            p.pos, p.yaw = pos, yaw
            if vis:
                p.last = (pos.copy(), yaw)
            p.set(pos, quat)

    # ---- cameras
    ground = h[sem == 0] if (sem == 0).any() else h
    gz = float(np.median(ground))
    top_z = float(np.nanmax(world["dsm"])) if world["dsm"] is not None else float(h.max()) + 30.0
    if a.top == "full":
        center, span = size / 2, size
    else:
        center, span = TR.mission_bounds(tracks)
    tasks = TR.task_points(mission, align)
    nodes = [align.to_local(np.array([mission["nodes"][k]], float))[0] for k in mission["used_nodes"]]   # depot + used
    want_top = a.record or a.stills
    top = None
    if want_top and a.top == "square":
        side = 10000.0 * align.m_per_unit * (1 + 2 * a.top_margin)
        top = SquareTopCamera(gym, env, align.to_local(np.array([[5000.0, -5000.0]]))[0], side,
                              np.radians(align.rot + align.drot), gz)
    elif want_top:
        top = S.TopDownCamera(gym, env, center, span, gz, width=1080, height=1080, hfov=30.0)
    chases = {p.name: S.ChaseCamera(gym, env, p.view_dist) for p in robots} if (a.record_chase or a.stills) else {}

    viewer = None
    if not a.headless:
        targets = {p.name: ((lambda p=p: (p.last or (p.pos, p.yaw))), p.view_dist) for p in robots}
        overview = dict(center=center, span=span, ground_z=gz, top_z=top_z)
        follow = a.view if a.view in targets or a.view == "top" else None
        viewer = S.FollowViewer(gym, sim, env, targets, follow, overview=overview, colors=colors)

    t_end = mission["duration"] if a.t_end is None else min(a.t_end, mission["duration"])
    if a.stills:
        times = sorted(a.stills)
    else:
        n = int(np.floor((t_end - a.t_start) * a.fps / a.speed)) + 1
        times = [a.t_start + k * a.speed / a.fps for k in range(n)]
    writers = {}
    if a.record and not a.stills:
        import imageio
        vid = lambda path: imageio.get_writer(path, fps=a.fps, quality=7, macro_block_size=1)  # noqa: E731
        writers["top"] = vid(out / "topview.mp4")
        for nm in chases:
            writers[nm] = vid(out / f"{nm}_chase.mp4")
    elif a.record_chase and not a.stills:
        import imageio
        for nm in chases:
            writers[nm] = imageio.get_writer(out / f"{nm}_chase.mp4", fps=a.fps, quality=7, macro_block_size=1)
    print(f"[replay] {len(times)} frames, planner t {times[0]:.0f} .. {times[-1]:.0f} s at x{a.speed:g} "
          f"({len(times) / a.fps:.0f} s of video)", flush=True)

    t0 = time.time()
    for k, T in enumerate(times):
        pose_all(T)
        if viewer is not None:
            for p in robots:
                if p.visible:
                    viewer.track(p.name, p.pos)
        if top is not None or chases:
            for p in robots:
                if p.name in chases and p.last is not None:
                    place_chase(chases[p.name], *p.last, world, first=k == 0 or bool(a.stills))
            gym.step_graphics(sim)
            gym.render_all_camera_sensors(sim)
            if top is not None:
                img = draw_top(top.image(sim), top, T, robots, tracks, tasks, nodes, mission, colors, gz, a.speed)
                if a.stills:
                    cv2.imwrite(str(out / f"still_{T:06.0f}_top.png"), img[..., ::-1])
                elif "top" in writers:
                    writers["top"].append_data(img)
            for p in robots:
                if p.name not in chases:
                    continue
                ci = chases[p.name].image(sim)
                bgr = tuple(int(255 * c) for c in colors[p.name])
                TR.text(ci, f"{p.name}  {p.state}", (14, 34), bgr, 0.8, 2)
                TR.text(ci, f"t = {T:6.0f} s", (14, 68), (255, 255, 255), 0.6, 2)
                if a.stills:
                    cv2.imwrite(str(out / f"still_{T:06.0f}_{p.name}.png"), ci[..., ::-1])
                elif p.name in writers:
                    writers[p.name].append_data(ci)
        if viewer is not None and not viewer.step():
            break
        if k % 100 == 0:
            print(f"[replay] frame {k}/{len(times)}  t={T:.0f} s  ({time.time() - t0:.0f} s wall)", flush=True)
    for w in writers.values():
        w.close()
    print(f"[replay] done ({time.time() - t0:.0f} s wall) -> {out}", flush=True)
    while viewer is not None and a.hold and viewer.step():
        pass
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)        # destroying a large twin's sim / viewer can segfault inside Isaac Gym


CHASE_OFFSETS = np.radians([0, 45, -45, 90, -90, 135, -135, 180])


def _chase_eye(pos, a_, d, tgt, world, margin):
    """Camera position d behind (pos, heading a_), raised until its line of sight to tgt clears the DSM."""
    c = np.array([pos[0] - d * np.cos(a_), pos[1] - d * np.sin(a_), pos[2] + 0.45 * d])
    dsm = world.get("cam_dsm")
    if dsm is not None:
        s = np.linspace(0.0, 0.6, 13)          # not the 40 % next to the robot: a robot hugging a wall stays framed
        xy = c[:2] + s[:, None] * (tgt[:2] - c[:2])
        need = TR._grid(dsm, world["res"], xy) + margin
        c[2] = min(max(c[2], float(np.max((need - s * tgt[2]) / (1 - s)))), pos[2] + 1.95 * d)   # lift <= 1.5 d
    return c


class SquareTopCamera:
    """Straight-down camera framed on the planner's map square and turned with it, so the square is upright in the
    image as in the planner's own figures (planner +x right, +y' up). Same interface as S.TopDownCamera: the twin is
    rendered rotated, nothing is resampled afterwards, and project() maps world points into the turned image."""

    def __init__(self, gym, env, center_xy, side_m, theta, ground_z, px=1080, hfov=30.0):
        from isaacgym import gymapi
        self.gym, self.env, self.w, self.h = gym, env, px, px
        cp = gymapi.CameraProperties()
        cp.width = cp.height = px
        cp.horizontal_fov = hfov
        cp.near_plane, cp.far_plane = 1.0, 4000.0
        self.handle = gym.create_camera_sensor(env, cp)
        self.f = px / (2 * np.tan(np.radians(hfov) / 2))
        self.cx, self.cy = map(float, center_xy)
        self.theta, self.ground_z = float(theta), ground_z
        self.z = ground_z + side_m / px * self.f
        t = gymapi.Transform()
        t.p = gymapi.Vec3(self.cx, self.cy, self.z)
        qz = np.array([0.0, 0.0, np.sin(theta / 2), np.cos(theta / 2)])
        q = _quat_mul(qz, np.array([-0.5, 0.5, 0.5, 0.5]))   # S.TopDownCamera's north-up look-down, turned by theta
        t.r = gymapi.Quat(*map(float, q))
        gym.set_camera_transform(self.handle, env, t)

    def project(self, xyz):
        xyz = np.atleast_2d(np.asarray(xyz, dtype=np.float64))
        z = xyz[:, 2] if xyz.shape[1] > 2 else np.full(len(xyz), self.ground_z)
        d = self.z - z
        c, s = np.cos(self.theta), np.sin(self.theta)
        dx, dy = xyz[:, 0] - self.cx, xyz[:, 1] - self.cy
        u_, v_ = c * dx + s * dy, -s * dx + c * dy                 # world -> square frame
        return np.stack([self.w / 2 + self.f * u_ / d, self.h / 2 - self.f * v_ / d], 1).astype(np.int32)

    def image(self, sim):
        from isaacgym import gymapi
        return self.gym.get_camera_image(sim, self.env, self.handle, gymapi.IMAGE_COLOR) \
            .reshape(self.h, self.w, 4)[..., :3].copy()


def place_chase(cam, pos, yaw, world, first=False, smooth=0.3, margin=1.0, switch_m=3.0):
    """S.ChaseCamera placement (behind the robot, yaw smoothed) that keeps the robot in sight: when a building (roof
    cells of the semantic grid; tree canopies are ignored, the robot is under them anyway) blocks the view from behind, the camera swings round the robot (45 deg steps) to the side that needs the least
    lift, then rises until the line of sight clears the DSM by `margin`. It only changes side when that saves more
    than switch_m of height, so it does not flicker."""
    from isaacgym import gymapi
    cam.yaw = yaw if cam.yaw is None or first else cam.yaw + smooth * ((yaw - cam.yaw + np.pi) % (2 * np.pi) - np.pi)
    d = cam.dist
    tgt = np.array([pos[0], pos[1], pos[2] + 0.1 * d])
    base_z = pos[2] + 0.45 * d
    eyes = [_chase_eye(pos, cam.yaw + o, d, tgt, world, margin) for o in CHASE_OFFSETS]
    lift = np.array([e[2] - base_z for e in eyes]) + 0.5 * np.abs(CHASE_OFFSETS)    # prefer behind the robot
    cur = getattr(cam, "side", 0)
    best = int(np.argmin(lift))
    if first or lift[best] < lift[cur] - switch_m:
        cur = best
    cam.side = cur
    c = eyes[cur]
    z_prev = getattr(cam, "z_lift", None)
    if z_prev is not None and not first and c[2] < z_prev:       # rise at once, come down smoothly
        c[2] = z_prev + smooth * (c[2] - z_prev)
    cam.z_lift = c[2]
    cam.gym.set_camera_location(cam.handle, cam.env, gymapi.Vec3(*c), gymapi.Vec3(*tgt))


def draw_top(img, top, T, robots, tracks, tasks, nodes, mission, colors, gz, speed):
    """Trajectories (planner time <= T) projected on the ground, robot name riding on each head, tasks, nodes."""
    import cv2
    img = np.ascontiguousarray(img)
    flat = lambda X: np.column_stack([np.asarray(X)[:, :2], np.full(len(X), gz)])  # noqa: E731
    heads = []
    for p in robots:
        rgb = tuple(int(255 * c) for c in colors[p.name])
        P = TR.trail(tracks[p.name], T)
        if len(P) > 1:
            Q = top.project(flat(P[::2] if len(P) > 4000 else P))
            w = 4 if p.kind == "ugv" else 2
            cv2.polylines(img, [Q], False, (0, 0, 0), w + 3, cv2.LINE_AA)
            cv2.polylines(img, [Q], False, rgb, w, cv2.LINE_AA)
        if p.visible:
            heads.append((p, tuple(int(v) for v in top.project(flat(p.pos[None]))[0]), rgb))
    for q in nodes:
        u = tuple(int(v) for v in top.project(flat(q[None]))[0])
        cv2.circle(img, u, 7, (0, 200, 0), -1, cv2.LINE_AA); cv2.circle(img, u, 7, (0, 0, 0), 2, cv2.LINE_AA)
    for _, q, appear, served in tasks:               # over the trails, so served tasks stay visible
        if appear > T:
            continue
        u = tuple(int(v) for v in top.project(flat(q[None]))[0])
        if served is not None and served <= T:
            cv2.circle(img, u, 5, (150, 150, 150), -1, cv2.LINE_AA); cv2.circle(img, u, 5, (0, 0, 0), 1, cv2.LINE_AA)
        else:
            cv2.circle(img, u, 6, (255, 255, 255), -1, cv2.LINE_AA); cv2.circle(img, u, 6, (0, 0, 0), 2, cv2.LINE_AA)
    for p, u, rgb in heads:                          # robot markers: UGV square, UAV disc
        if p.kind == "ugv":
            cv2.rectangle(img, (u[0] - 7, u[1] - 7), (u[0] + 7, u[1] + 7), rgb, -1, cv2.LINE_AA)
            cv2.rectangle(img, (u[0] - 7, u[1] - 7), (u[0] + 7, u[1] + 7), (0, 0, 0), 2, cv2.LINE_AA)
    for p, u, rgb in heads:
        if p.kind == "uav":
            cv2.circle(img, u, 8, rgb, -1, cv2.LINE_AA); cv2.circle(img, u, 8, (0, 0, 0), 2, cv2.LINE_AA)
    placed = []
    for p, u, rgb in heads:                        # names last, so no line covers them
        org = [u[0] + 10, u[1] + (-12 if p.kind == "uav" else 26)]     # UAV name above its head, UGV below
        while any(abs(org[0] - o[0]) < 60 and abs(org[1] - o[1]) < 22 for o in placed):
            org[1] += 24 if p.kind == "ugv" else -24                    # robots on the same spot: stack
        placed.append(tuple(org))
        TR.text(img, p.name, org, rgb, 0.6, 2)
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    TR.text(img, f"{mission['name']}   t = {T:6.0f} s   (x{speed:g})", (10, 24), (255, 255, 255), 0.6, 2)
    W, H = img.shape[1], img.shape[0]                 # legend + state: bottom right, on a translucent panel
    x0, y0 = W - 210, H - 12 - 24 * len(robots)
    panel = img[y0 - 8:H - 4, x0 - 8:W - 4]
    panel[:] = (0.45 * panel).astype(np.uint8)
    for i, p in enumerate(robots):
        rgb = tuple(int(255 * c) for c in colors[p.name])
        TR.text(img, f"{p.name}  {p.state}", (x0, y0 + 16 + 24 * i), rgb, 0.55, 2)
    recent = [e for e in mission["events"] if T - 90.0 <= e["time"] <= T]
    for i, e in enumerate(recent):
        what = {"add_task": f"+{e['tasks']} tasks", "remove_ugv": "-1 UGV", "add_uav": "+1 UAV",
                "remove_uav": "-1 UAV", "add_ugv": "+1 UGV"}.get(e["kind"], e["kind"])
        TR.text(img, f"event t={e['time']:.0f} s: {what}", (10, img.shape[0] - 16 - 26 * i), (255, 230, 80), 0.6, 2)
    return img


def write_tracks(path, tracks, origin):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["robot", "t", "x", "y", "z", "yaw", "state", "utm_e", "utm_n", "h", "lag_s", "offset_m"])
        for name, tr in tracks.items():
            lag, off = tr.get("lag"), tr.get("offset")
            for i in range(len(tr["t"])):
                x, y = tr["xy"][i]
                z = tr["z"][i]
                w.writerow([name, f"{tr['t'][i]:.1f}", f"{x:.3f}", f"{y:.3f}", f"{z:.3f}", f"{tr['yaw'][i]:.4f}",
                            tr["state"][i], f"{x + origin[0]:.3f}", f"{y + origin[1]:.3f}", f"{z + origin[2]:.3f}",
                            f"{lag[i]:.1f}" if lag is not None else "", f"{off[i]:.2f}" if off is not None else ""])


if __name__ == "__main__":
    main()
