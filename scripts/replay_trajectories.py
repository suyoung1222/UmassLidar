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
from umass_lidar import fleet_plan as FP, rig, traj_replay as TR  # noqa: E402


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
    ap.add_argument("--rest", type=float, nargs=2, default=None, metavar=("UGV", "UAV"),
                    help="resting base heights above flat ground [m] instead of measuring them (to compare backends)")
    ap.add_argument("--log-poses", action="store_true",
                    help="write poses_rendered.csv (robot base poses and camera T_wc of every rendered frame)")
    ap.add_argument("--subframes", type=int, default=2, help="Isaac Sim only: RTX subframes per rendered frame")
    ap.add_argument("--gs", default=None, help="Isaac Sim only: Gaussian splatting NuRec USDZ drawn instead of the "
                    "twin's tiles (scripts/train_gs.py)")
    ap.add_argument("--gs-twin", choices=("none", "ground", "all"), default="none",
                    help="Isaac Sim only, with --gs: twin tiles drawn too ('ground' = hybrid ground mesh + splats)")
    ap.add_argument("--gs-offset", type=float, nargs=3, default=None,
                    help="Isaac Sim only, with --gs: translation of the splats into this twin's frame")
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def main(run_replay=None):
    """run_replay: the backend's run(a, mission, world, align, colors, out) (default: Isaac Gym, below)."""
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
    (run_replay or run)(a, mission, world, align, colors, out)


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
            self.rel.append((rig.quat_rot(bqi, pi - bp), rig.quat_mul(bqi, qi)))
        self.states = st.copy()
        for k in ("x", "y", "z"):
            self.states["vel"]["linear"][k] = 0.0
            self.states["vel"]["angular"][k] = 0.0

    def set(self, pos, quat):
        st = self.states
        for i, (rp, rq) in enumerate(self.rel):
            p = pos + rig.quat_rot(quat, rp)
            q = rig.quat_mul(quat, rq)
            st["pose"]["p"][i] = tuple(p)
            st["pose"]["r"][i] = tuple(q)
        self.gym.set_actor_rigid_body_states(self.env, self.actor, st, self.STATE_ALL)


def run(a, mission, world, align, colors, out):
    if a.gs:
        sys.exit("--gs needs the Isaac Sim backend: python scripts/isim/replay_trajectories.py ...")
    from isaacgym import gymapi  # noqa: F401  (before anything that pulls in torch)
    import cv2
    from umass_lidar import sim as S

    h, res, sem, size, origin = world["h"], world["res"], world["sem"], world["size_xy"], world["origin"]
    if world["dsm"] is not None:            # chase cameras keep clear of buildings (roof cells), not of tree canopies
        from scipy import ndimage
        roof = ndimage.maximum_filter(sem == 2, size=2 * int(round(1.5 / res)) + 1)
        world["cam_dsm"] = np.where(roof, world["dsm"], h)
    ugv_base, uav_rest = a.rest or measure_rest(a.ugv_model, a.uav_model)
    print(f"[replay] resting base height above ground: UGV {ugv_base:.3f} m, UAV {uav_rest:.3f} m "
          f"(UAV on the UGV deck at +{ugv_base + TR.UGV_DECK_M + uav_rest:.2f} m)", flush=True)
    gym, sim, sp = S.make_sim()
    env, _ = S.add_twin(gym, sim, world["twin"], world["meta"], collision=False)   # posed, never simulated
    robots = []
    for i, name in enumerate(mission["robots"]):
        kind = mission["robots"][name]["type"]
        actor = spawn_rigid(gym, sim, env, kind, a.ugv_model if kind == "ugv" else a.uav_model,
                            np.array([0.0, 0.0, TR.HIDE_Z]), 0.0, name, 1 << (i % 16))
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
    TR.write_tracks(out / "tracks_local.csv", tracks, origin)

    def pose_all(T):
        for p in robots:
            tr = tracks[p.name]
            pos, yaw, state, vis = TR.sample(tr, T)
            p.state, p.visible = state, vis
            pos, quat = TR.robot_pose(p.kind, pos, yaw, vis, world["ground"], res)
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
        top = S.TopDownCamera(gym, env, align.to_local(np.array([[5000.0, -5000.0]]))[0], (side, side), gz,
                              hfov=30.0, theta=np.radians(align.rot + align.drot), far=4000.0)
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

    plog = TR.PoseLog(out / "poses_rendered.csv") if a.log_poses else None
    t0 = time.time()
    for k, T in enumerate(times):
        pose_all(T)
        if plog is not None:
            for p in robots:
                if p.visible:
                    plog.add(T, p.name, "robot", TR.pose_matrix(*p.base_pose()))
        if viewer is not None:
            for p in robots:
                if p.visible:
                    viewer.track(p.name, p.pos)
        if top is not None or chases:
            for p in robots:
                if p.name in chases and p.last is not None:
                    chases[p.name].look(*TR.chase_view(chases[p.name], *p.last, world, first=k == 0 or bool(a.stills)))
            gym.step_graphics(sim)
            gym.render_all_camera_sensors(sim)
            if plog is not None:
                if top is not None:
                    plog.add(T, "top", "camera", top.optical_pose(sim))
                for nm, c in chases.items():
                    plog.add(T, f"{nm}_chase", "camera", c.optical_pose(sim))
            if top is not None:
                img = TR.draw_top(top.image(sim), top, T, robots, tracks, tasks, nodes, mission, colors, gz, a.speed)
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
    if plog is not None:
        plog.close()
    print(f"[replay] done ({time.time() - t0:.0f} s wall) -> {out}", flush=True)
    while viewer is not None and a.hold and viewer.step():
        pass
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)        # destroying a large twin's sim / viewer can segfault inside Isaac Gym


if __name__ == "__main__":
    main()
