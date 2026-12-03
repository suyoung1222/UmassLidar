"""Main experiment: a fleet of UGVs (Warthog) and UAVs (Starling 2 Max) in one digital twin.

    conda activate umasstwin                      # environment.yml

    # 1) pick the waypoints of every robot on the top-view map, then watch them navigate
    python scripts/run_fleet.py --config configs/pond.json --ugv 2 --uav 1

    # 2) run routes planned beforehand with scripts/plan_fleet.py, or replay an earlier run (plan.json is
    #    written into every --out): the saved A* / flight paths are driven as they are
    python scripts/run_fleet.py --plan plans/campus/route_a/plan.json --headless
    python scripts/run_fleet.py --plan outputs/fleet/<run>/plan.json

Modes (--mode):
    waypoint_select   (default) a window shows the twin's top view; click the waypoints of ugv1, ugv2,
                      ..., uav1, ... one robot after the other (first click = start). Then the sim opens.
    file              read the routes from --routes plan.json (= --plan plan.json; scripts/plan_fleet.py or an
                      earlier run). Saved paths are used as they are; waypoint-only entries (older routes.json)
                      are planned on load; --replan plans every robot again.
    algorithm         FUTURE WORK: robots driven by an experiment algorithm instead of fixed waypoints.
                      See `AlgorithmPolicy` below for the interface that is reserved for it.

UGVs follow an A* ground path through their waypoints (pure pursuit); UAVs take off, fly straight legs
at  z = max(ground + --agl, structure top + --clearance)  and hover at the last waypoint.

Viewer keys: 1..9 (top row or numpad) follow that robot in third person, M fixed top view of the whole
map, 0 free camera, N trajectories on / off, arrows orbit / zoom, P pause. T = manual control of the robot
being followed (UGV: I/K forward / back, J/L turn; UAV: also U/O strafe, Y/H up / down; = / - speed); it
moves with the camera when you switch robots, and a UAV you let go of hovers where it is. Every robot's travelled
path is drawn in its own colour (also in the top view).

Outputs in --out (default outputs/fleet/<twin>_<time>):
    plan.json                   robots, waypoints and planned paths (replay with --plan)
    plan.png                    planned routes on the map
    trajectories.png            travelled paths on the map, one colour per robot
    trajectory_<robot>.csv      per frame: pose, UTM, target waypoint
    result.json                 per robot: reached waypoints, distance, goal error, status
    topview.mp4                 with --record: fixed top view of the whole map with the trajectories
    <robot>_chase.mp4           with --record-chase: third-person view behind every robot
    <robot>_rgb.mp4 / _depth.mp4   with --record-ego: D455 on every robot, previews (depth colourised)
    <robot>/rgb/<frame>.jpg     with --record-ego: D455 RGB frames                    } same camera, same
    <robot>/depth/<frame>.png   with --record-ego: uint16 depth in mm, 0 = no depth   } pixel grid, same time
    <robot>/intrinsics.json     K, image size, depth scale, frame convention
    <robot>/cameras.csv         per recorded frame: t, camera-to-world 4x4 (OpenCV optical frame) and UTM
    --record-all = --record + --record-chase + --record-ego. Every video and frame set is written at
    --record-fps (default 10); <frame> is the frame column of trajectory_<robot>.csv (logged at 30 Hz).
"""
from isaacgym import gymapi  # noqa: I001

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from umass_lidar import nav, sim as S, uav as U  # noqa: E402
from umass_lidar.viz import depth_vis, label  # noqa: E402
from umass_lidar import fleet_plan as FP  # noqa: E402

FPS = 30
UGV_DEFAULT, UAV_DEFAULT = FP.UGV_DEFAULT, FP.UAV_DEFAULT


# ---------------------------------------------------------------- policies

class WaypointPolicy:
    """Built-in behaviour: every robot follows its own planned route (see UGV.follow / UAV.follow)."""

    def reset(self, world, robots):
        pass

    def step(self, t, robots):
        return {r.name: r.follow(t) for r in robots}


class AlgorithmPolicy:
    """FUTURE WORK (--mode algorithm): plug the experiment algorithm in here.

    reset(world, robots)   world = dict(h, sem, dsm, res, origin, size_xy, twin); robots = the fleet.
    step(t, robots)        -> {robot.name: command}, called every physics step (120 Hz), with
                              UGV command = (v [m/s], w [rad/s])
                              UAV command = (v_des xyz [m/s], yaw [rad])
    Robot state is available as robot.pose() (pos xyz, yaw) and robot.raw (full simulator state); the
    D455 images need --record-ego style cameras (S.RGBDCamera) created for the robots.
    """

    def reset(self, world, robots):
        raise NotImplementedError("--mode algorithm is reserved for the experiment algorithm (future work)")

    def step(self, t, robots):
        raise NotImplementedError


# ---------------------------------------------------------------- robots

class UGV:
    kind = "ugv"

    def __init__(self, route, world, a):
        """route: a planned robot entry of umass_lidar/fleet_plan.py (plan.json)."""
        self.route = route
        self.name, self.model, self.rcfg = route["name"], route["model"], S.robot_config(route["model"])
        h, res = world["h"], world["res"]
        self.path, self.ends = np.asarray(route["path"], float)[:, :2], list(route["ends"])
        self.wps = [tuple(q) for q in route.get("snapped") or route["waypoints"]]
        self.yaw0 = float(np.arctan2(*(self.path[min(5, len(self.path) - 1)] - self.path[0])[::-1]))
        self.v_max = a.speed or min(self.rcfg["max_speed"], 1.0)
        self.look = float(np.clip(0.8 * self.v_max, 0.4, 2.5))
        self.tol, self.world = a.goal_tol, world
        self.route_len = float(np.linalg.norm(np.diff(self.path, axis=0), axis=1).sum())
        self.plan_xyz = np.column_stack([self.path, [h[min(int(p[1] / res), h.shape[0] - 1), min(int(p[0] / res), h.shape[1] - 1)]
                                                     for p in self.path]])
        self.i, self.reached, self.status, self.dist, self.traj = 0, [None] * len(self.ends), "running", 0.0, []
        self._prog, self.cmd = (0.0, None), (0.0, 0.0)

    def spawn(self, gym, sim, env, idx):
        self.robot = S.WheeledRobot(gym, sim, env, self.model, self.path[0], self.yaw0, self.world["h"],
                                    self.world["res"], actor_name=self.name, collision_filter=1 << (idx % 16))
        self.view_dist = max(3.0, 14.0 * self.rcfg["wheel_radius"])

    def read(self):
        self.raw = self.robot.state()

    def pose(self):
        return self.raw[0], self.raw[2]

    def quat(self):
        return self.raw[1]

    def follow(self, t):
        """Pure pursuit on the current leg -> (v, w)."""
        pos, quat, yaw = self.raw[0], self.raw[1], self.raw[2]
        if self.status != "running":
            return 0.0, 0.0
        sub = self.path[(self.ends[self.i - 1] if self.i else 0):self.ends[self.i] + 1]
        v, w, arrived = nav.pure_pursuit(pos[:2], yaw, sub, lookahead=self.look, v_max=self.v_max, goal_tol=self.tol)
        if arrived:
            self.reached[self.i] = round(t, 2)
            print(f"[{self.name}] reached waypoint {self.i + 1}/{len(self.ends)} at t={t:.1f}s", flush=True)
            self.i += 1
            if self.i >= len(self.ends):
                self.status = "reached"
                return 0.0, 0.0
        if 1 - 2 * (quat[0] ** 2 + quat[1] ** 2) < 0.3:
            self.status = "flipped"
        if self._prog[1] is None or np.linalg.norm(pos[:2] - self._prog[1]) > 0.2:
            self._prog = (t, pos[:2].copy())
        elif t - self._prog[0] > 8.0:
            self.status = "stuck"
        return v, w

    def apply(self, cmd):
        self.cmd = cmd
        self.robot.command(*cmd)

    def manual(self, axes, dt, w_max=1.2):
        """Keyboard command (viewer.axes(): forward, left, up, turn) -> (v, w)."""
        return self.v_max * axes[0], w_max * axes[3]

    def release(self):
        pass

    def target_wp(self):
        return min(self.i + 1, len(self.ends))

    def goal_error(self):
        return float(np.linalg.norm(self.robot.state()[0][:2] - self.path[-1]))


class UAV:
    kind = "uav"

    def __init__(self, route, world, a):
        """route: a planned robot entry of umass_lidar/fleet_plan.py (plan.json)."""
        self.route = route
        self.name, self.model, self.p = route["name"], route["model"], U.MODELS[route["model"]]
        self.wps = [tuple(map(float, q)) for q in route["waypoints"]]
        self.path, self.ends = np.asarray(route["path"], float).copy(), list(route["ends"])
        self.alts = route.get("alts")
        self.targets = [1] + self.ends                        # take-off vertex, then the waypoints
        self.yaw0 = float(np.arctan2(*(self.path[2, :2] - self.path[1, :2])[::-1]))
        self.speed, self.tol, self.world = a.uav_speed, max(a.goal_tol, 0.5), world
        self.route_len = float(np.linalg.norm(np.diff(self.path, axis=0), axis=1).sum())
        self.plan_xyz = self.path
        self.i, self.reached, self.status, self.dist, self.traj = 0, [None] * len(self.targets), "running", 0.0, []
        self._hold, self.yaw_cmd, self.contacts, self.view_dist = 0.0, self.yaw0, 0, 3.0
        self.hover, self._mhold, self.manual_on = None, None, False   # keyboard control (see manual())

    def spawn(self, gym, sim, env, idx):
        self.gym, self.env = gym, env
        dt = gym.get_sim_params(sim).dt
        self.dt = dt
        self.quad = U.Quadrotor(gym, sim, env, self.path[0], self.yaw0, dt, p=self.p, actor_name=self.name,
                                collision_filter=1 << (idx % 16))
        self.ctl = U.QuadController(p=self.p)
        self.robot = self.quad                                 # for S.RGBDCamera
        self.body_env = gym.find_actor_rigid_body_index(env, self.quad.actor, "base_link", gymapi.DOMAIN_ENV)

    def read(self):
        self.raw = self.quad.state()

    def pose(self):
        return self.raw["pos"], self.raw["yaw"]

    def quat(self):
        return self.raw["quat"]

    def follow(self, t):
        """Velocity command towards a carrot on the 3D route -> (v_des, yaw). Hovers at the goal."""
        s, P, tg = self.raw, self.path, self.targets
        pos = s["pos"]
        done = self.status == "reached"
        if self.status == "crashed":
            return None
        ti = min(self.i, len(tg) - 1)
        goal = P[tg[ti]] if not (done and self.hover is not None) else self.hover
        cpt, _ = U.carrot(P, 0 if ti == 0 else tg[ti - 1], tg[ti], pos, lookahead=max(1.5, self.speed))
        dg = np.linalg.norm(goal - pos)
        to_c = (goal if done else cpt) - pos
        vmax = min(self.speed, np.sqrt(2 * 1.5 * dg) + 0.2) if ti > 0 else min(2.0, dg + 0.3)
        v_des = to_c / max(np.linalg.norm(to_c), 1e-6) * min(vmax, np.linalg.norm(to_c) * 1.5)
        if np.linalg.norm(v_des[:2]) > 0.5 and not self.manual_on:
            self.yaw_cmd = float(np.arctan2(v_des[1], v_des[0]))
        if not done:
            self._hold = self._hold + self.dt if dg < self.tol else 0.0
            if self._hold >= 0.3:
                self.reached[self.i] = round(t, 2)
                what = "take-off" if self.i == 0 else f"waypoint {self.i}/{len(self.ends)}"
                print(f"[{self.name}] reached {what} at t={t:.1f}s (z={pos[2]:.1f})", flush=True)
                self.i += 1; self._hold = 0.0
                if self.i >= len(tg):
                    self.status = "reached"
        h, res = self.world["h"], self.world["res"]
        r_, c_ = min(int(pos[1] / res), h.shape[0] - 1), min(int(pos[0] / res), h.shape[1] - 1)
        if s["R"][2, 2] < 0.2 and t > 1.0:
            self.status = "crashed"
            print(f"[{self.name}] CRASHED at t={t:.1f}s pos={np.round(pos, 1)}", flush=True)
        fc = self.gym.get_env_rigid_contact_forces(self.env)[self.body_env]
        if t > 1.0 and np.linalg.norm([fc["x"], fc["y"], fc["z"]]) > 0.5 and pos[2] - h[r_, c_] > 0.5:
            if not self.contacts:
                print(f"[{self.name}] CONTACT at t={t:.1f}s pos={np.round(pos, 1)}", flush=True)
            self.contacts += 1
        return v_des, self.yaw_cmd

    def apply(self, cmd):
        f = np.zeros(4) if cmd is None else self.ctl.velocity(self.raw, np.asarray(cmd[0], float), float(cmd[1]))
        self.quad.apply_motors(f, self.raw)

    def idle(self):
        self.quad.apply_motors(np.zeros(4), self.raw)

    def manual(self, axes, dt, climb=2.0, turn=1.2):
        """Keyboard command like run_teleop.py: velocity in the heading frame while keys are held,
        position hold where it stopped once they are released."""
        if self.status == "crashed":
            return None
        self.manual_on = True
        fwd, left, up, yaw_rate = axes
        pos = self.raw["pos"]
        self.yaw_cmd += turn * yaw_rate * dt
        c, s = np.cos(self.yaw_cmd), np.sin(self.yaw_cmd)
        if fwd or left or up:
            v = np.array([self.speed * (c * fwd - s * left), self.speed * (s * fwd + c * left), climb * up])
            self._mhold = pos + 0.3 * v                            # where it stops when the keys are released
        else:
            if self._mhold is None:
                self._mhold = pos.copy()
            d = self._mhold - pos
            v = d * min(1.5, 2.0 / max(np.linalg.norm(d), 1e-6))
        return v, self.yaw_cmd

    def release(self):
        """Manual control ended: hover where it is (after the mission) or go back to the route."""
        if self.status == "reached":
            self.hover = self._mhold if self._mhold is not None else np.array(self.raw["pos"])
        self._mhold, self.manual_on = None, False

    def target_wp(self):
        return min(self.i, len(self.ends))

    def goal_error(self):
        return float(np.linalg.norm(self.quad.state()["pos"] - self.path[-1]))


# ---------------------------------------------------------------- helpers

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="twin config (default configs/blue_wall.json)")
    ap.add_argument("--variant", default="full")
    ap.add_argument("--ugv", type=int, default=1, help="number of UGVs")
    ap.add_argument("--uav", type=int, default=1, help="number of UAVs")
    ap.add_argument("--ugv-model", default=UGV_DEFAULT, help="UGV model from assets/robots/robots.json")
    ap.add_argument("--uav-model", default=UAV_DEFAULT, choices=sorted(U.MODELS))
    ap.add_argument("--mode", default="waypoint_select", choices=("waypoint_select", "file", "algorithm"))
    ap.add_argument("--routes", default=None, help="plan.json (scripts/plan_fleet.py, or the one every run writes) or an "
                    "older routes.json, for --mode file")
    ap.add_argument("--plan", default=None, help="same as --mode file --routes PLAN; --config defaults to the plan's twin")
    ap.add_argument("--replan", action="store_true", help="--mode file: plan the saved waypoints again (A* / flight "
                    "altitudes with this run's --max-slope / --agl / --clearance) instead of driving the saved paths")
    ap.add_argument("--speed", type=float, default=None, help="UGV m/s (default: robot max, capped 1.0)")
    ap.add_argument("--uav-speed", type=float, default=3.0, help="UAV cruise m/s")
    ap.add_argument("--agl", type=float, default=FP.DEFAULT_PARAMS["agl"], help="UAV height above ground [m] (planning)")
    ap.add_argument("--clearance", type=float, default=FP.DEFAULT_PARAMS["clearance"],
                    help="UAV min height above structures [m] (planning)")
    ap.add_argument("--max-slope", type=float, default=FP.DEFAULT_PARAMS["max_slope"], help="UGV planning")
    ap.add_argument("--goal-tol", type=float, default=0.4)
    ap.add_argument("--max-seconds", type=float, default=900.0)
    ap.add_argument("--collision", choices=("mesh", "voxel", "none"), default="mesh")
    ap.add_argument("--out", default=None)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--view", default="top", help="viewer camera at start: top, free, or a robot name (ugv1, uav1, ...)")
    ap.add_argument("--hold", action="store_true", help="keep the viewer open after every robot has finished")
    ap.add_argument("--record", action="store_true", help="write topview.mp4 (whole map + trajectories)")
    ap.add_argument("--record-ego", action="store_true",
                    help="also write the D455 RGB-D of every robot: preview videos + aligned RGB / uint16 depth frames (slow)")
    ap.add_argument("--record-chase", action="store_true", help="also write a third-person video of every robot")
    ap.add_argument("--record-all", action="store_true", help="--record + --record-chase + --record-ego")
    ap.add_argument("--record-fps", type=float, default=10.0,
                    help="frame rate of every recording (videos and RGB-D frames); a divisor of 30 (30, 15, 10, 6, 5, ...)")
    ap.add_argument("--plan-only", action="store_true", help="stop after plan.json / plan.png (scripts/plan_fleet.py "
                    "does the same without importing Isaac Gym)")
    ap.add_argument("--debug-shot", type=float, nargs="+", default=None, help=argparse.SUPPRESS)  # viewer screenshots at t
    a = ap.parse_args()
    if a.record_all:
        a.record = a.record_chase = a.record_ego = True
    a.record = a.record or a.record_ego or a.record_chase
    rec_every = max(1, int(round(FPS / a.record_fps)))
    if abs(FPS / rec_every - a.record_fps) > 1e-6:
        print(f"[fleet] --record-fps {a.record_fps:g} is not a divisor of {FPS}: recording at {FPS / rec_every:g} fps")
    a.record_fps = FPS / rec_every

    if a.plan:
        a.mode, a.routes = "file", a.plan
    if a.mode == "algorithm":
        sys.exit("[fleet] --mode algorithm is future work: it is reserved for the experiment algorithm.\n"
                 "        The interface kept for it is AlgorithmPolicy in scripts/run_fleet.py.")
    saved, config, variant = None, a.config, a.variant
    if a.mode == "file":
        if not a.routes:
            sys.exit("[fleet] --mode file needs --routes plan.json (or use --plan plan.json)")
        saved = FP.load_plan(a.routes)
        if config is None and saved.get("config"):
            config = str(ROOT / saved["config"])
        elif config is None and saved.get("twin"):
            config = str(ROOT / "configs" / f"{saved['twin']}.json")
        if a.variant == "full" and saved.get("variant"):
            variant = saved["variant"]
        spec = [dict(name=r["name"], type=r["type"], model=r["model"]) for r in saved["robots"]]
    else:
        spec = FP.fleet_spec(a.ugv, a.uav, a.ugv_model, a.uav_model)
    if not spec:
        sys.exit("[fleet] no robots: use --ugv N and / or --uav N")

    # ---- the twin, and the planned route of every robot
    world = FP.load_world(config, variant, need_dsm=any(r["type"] == "uav" for r in spec))
    twin, cfg, meta, h = world["twin"], world["cfg"], world["meta"], world["h"]
    sem, origin, size, base_png = world["sem"], world["origin"], world["size_xy"], world["base_png"]
    out = Path(a.out) if a.out else ROOT / "outputs/fleet" / f"{cfg['name']}_{time.strftime('%y%m%d_%H%M%S')}"
    colors = FP.colors_of(spec)
    print(f"[fleet] {cfg['name']}: " + ", ".join(f"{r['name']} ({r['model']})" for r in spec))
    print(f"[fleet] drivable area: {nav.describe_edits(world['edits'])}")
    params = dict(max_slope=a.max_slope, agl=a.agl, clearance=a.clearance)
    if saved is None:
        entries = FP.pick_and_plan(spec, world, params)
        if entries is None:
            sys.exit("[fleet] waypoint selection cancelled")
    else:
        try:
            FP.check_plan(saved, world)
        except ValueError as e:
            sys.exit(f"[fleet] {a.routes}: {e}")
        stored = [r for r in saved["robots"] if "path" in r and not a.replan]
        if stored:
            params = {**params, **saved.get("params", {})}         # what those paths were planned with
            print(f"[fleet] {len(stored)} saved route(s) from {a.routes} driven as planned "
                  f"(max_slope {params['max_slope']}, agl {params['agl']}, clearance {params['clearance']}); "
                  f"--replan plans the waypoints again", flush=True)
        entries = []
        for r in saved["robots"]:
            if "path" in r and not a.replan:
                entries.append(r)
                continue
            try:
                entries.append(FP.plan_robot(r, r["waypoints"], world, params))
            except (ValueError, KeyError) as e:
                sys.exit(f"[plan] {FP.failure_message(r, r['waypoints'], e)}")
            print(f"[plan] {r['name']}: {len(r['waypoints'])} waypoints, {entries[-1]['route_len']:.1f} m", flush=True)
    FP.start_warnings(entries)
    robots = [(UGV if e["type"] == "ugv" else UAV)(e, world, a) for e in entries]
    built = {r.name: r for r in robots}

    out.mkdir(parents=True, exist_ok=True)
    FP.save_plan(out / "plan.json", entries, world, params,
                 note=f"saved by run_fleet.py ({'from ' + str(a.routes) if saved else 'waypoint window'})")
    print(f"[fleet] plan -> {out / 'plan.json'} (run it again: python scripts/run_fleet.py --plan {out / 'plan.json'})", flush=True)
    if a.plan_only:
        return

    # ---- sim
    print("[fleet] loading the twin (a large twin takes 1-2 minutes)", flush=True)
    gym, sim, sp = S.make_sim()
    env, _ = S.add_twin(gym, sim, twin, meta, a.collision)
    for i, r in enumerate(robots):
        r.spawn(gym, sim, env, i)
    policy = WaypointPolicy()
    policy.reset(world, robots)

    ground = h[sem == 0] if (sem == 0).any() else h
    gz = float(np.median(ground))
    top_z = float(np.nanmax(world["dsm"])) if world["dsm"] is not None else float(h.max()) + 30.0
    overview = dict(center=size / 2, span=size, ground_z=gz, top_z=top_z)
    viewer = None
    if not a.headless:
        targets = {r.name: ((lambda r=r: r.pose()), r.view_dist) for r in robots}
        follow = a.view if a.view in targets or a.view == "top" else None
        viewer = S.FollowViewer(gym, sim, env, targets, follow, overview=overview, colors=colors)
    top = writer = None
    egos, ego_w, ego_csv, chases, chase_w = {}, {}, {}, {}, {}
    if a.record:
        import imageio
        vid = lambda path: imageio.get_writer(path, fps=a.record_fps, quality=7, macro_block_size=1)  # noqa: E731
        top = S.TopDownCamera(gym, env, size / 2, size, gz, hfov=30.0)
        writer = vid(out / "topview.mp4")
        for r in robots:
            if a.record_chase:
                chases[r.name] = S.ChaseCamera(gym, env, r.view_dist)
                chase_w[r.name] = vid(out / f"{r.name}_chase.mp4")
            if a.record_ego:
                cam = egos[r.name] = S.RGBDCamera(gym, env, r.robot, 0.0 if r.kind == "ugv" else 30.0)
                ego_w[r.name] = [vid(out / f"{r.name}_{k}.mp4") for k in ("rgb", "depth")]
                d = out / r.name
                (d / "rgb").mkdir(parents=True, exist_ok=True); (d / "depth").mkdir(exist_ok=True)
                sp_ = cam.spec
                (d / "intrinsics.json").write_text(json.dumps(dict(
                    camera="D455-like pinhole, RGB and depth rendered by the same camera (pixel-aligned, same K)",
                    width=sp_["width"], height=sp_["height"], K=cam.K, distortion=[0.0] * 5, fps=a.record_fps,
                    depth_scale=0.001, depth_unit="mm, uint16 PNG, 0 = out of range",
                    depth_min_m=sp_["depth_min"], depth_max_m=sp_["depth_max"],
                    depth_type="z-depth along the optical axis (not ray length)",
                    pitch_down_deg=0.0 if r.kind == "ugv" else 30.0,
                    pose_frame="cameras.csv T_wc = camera-to-world of the OpenCV optical frame "
                               "(x right, y down, z forward), world = twin local metres (x east, y north, z up); "
                               "UTM = local + origin_utm",
                    origin_utm=meta["origin"]), indent=2))
                f_ = open(d / "cameras.csv", "w", newline="")
                ego_csv[r.name] = (f_, csv.writer(f_))
                ego_csv[r.name][1].writerow(["frame", "t", "rgb", "depth", "valid_depth"]
                                            + [f"T{i}{j}" for i in range(3) for j in range(4)]
                                            + ["utm_e", "utm_n", "h_ell"])

    files, logs = {}, {}
    for r in robots:
        files[r.name] = open(out / f"trajectory_{r.name}.csv", "w", newline="")
        logs[r.name] = csv.writer(files[r.name])
        logs[r.name].writerow(["frame", "t", "x", "y", "z", "qx", "qy", "qz", "qw", "yaw", "utm_e", "utm_n", "h_ell", "target_wp"])

    every, settle = int(round(1 / (sp.dt * FPS))), int(1.0 / sp.dt)
    hold_open = a.hold and viewer is not None
    frame, k, driven = 0, 0, None
    t0 = time.time()
    while hold_open or (viewer is not None and viewer.manual) or (k < int(a.max_seconds / sp.dt) + settle and any(r.status == "running" for r in robots)):
        t = (k - settle) * sp.dt
        for r in robots:
            r.read()
        if k >= settle:
            cmds = policy.step(t, robots)
            now = viewer.cur if viewer is not None and viewer.manual and viewer.cur in built else None
            if now != driven:                                  # T on / off, or the camera moved to another robot
                if driven is not None:
                    built[driven].release()
                print(f"[fleet] manual control: {now or 'off'}" +
                      (" (no robot followed: press 1..9)" if now is None and viewer is not None and viewer.manual else ""),
                      flush=True)
                driven = now
            if driven is not None:
                cmds[driven] = built[driven].manual(viewer.axes(), sp.dt)    # T: the followed robot
            for r in robots:
                r.apply(cmds[r.name])
        else:
            for r in robots:
                r.apply((0.0, 0.0)) if r.kind == "ugv" else r.idle()
        gym.simulate(sim)
        gym.fetch_results(sim, True)

        if k >= settle and (k - settle) % every == 0:
            for r in robots:
                pos, yaw = r.pose()
                if r.traj:
                    r.dist += float(np.linalg.norm(pos - r.traj[-1]))
                r.traj.append(np.array(pos))
                logs[r.name].writerow([frame, f"{t:.3f}", *np.round(pos, 4), *np.round(r.quat(), 5), f"{yaw:.4f}",
                                       f"{pos[0] + origin[0]:.3f}", f"{pos[1] + origin[1]:.3f}", f"{pos[2] + origin[2]:.3f}",
                                       r.target_wp()])
                if viewer is not None:
                    viewer.track(r.name, pos)
            if a.record and frame % rec_every == 0:
                for r in robots:
                    if r.name in chases:
                        chases[r.name].place(*r.pose())
                gym.step_graphics(sim)
                gym.render_all_camera_sensors(sim)
                ti = top.image(sim)
                flat = lambda X: np.column_stack([np.asarray(X)[:, :2], np.full(len(X), gz)])  # noqa: E731
                for r in robots:
                    rgb = tuple(int(255 * c) for c in colors[r.name])
                    cv2.polylines(ti, [top.project(flat(r.plan_xyz))], False, tuple(int(0.55 * c) for c in rgb), 1, cv2.LINE_AA)
                    if len(r.traj) > 1:
                        cv2.polylines(ti, [top.project(flat(r.traj))], False, (0, 0, 0), 5, cv2.LINE_AA)
                        cv2.polylines(ti, [top.project(flat(r.traj))], False, rgb, 3, cv2.LINE_AA)
                    u = tuple(int(x) for x in top.project(flat(r.traj[-1:]))[0])
                    cv2.circle(ti, u, 7, rgb, -1, cv2.LINE_AA); cv2.circle(ti, u, 7, (0, 0, 0), 2, cv2.LINE_AA)
                    label(ti, r.name, (u[0] + 10, u[1] - 8), 0.5)
                cv2.rectangle(ti, (0, 0), (ti.shape[1], 34), (0, 0, 0), -1)
                label(ti, f"t={t:6.1f}s   " + "   ".join(f"{r.name} {r.dist:.0f} m" for r in robots), scale=0.55)
                writer.append_data(ti)
                for r in robots:
                    if r.name in chases:
                        ci = chases[r.name].image(sim)
                        label(ci, f"{r.name}  t={t:6.1f}s  {r.dist:.0f} m")
                        chase_w[r.name].append_data(ci)
                    if r.name in egos:
                        rgb_, d16, vf = egos[r.name].read(sim)
                        ego_w[r.name][0].append_data(rgb_); ego_w[r.name][1].append_data(depth_vis(d16, max_m=20.0))
                        n_rgb, n_d = f"rgb/{frame:06d}.jpg", f"depth/{frame:06d}.png"
                        cv2.imwrite(str(out / r.name / n_rgb), rgb_[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                        cv2.imwrite(str(out / r.name / n_d), d16)
                        T = egos[r.name].optical_pose()
                        ego_csv[r.name][1].writerow([frame, f"{t:.3f}", n_rgb, n_d, f"{vf:.3f}",
                                                     *[f"{v:.6f}" for v in T[:3].ravel()],
                                                     *[f"{T[i, 3] + origin[i]:.3f}" for i in range(3)]])
            frame += 1
        if viewer is not None and not viewer.step():
            break
        if viewer is not None and a.debug_shot and t >= a.debug_shot[0]:
            gym.write_viewer_image_to_file(viewer.viewer, str(out / f"viewer_{a.debug_shot.pop(0):05.1f}.png"))
        k += 1

    for f in files.values():
        f.close()
    for f_, _ in ego_csv.values():
        f_.close()
    for w_ in ([writer] if writer else []) + list(chase_w.values()) + [w_ for ws in ego_w.values() for w_ in ws]:
        w_.close()
    FP.draw_map(base_png, size, robots, colors, out / "trajectories.png", key="traj")
    result = dict(success=all(r.status == "reached" for r in robots), mode=a.mode, twin=str(twin),
                  structure_collision=a.collision, time_s=frame / FPS, wall_s=round(time.time() - t0, 1), fps=FPS,
                  record_fps=a.record_fps if a.record else None,
                  origin_utm=meta["origin"], crs=cfg.get("crs"),
                  robots={r.name: dict(type=r.kind, model=r.model, status=r.status if r.status != "running" else "timeout",
                                       color_rgb=[round(c, 2) for c in colors[r.name]],
                                       waypoints=[list(map(float, p)) for p in r.route["waypoints"]],
                                       planned_length_m=r.route_len, travelled_m=r.dist,
                                       waypoint_reached_t=r.reached, goal_error_m=r.goal_error(),
                                       **(dict(contact_steps=r.contacts) if r.kind == "uav" else {})) for r in robots})
    (out / "result.json").write_text(json.dumps(result, indent=2))
    for r in robots:
        st = result["robots"][r.name]
        print(f"[done] {r.name}: {st['status'].upper()} ({r.dist:.1f} / {r.route_len:.1f} m, goal error {st['goal_error_m']:.2f} m)")
    print(f"[done] {frame / FPS:.1f} s simulated -> {out}", flush=True)
    if viewer is not None:
        # everything is on disk; destroying the viewer of a large twin segfaults inside Isaac Gym, so leave directly
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)
    gym.destroy_sim(sim)


if __name__ == "__main__":
    main()
