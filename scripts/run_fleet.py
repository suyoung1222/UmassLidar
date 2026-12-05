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
from isaacgym import gymapi  # noqa: I001,F401  (before anything that pulls in torch)

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from umass_lidar import fleet_run as FR, sim as S, uav as U  # noqa: E402


class _Bound:
    """An Isaac Gym camera whose image() / read() need no sim argument (the fleet_run camera interface)."""

    def __init__(self, cam, sim):
        self._cam, self._sim = cam, sim

    def __getattr__(self, k):
        return getattr(self._cam, k)

    def image(self):
        return self._cam.image(self._sim)

    def read(self):
        return self._cam.read(self._sim)


class GymBackend:
    """Isaac Gym side of umass_lidar/fleet_run.py (see its docstring for the interface)."""

    def __init__(self, a):
        self.gym, self.sim, self.sp = S.make_sim()
        self.dt = self.sp.dt

    def load(self, twin, meta, collision):
        self.env, _ = S.add_twin(self.gym, self.sim, twin, meta, collision)

    def ugv(self, name, model, xy, yaw, h, res, idx):
        return S.WheeledRobot(self.gym, self.sim, self.env, model, xy, yaw, h, res, actor_name=name,
                              collision_filter=1 << (idx % 16))

    def uav(self, name, p, xyz, yaw, idx):
        return U.Quadrotor(self.gym, self.sim, self.env, xyz, yaw, self.dt, p=p, actor_name=name,
                           collision_filter=1 << (idx % 16))

    def step(self):
        self.gym.simulate(self.sim)
        self.gym.fetch_results(self.sim, True)

    def top_camera(self, center, span, gz, hfov):
        return _Bound(S.TopDownCamera(self.gym, self.env, center, span, gz, hfov=hfov), self.sim)

    def chase_camera(self, name, dist):
        return _Bound(S.ChaseCamera(self.gym, self.env, dist), self.sim)

    def rgbd_camera(self, robot, pitch_down_deg):
        return _Bound(S.RGBDCamera(self.gym, self.env, robot, pitch_down_deg), self.sim)

    def render(self):
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)

    def viewer(self, targets, follow, overview, colors):
        v = S.FollowViewer(self.gym, self.sim, self.env, targets, follow, overview=overview, colors=colors)
        v.screenshot = lambda path: self.gym.write_viewer_image_to_file(v.viewer, path)
        return v

    def close(self, interactive):
        if interactive:
            # everything is on disk; destroying the viewer of a large twin segfaults inside Isaac Gym, so leave directly
            sys.stdout.flush(); sys.stderr.flush()
            os._exit(0)
        self.gym.destroy_sim(self.sim)


def main():
    FR.run(FR.parse_args(__doc__), GymBackend)


if __name__ == "__main__":
    main()
