#!/usr/bin/env python
"""Isaac Sim version of scripts/run_fleet.py: the same experiment, options and outputs (plan.json, trajectory_<robot>.csv,
result.json, topview.mp4, <robot>_chase.mp4, <robot>/rgb|depth|cameras.csv|intrinsics.json), simulated with PhysX 5
and rendered with RTX from the twin's USD (scripts/isim/build_twin_usd.py builds it on first use).

    conda activate umasstwin-isim
    python scripts/isim/run_fleet.py --plan plans/blue_wall/route_a/plan.json --headless --record-all
    python scripts/isim/run_fleet.py --config configs/blue_wall.json --ugv 1 --uav 1      # waypoint window first
    python scripts/isim/run_fleet.py --plan plans/blue_wall/bw/plan.json --headless --record-all \
        --gs data/gs/runs/bw_aerial_f4/<run>/export_last_nurec.usdz                       # Gaussian splatting visuals

Everything but the simulator calls is umass_lidar/fleet_run.py, shared with the Isaac Gym script: route following
(pure pursuit / carrot), the quadrotor controller and rotor model, logging, recording and results. Viewer: without
--headless the Isaac Sim window shows the stage (no follow / keyboard control yet; use the Isaac Gym script for that).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from umass_lidar import fleet_run as FR  # noqa: E402

PHYSX_DT = 1 / 240          # two PhysX steps per 120 Hz control step, like Isaac Gym's 2 substeps


class _Viewer:
    """Isaac Sim GUI: renders the stage each logged frame; no follow camera / manual control."""
    manual, cur = False, None

    def __init__(self, app, W):
        self.app, self.W = app, W

    def step(self):
        self.app.update()
        return self.app.is_running()

    def track(self, name, pos):
        pass

    def axes(self):
        return (0.0, 0.0, 0.0, 0.0)

    def screenshot(self, path):
        pass


class _Top:
    def __init__(self, cam):
        self.c = cam

    def __getattr__(self, k):
        return getattr(self.c, k)

    def image(self):
        return np.ascontiguousarray(self.c.image())


class IsimBackend:
    """Isaac Sim side of umass_lidar/fleet_run.py (see its docstring for the interface)."""

    def __init__(self, a):
        from umass_lidar.isim import start_app
        self.a = a
        self.app = start_app(headless=a.headless)
        self.dt = 2 * PHYSX_DT

    def load(self, twin, meta, collision):
        from umass_lidar.isim import physics as PH
        from umass_lidar.isim import stage as ST
        from umass_lidar.isim import twin_usd as TU
        self.ST, self.PH = ST, PH
        paths = TU.ensure_twin_usd(twin, meta, collision)
        self.W = ST.open_twin(paths, physics=True, dt=PHYSX_DT)
        if self.a.gs:
            keep = {"none": False, "ground": "ground", "all": True}[self.a.gs_twin]
            n = ST.add_gaussians(self.W, self.a.gs, keep_twin=keep, offset=self.a.gs_offset)
            print(f"[isim] Gaussian splatting visual layer: {self.a.gs} ({n} volume), collision: twin {collision}",
                  flush=True)
        self.pw = PH.PhysicsWorld(self.W, self.dt)

    def ugv(self, name, model, xy, yaw, h, res, idx):
        from umass_lidar.isim import robots_usd as RU
        return self.PH.WheeledRobot(self.pw, RU.ensure_robot_usd("ugv", model), name, model, xy, yaw, h, res)

    def uav(self, name, p, xyz, yaw, idx):
        from umass_lidar.isim import robots_usd as RU
        return self.PH.Quadrotor(self.pw, RU.ensure_robot_usd("uav", p.get("name", "quad")), name, xyz, yaw, p)

    def step(self):
        self.pw.step()

    def top_camera(self, center, span, gz, hfov):
        return _Top(self.ST.TopDownCamera(self.W, center, span, gz, width=1080, height=1080, hfov=hfov, far=4000.0))

    def chase_camera(self, name, dist):
        return _Top(self.ST.ChaseCamera(self.W, dist, path=f"/World/Cameras/{name}_chase"))

    def rgbd_camera(self, robot, pitch_down_deg):
        return self.PH.RobotCamera(self.W, robot, pitch_down_deg)

    def render(self):
        self.pw.start()
        self.W.capture(subframes=self.a.subframes)

    def viewer(self, targets, follow, overview, colors):
        return _Viewer(self.app, self.W)

    def close(self, interactive):
        from umass_lidar.isim import close_app
        close_app()


def _extra(ap):
    ap.add_argument("--subframes", type=int, default=2, help="RTX subframes per rendered frame")
    ap.add_argument("--gs", default=None, help="Gaussian splatting NuRec USDZ (scripts/train_gs.py) drawn instead of the "
                    "twin's tiles; physics / collision stay the twin's (--collision). Known issue: the robot depth "
                    "images come out empty (NuRec volumes do not write the depth annotator)")
    ap.add_argument("--gs-twin", choices=("none", "ground", "all"), default="none",
                    help="with --gs: twin tiles drawn too; 'ground' = hybrid (ortho ground mesh + splats above it, "
                    "with a USDZ from scripts/gs_strip_ground.py)")
    ap.add_argument("--gs-offset", type=float, nargs=3, default=None,
                    help="with --gs: translation of the splats into this twin's frame (trained in another twin's)")


def main():
    a = FR.parse_args(__doc__, extra=_extra)
    FR.run(a, IsimBackend, script="scripts/isim/run_fleet.py")


if __name__ == "__main__":
    main()
