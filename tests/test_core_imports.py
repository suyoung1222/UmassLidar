#!/usr/bin/env python
"""The backend-neutral core must import (and do a little maths) in BOTH simulator envs without pulling in a simulator:

    conda activate umasstwin && python tests/test_core_imports.py        # Isaac Gym env: py3.8, numpy 1.23
    <isaac sim env python> tests/test_core_imports.py                    # Isaac Sim env: py3.11, numpy 2.x

Also collected by pytest where it is installed. umass_lidar/sim.py (Isaac Gym) and the Isaac Sim backend are not core.
"""
import importlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CORE = ["sim_assets", "scene", "rig", "nav", "fleet_plan", "fleet_run", "traj_replay", "uav", "mesh", "viz"]
SIMULATORS = ("isaacgym", "isaacsim", "omni", "pxr", "torch")


def test_core_imports_without_simulator():
    for m in CORE:
        importlib.import_module(f"umass_lidar.{m}")
    loaded = sorted(s for s in SIMULATORS if s in sys.modules)
    assert not loaded, f"core modules imported {loaded}"


def test_rig_maths():
    from umass_lidar import rig
    q = rig.quat_rpy(0.1, -0.2, 0.7)
    assert np.allclose(rig.quat_to_R(q) @ [1, 0, 0], rig.quat_rot(q, [1, 0, 0]))
    assert abs(rig.quat_yaw(rig.quat_rpy(0, 0, 0.7)) - 0.7) < 1e-12
    top = rig.TopDownView((50, 50), (100, 100), 0.0, 1000, 1000, 40.0)
    assert tuple(top.project([50, 50, 0])[0]) == (500, 500)
    assert tuple(top.project([100, 50, 0])[0]) == (1000, 500)          # east edge of the span -> right edge
    K = rig.pinhole_K(rig.D455)
    assert K[0][2] == 640 and abs(K[0][0] - K[1][1]) < 1e-12
    wl, wr = rig.SkidSteer(dict(wheel_radius=0.2, track=1.0), 0.01).wheel_speeds(1.0, 0.0)
    assert wl == wr == 5.0


def test_rotor_model():
    from umass_lidar import uav
    m = uav.RotorModel(uav.STARLING, dt=1 / 120)
    hover = np.full(4, uav.STARLING["mass"] * 9.81 / 4)
    for _ in range(600):
        F, tau = m.step(hover, np.eye(3), np.zeros(3))
    assert abs(F[2] - uav.STARLING["mass"] * 9.81) < 1e-6 and np.allclose(tau, 0, atol=1e-9)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}: core is simulator free")
