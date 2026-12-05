"""Isaac Sim backend (Isaac Sim 5.1, env umasstwin-isim from environment-isaacsim.yml).

Isaac Sim must be started before anything imports pxr / omni, so every entry script (scripts/isim/*) starts with

    from umass_lidar.isim import start_app
    app = start_app(headless=True)
    from umass_lidar.isim import stage as ST      # pxr / omni imports are fine from here on

The simulator-free core (scene, rig, traj_replay, fleet_plan, nav, uav.QuadController / RotorModel) is shared with
the Isaac Gym backend (umass_lidar/sim.py); outputs (trajectory CSVs, cameras.csv T_wc, intrinsics.json, uint16 mm
depth) have the same format in both.
"""
from __future__ import annotations

import os

_APP = None


def start_app(headless=True, width=1280, height=720, texture_streaming=False, **settings):
    """Create the SimulationApp (once). settings go to SimulationApp's launch config. Texture streaming is off by
    default: every texture is resident at full resolution from the first capture (with streaming on, the twin's
    17 MP tiles sharpen over ~40 rendered frames, so stills and the first video frames come out blurred)."""
    global _APP
    if _APP is None:
        from isaacsim import SimulationApp
        cfg = dict(headless=headless, width=width, height=height, anti_aliasing=0)
        if not texture_streaming:
            cfg["extra_args"] = ["--/rtx-transient/resourcemanager/enableTextureStreaming=false"]
        cfg.update(settings)
        _APP = SimulationApp(cfg)
        # the Kit log is very chatty at Info level; warnings and errors still reach the console
        import carb
        carb.settings.get_settings().set("/log/level", "warning")
        carb.settings.get_settings().set("/log/outputStreamLevel", "Warning")
    return _APP


def app():
    return _APP


def close_app():
    """SimulationApp.close() can hang on some exits; flush and leave hard, like the Isaac Gym scripts do."""
    import sys
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
