#!/usr/bin/env python
"""Isaac Sim version of scripts/replay_trajectories.py: same options, same outputs (tracks_local.csv, topview.mp4,
<robot>_chase.mp4, stills, poses_rendered.csv), rendered with RTX from the twin's USD (scripts/isim/build_twin_usd.py
builds it on first use).

    conda activate umasstwin-isim
    M=data/trajectories/UAV_UGV_trajectories/education_15tasks_9601001
    python scripts/isim/replay_trajectories.py $M --headless --record --record-chase --speed 30
    python scripts/isim/replay_trajectories.py tests/data/blue_wall_demo --align tests/data/blue_wall_demo_align.json \\
        --top north --stills 0 30 60 --headless            # small test mission on blue_wall

Everything but run() (CLI, alignment, tracks, drawings) is the Isaac Gym script's, so both backends replay a mission
identically; --rest UGV UAV skips the resting-height settle and --log-poses writes what each frame rendered, which
makes the two backends' outputs directly comparable.
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from umass_lidar import traj_replay as TR  # noqa: E402

_spec = importlib.util.spec_from_file_location("replay_gym", ROOT / "scripts/replay_trajectories.py")
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)          # CLI + preparation only; Isaac Gym is imported inside its run(), never here


def run(a, mission, world, align, colors, out):
    from umass_lidar.isim import close_app, start_app
    app = start_app(headless=a.headless)
    import cv2
    from umass_lidar.isim import robots_usd as RU
    from umass_lidar.isim import stage as ST
    from umass_lidar.isim import twin_usd as TU

    h, res, sem, size = world["h"], world["res"], world["sem"], world["size_xy"]
    if world["dsm"] is not None:            # chase cameras keep clear of buildings (roof cells), not of tree canopies
        from scipy import ndimage
        roof = ndimage.maximum_filter(sem == 2, size=2 * int(round(1.5 / res)) + 1)
        world["cam_dsm"] = np.where(roof, world["dsm"], h)
    model = {"ugv": a.ugv_model, "uav": a.uav_model}
    usd = {k: RU.ensure_robot_usd(k, m, rigid=True) for k, m in model.items()}
    if a.rest:
        ugv_base, uav_rest = a.rest
    else:
        ugv_base, uav_rest = ST.measure_rest(usd["ugv"], usd["uav"])
    print(f"[replay] resting base height above ground: UGV {ugv_base:.3f} m, UAV {uav_rest:.3f} m "
          f"(UAV on the UGV deck at +{ugv_base + TR.UGV_DECK_M + uav_rest:.2f} m)", flush=True)

    paths = TU.ensure_twin_usd(world["twin"], world["meta"], None)        # visual only: posed, never simulated
    W = ST.open_twin(paths)
    if a.gs:
        keep = {"none": False, "ground": "ground", "all": True}[a.gs_twin]
        n = ST.add_gaussians(W, a.gs, keep_twin=keep, offset=a.gs_offset)
        print(f"[replay] Gaussian splatting visual layer: {a.gs} ({n} volume)", flush=True)
    robots = []
    for name, r in mission["robots"].items():
        p = ST.PosedRobot(W, usd[r["type"]], name, r["type"])
        p.view_dist = a.chase_dist_ugv if p.kind == "ugv" else a.chase_dist_uav
        p.pos, p.yaw, p.state, p.visible, p.last = np.zeros(3), 0.0, "", False, None
        robots.append(p)
    tracks = TR.build_tracks(mission, align, world, a.agl, a.clearance, a.ramp, a.climb,
                             ugv_base=ugv_base, uav_rest=uav_rest, deconflict=not a.no_deconflict)
    TR.write_tracks(out / "tracks_local.csv", tracks, world["origin"])

    def pose_all(T):
        for p in robots:
            pos, yaw, state, vis = TR.sample(tracks[p.name], T)
            p.state, p.visible = state, vis
            pos, quat = TR.robot_pose(p.kind, pos, yaw, vis, world["ground"], res)
            p.pos, p.yaw = pos, yaw
            if vis:
                p.last = (pos.copy(), yaw)
            p.set(pos, quat)

    ground = h[sem == 0] if (sem == 0).any() else h
    gz = float(np.median(ground))
    center, span = (size / 2, size) if a.top == "full" else TR.mission_bounds(tracks)
    tasks = TR.task_points(mission, align)
    nodes = [align.to_local(np.array([mission["nodes"][k]], float))[0] for k in mission["used_nodes"]]
    top = None
    if a.record or a.stills:
        if a.top == "square":
            side = 10000.0 * align.m_per_unit * (1 + 2 * a.top_margin)
            top = ST.TopDownCamera(W, align.to_local(np.array([[5000.0, -5000.0]]))[0], (side, side), gz,
                                   hfov=30.0, theta=np.radians(align.rot + align.drot), far=4000.0)
        else:
            top = ST.TopDownCamera(W, center, span, gz, width=1080, height=1080, hfov=30.0, far=4000.0)
    chases = {p.name: ST.ChaseCamera(W, p.view_dist, path=f"/World/Cameras/{p.name}_chase") for p in robots} \
        if (a.record_chase or a.stills) else {}

    t_end = mission["duration"] if a.t_end is None else min(a.t_end, mission["duration"])
    if a.stills:
        times = sorted(a.stills)
    else:
        n = int(np.floor((t_end - a.t_start) * a.fps / a.speed)) + 1
        times = [a.t_start + k * a.speed / a.fps for k in range(n)]
    writers = {}
    if (a.record or a.record_chase) and not a.stills:
        import imageio
        vid = lambda path: imageio.get_writer(path, fps=a.fps, quality=7, macro_block_size=1)  # noqa: E731
        if a.record:
            writers["top"] = vid(out / "topview.mp4")
        for nm in chases:
            writers[nm] = vid(out / f"{nm}_chase.mp4")
    print(f"[replay] {len(times)} frames, planner t {times[0]:.0f} .. {times[-1]:.0f} s at x{a.speed:g} "
          f"({len(times) / a.fps:.0f} s of video)", flush=True)

    plog = TR.PoseLog(out / "poses_rendered.csv") if a.log_poses else None
    t0 = time.time()
    for k, T in enumerate(times):
        pose_all(T)
        for p in robots:
            if p.name in chases and p.last is not None:
                chases[p.name].look(*TR.chase_view(chases[p.name], *p.last, world, first=k == 0 or bool(a.stills)))
        if top is not None or chases:
            W.capture(subframes=a.subframes)
        elif not a.headless:
            app.update()
        if plog is not None:
            for p in robots:
                if p.visible:
                    plog.add(T, p.name, "robot", p.world_pose())
            if top is not None:
                plog.add(T, "top", "camera", top.cam.optical_pose())
            for nm, c in chases.items():
                plog.add(T, f"{nm}_chase", "camera", c.cam.optical_pose())
        if top is not None:
            img = TR.draw_top(top.image(), top, T, robots, tracks, tasks, nodes, mission, colors, gz, a.speed)
            if a.stills:
                cv2.imwrite(str(out / f"still_{T:06.0f}_top.png"), img[..., ::-1])
            elif "top" in writers:
                writers["top"].append_data(img)
        for p in robots:
            if p.name not in chases:
                continue
            ci = np.ascontiguousarray(chases[p.name].image())
            bgr = tuple(int(255 * c) for c in colors[p.name])
            TR.text(ci, f"{p.name}  {p.state}", (14, 34), bgr, 0.8, 2)
            TR.text(ci, f"t = {T:6.0f} s", (14, 68), (255, 255, 255), 0.6, 2)
            if a.stills:
                cv2.imwrite(str(out / f"still_{T:06.0f}_{p.name}.png"), ci[..., ::-1])
            elif p.name in writers:
                writers[p.name].append_data(ci)
        if k % 100 == 0:
            print(f"[replay] frame {k}/{len(times)}  t={T:.0f} s  ({time.time() - t0:.0f} s wall)", flush=True)
    for w in writers.values():
        w.close()
    if plog is not None:
        plog.close()
    print(f"[replay] done ({time.time() - t0:.0f} s wall) -> {out}", flush=True)
    while not a.headless and a.hold and app.is_running():
        app.update()
    close_app()


if __name__ == "__main__":
    G.main(run_replay=run)
