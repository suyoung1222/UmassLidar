#!/usr/bin/env python
"""Re-render a recorded run_fleet.py run with the point-cloud renderer (Potree-like look), for presentation.

The sim (Isaac Gym) stays as it is; this reads the poses it logged and draws the twin's coloured point cloud
as blended, depth-scaled splats with eye-dome lighting over an ortho ground underlay, plus the robot meshes.
Nothing of the twin's mesh / voxel fill colours is used. The robots' own sensors are not affected.

    conda activate umasstwin
    python scripts/render_replay.py outputs/fleet/pond_261128_131434                  # top + chase (+ ego) videos
    python scripts/render_replay.py <run> --frames 300 900                            # PNG stills of every view
    python scripts/render_replay.py <run> --camera 150 80 30  145 100 5 --frames 300  # extra fixed camera

Outputs in <run>/replay/ (or --out):
    topview.mp4                 whole map from above, trajectories and robot markers drawn on top
    <robot>_chase.mp4           third-person view behind each robot (--chase-dist / --chase-dist-uav / --chase-pitch)
    <robot>_ego.mp4             the robot's D455 view, only if the run was recorded with --record-ego / --record-all
                                (same poses and intrinsics as <robot>/rgb/*.jpg, at the recording frame rate)
    custom.mp4                  with --camera
    <view>_<frame>.png          with --frames, instead of the videos

Any run_fleet run can be replayed: trajectory_<robot>.csv holds the poses at 30 Hz.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from umass_lidar import splat_render as R  # noqa: E402
from umass_lidar.viz import label  # noqa: E402

LOG_HZ = 30.0          # run_fleet logs every robot pose at 30 Hz


def read_traj(path):
    rows = list(csv.DictReader(open(path)))
    cols = ["t", "x", "y", "z", "qx", "qy", "qz", "qw", "yaw"]
    a = np.array([[float(r[c]) for c in cols] for r in rows])
    return dict(frame=np.array([int(r["frame"]) for r in rows]), t=a[:, 0], xyz=a[:, 1:4], quat=a[:, 4:8], yaw=a[:, 8])


def smooth_yaw(yaw, k=0.05):
    out, a = np.empty_like(yaw), yaw[0]
    for i, y in enumerate(yaw):
        a += k * ((y - a + np.pi) % (2 * np.pi) - np.pi)
        out[i] = a
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run_fleet output folder (has result.json and trajectory_<robot>.csv)")
    ap.add_argument("--config", default=None, help="twin config (default configs/<twin>.json)")
    ap.add_argument("--las", default=None, help="coloured point cloud (default: the config's \"las\")")
    ap.add_argument("--views", nargs="+", default=None, choices=("top", "chase", "ego"),
                    help="default: top and chase, plus ego when the run has RGB-D recordings")
    ap.add_argument("--robots", nargs="+", default=None, help="robots for chase / ego (default all)")
    ap.add_argument("--fps", type=float, default=30.0, help="video frame rate of top / chase / custom (divisor of 30)")
    ap.add_argument("--size", type=int, nargs=2, default=(1920, 1080), help="top / chase / custom image size")
    ap.add_argument("--ss", type=int, default=2, help="supersampling factor (anti-aliasing)")
    ap.add_argument("--point-size", type=float, default=0.2, help="splat diameter [m] (point spacing is ~0.1 m on pond)")
    ap.add_argument("--edl", type=float, default=1.0, help="eye-dome lighting strength (0 = off)")
    ap.add_argument("--no-blend", action="store_true", help="plain opaque splats instead of blended ones")
    ap.add_argument("--no-ground", action="store_true", help="no textured ground (points only)")
    ap.add_argument("--keep-ground-points", action="store_true",
                    help="keep the points within --ground-band of the bare ground (default: the textured ground replaces them)")
    ap.add_argument("--ground-band", type=float, default=0.3, help="height above the bare ground counted as ground [m]")
    ap.add_argument("--fog", type=float, default=1500.0, help="haze distance [m] in chase / ego / custom (0 = off)")
    ap.add_argument("--chase-dist", type=float, default=12.0, help="UGV chase camera distance [m]")
    ap.add_argument("--chase-dist-uav", type=float, default=5.0, help="UAV chase camera distance [m] (a Starling is 0.36 m wide)")
    ap.add_argument("--chase-pitch", type=float, default=25.0, help="chase camera angle above the horizon [deg]")
    ap.add_argument("--chase-fov", type=float, default=50.0, help="chase camera vertical field of view [deg]")
    ap.add_argument("--camera", type=float, nargs=6, default=None, metavar=("EX", "EY", "EZ", "TX", "TY", "TZ"),
                    help="extra fixed camera: eye and target in local metres")
    ap.add_argument("--frames", type=int, nargs="+", default=None,
                    help="write PNG stills at these trajectory frames (30 Hz frame column) instead of videos")
    ap.add_argument("--start", type=float, default=0.0, help="start time [s]")
    ap.add_argument("--end", type=float, default=None, help="end time [s]")
    ap.add_argument("--max-points", type=int, default=None, help="random subsample of the point cloud")
    ap.add_argument("--quality", type=float, default=6.0, help="mp4 quality 0-10 (imageio; 8+ gives very large files)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    run = Path(a.run)
    res_ = json.loads((run / "result.json").read_text())
    root = Path(res_["twin"]).parent
    meta = json.loads((root / "ground.json").read_text())
    cfg_path = Path(a.config) if a.config else ROOT / "configs" / f"{root.name}.json"
    las = a.las or (json.loads(cfg_path.read_text()).get("las") if cfg_path.exists() else None)
    if not las:
        sys.exit(f"no point cloud: pass --las (no \"las\" in {cfg_path})")
    robots = res_["robots"]
    names = list(robots)
    sel = a.robots or names
    traj = {n: read_traj(run / f"trajectory_{n}.csv") for n in names}
    colors = {n: tuple(int(255 * c) for c in robots[n].get("color_rgb", (1, 1, 1))) for n in names}
    has_ego = {n: (run / n / "cameras.csv").exists() for n in sel}
    views = a.views or (["top", "chase"] + (["ego"] if any(has_ego.values()) else []))
    out = Path(a.out) if a.out else run / "replay"
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    W, H = a.size
    ren = R.SplatRenderer(W, H, ss=a.ss)
    n_pts = R.load_twin_scene(ren, res_["twin"], las, meta, ground=not a.no_ground,
                              keep_ground_points=a.keep_ground_points, ground_band=a.ground_band,
                              max_points=a.max_points, log=lambda m: print(f"[replay] {m}", flush=True))
    g_bare = np.load(root / "ground_ground.npy")
    urdfs = {n: ROOT / "assets/robots" / robots[n]["model"] / f"{robots[n]['model']}.urdf" for n in names}
    ren.mesh_of = {n: ren.add_mesh(*R.urdf_visual_mesh(urdfs[n])) for n in names if urdfs[n].exists()}
    print(f"[replay] {n_pts / 1e6:.1f} M points from {las}, loaded in {time.time() - t0:.1f} s", flush=True)
    kw = dict(point_size_m=a.point_size, edl=a.edl, blend=not a.no_blend)

    def robot_meshes(r, k):
        return [(r.mesh_of[n], R.pose_matrix(traj[n]["xyz"][k], traj[n]["quat"][k])) for n in names if n in r.mesh_of]

    # ---- cameras
    sx, sy = meta["size_xy"]
    gz = float(np.median(g_bare))
    hfov = np.radians(30.0)
    f_px = W / (2 * np.tan(hfov / 2))
    top_eye = np.array([sx / 2, sy / 2, gz + max(sx / W, sy / H) * f_px * 1.05])
    top_view = R.look_at(top_eye, [sx / 2, sy / 2, gz], up=(0, 1, 0))
    top_proj = R.perspective(np.degrees(2 * np.arctan(H / 2 / f_px)), W / H, near=1.0, far=5000.0)
    chase_proj = R.perspective(a.chase_fov, W / H, near=0.1, far=5000.0)
    cyaw = {n: smooth_yaw(traj[n]["yaw"]) for n in sel}
    pitch = np.radians(a.chase_pitch)

    def chase_view(n, k):
        p, yw = traj[n]["xyz"][k], cyaw[n][k]
        d = a.chase_dist_uav if robots[n].get("type") == "uav" else a.chase_dist
        eye = p + np.array([-d * np.cos(pitch) * np.cos(yw), -d * np.cos(pitch) * np.sin(yw), d * np.sin(pitch)])
        return R.look_at(eye, p + np.array([0, 0, 0.6]))

    def draw_top(img, k):
        for n in names:
            P = traj[n]["xyz"][:k + 1]
            uv, _ = R.project(P, top_view, top_proj, W, H)
            pts = uv.round().astype(np.int32)
            if len(pts) > 1:
                cv2.polylines(img, [pts], False, (0, 0, 0), 6, cv2.LINE_AA)
                cv2.polylines(img, [pts], False, colors[n], 3, cv2.LINE_AA)
            u = tuple(int(v) for v in pts[-1])
            cv2.circle(img, u, 9, colors[n], -1, cv2.LINE_AA); cv2.circle(img, u, 9, (0, 0, 0), 2, cv2.LINE_AA)
            label(img, n, (u[0] + 12, u[1] - 10), 0.6)
        cv2.rectangle(img, (0, 0), (W, 38), (0, 0, 0), -1)
        label(img, f"t={traj[names[0]]['t'][k]:6.1f}s   " + "   ".join(
            f"{n} {np.linalg.norm(np.diff(traj[n]['xyz'][:k + 1, :2], axis=0), axis=1).sum():.0f} m" for n in names),
              (10, 27), 0.7)
        return img

    ego = {}
    if "ego" in views:
        for n in sel:
            if not has_ego[n]:
                print(f"[replay] {n}: no {n}/cameras.csv (run without --record-ego), no ego view")
                continue
            intr = json.loads((run / n / "intrinsics.json").read_text())
            rows = list(csv.DictReader(open(run / n / "cameras.csv")))
            T = {int(r["frame"]): np.r_[np.array([float(r[f"T{i}{j}"]) for i in range(3) for j in range(4)]).reshape(3, 4),
                                        [[0, 0, 0, 1]]] for r in rows}
            ego[n] = dict(T=T, K=intr["K"], w=intr["width"], h=intr["height"], fps=intr.get("fps", 10.0))
    ego_ren = None
    if ego:
        e0 = next(iter(ego.values()))
        ego_ren = R.SplatRenderer(e0["w"], e0["h"], ss=a.ss, share=ren)
        ego_ren.mesh_of = ren.mesh_of

    n_frames = min(len(t["t"]) for t in traj.values())
    t_all = traj[names[0]]["t"]
    custom_view = R.look_at(a.camera[:3], a.camera[3:]) if a.camera else None

    def render_all(k, sink, only_ego=False):
        """Render every selected view at trajectory index k; sink(name, img)."""
        if "top" in views and not only_ego:
            sink("topview", draw_top(ren.render(top_view, top_proj, robot_meshes(ren, k), fog_m=0.0, **kw), k))
        if "chase" in views and not only_ego:
            for n in sel:
                img = ren.render(chase_view(n, k), chase_proj, robot_meshes(ren, k), fog_m=a.fog, **kw)
                label(img, f"{n}  t={t_all[k]:6.1f}s", (12, 32), 0.8)
                sink(f"{n}_chase", img)
        if custom_view is not None and not only_ego:
            sink("custom", ren.render(custom_view, chase_proj, robot_meshes(ren, k), fog_m=a.fog, **kw))
        fr = int(traj[names[0]]["frame"][k])
        for n, e in ego.items():
            if fr in e["T"]:
                proj = R.proj_from_K(e["K"], e["w"], e["h"])
                sink(f"{n}_ego", ego_ren.render(R.view_from_cv(e["T"][fr]), proj, robot_meshes(ego_ren, k),
                                                fog_m=a.fog, max_px=48.0, **kw))

    if a.frames:
        index = {int(f): i for i, f in enumerate(traj[names[0]]["frame"])}
        for fr in a.frames:
            if fr not in index:
                print(f"[replay] frame {fr} not in the trajectory (0..{n_frames - 1})"); continue
            render_all(index[fr], lambda name, img: cv2.imwrite(str(out / f"{name}_{fr:06d}.png"), img[..., ::-1]))
        print(f"[replay] stills -> {out}")
        return

    import imageio
    step = max(1, int(round(LOG_HZ / a.fps)))
    writers = {}

    def sink(name, img):
        if name not in writers:
            fps = ego[name[:-4]]["fps"] if name.endswith("_ego") else LOG_HZ / step
            writers[name] = imageio.get_writer(out / f"{name}.mp4", fps=fps, quality=a.quality, macro_block_size=1)
        writers[name].append_data(img)

    ks = [k for k in range(0, n_frames) if t_all[k] >= a.start and (a.end is None or t_all[k] <= a.end)]
    ego_frames = set().union(*[set(e["T"]) for e in ego.values()]) if ego else set()
    t1 = time.time()
    for i, k in enumerate(ks):
        fr = int(traj[names[0]]["frame"][k])
        if i % step == 0 or fr in ego_frames:      # (an ego frame between two video frames: only the ego views)
            render_all(k, sink, only_ego=i % step != 0)
        if i % 300 == 0:
            print(f"[replay] t={t_all[k]:6.1f}s  ({i + 1}/{len(ks)}, {time.time() - t1:.0f} s)", flush=True)
    for w in writers.values():
        w.close()
    print(f"[replay] {len(writers)} videos -> {out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
