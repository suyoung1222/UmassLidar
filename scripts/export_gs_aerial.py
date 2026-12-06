#!/usr/bin/env python
"""EE2023 aerial photos + Metashape poses of one chunk -> COLMAP-format dataset for Gaussian splatting (3DGRUT).

No SfM is run: camera poses and the adjusted calibration come from the Metashape project (umass_lidar.metashape),
the initial points from back-projected Metashape depth maps. Everything is expressed in the twin's local frame
(configs/<site>.json origin), after a constant shift aerial -> twin frame estimated against the twin's own points,
so the splats line up with the twin's collision mesh.

    <out>/sparse/0/cameras.txt     one FULL_OPENCV camera (Metashape k1..k3, p1/p2 swapped to the OpenCV order)
    <out>/sparse/0/images.txt      world -> camera poses of the photos that see the site
    <out>/sparse/0/points3D.txt    initial points (depth-map cloud, voxel-reduced)
    <out>/images/                  symlinks to the full-resolution photos
    <out>/images_<f>/              photos reduced by f (JPEG, EXIF kept), for dataset.downsample_factor=f
    <out>/export.json              site, chunk, shift, selection and counts
    <out>/check_projection.jpg     points3D projected into 3 photos (outlines must coincide)
    <out>/cloud_raw.npz            depth-map cloud cache (delete it to rebuild)

    python scripts/export_gs_aerial.py --config configs/blue_wall.json --out data/gs/blue_wall_aerial

Env: reading the Metashape depth maps needs OpenEXR, which is in the processing env `umasslidar` (not in
`umasstwin`). Then train with scripts/train_gs.py (3DGRUT venv, scripts/setup_3dgrut.sh).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from umass_lidar import metashape as MS                                   # noqa: E402
from umass_lidar.structure import voxel_reduce                            # noqa: E402

EE2023 = "~/mydata/worldmodel/rss2027/EE2023"
CHUNK_DEFAULT = EE2023 + "/AlignedChunksViaPointClouds/AllCampusUAS_Survey_SubregionSet_2_CloudAligned.files/15"
PHOTOS_DEFAULT = EE2023 + "/Aerial Images/Region24"
# aerial (Metashape chunk, ~orthometric heights) -> handheld LiDAR frame (ellipsoidal), found on blue_wall
SHIFT_INIT = (-3.0, -6.0, -28.2)


def rot_to_qvec(R):
    """3x3 rotation -> COLMAP quaternion (w, x, y, z)."""
    w = np.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2]); y = np.copysign(y, R[0, 2] - R[2, 0]); z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def site_coverage(chunk, bounds, ground_z, nu=32, nv=22):
    """Fraction of each photo (pixel grid, distortion ignored) whose ray hits the plane z = ground_z inside bounds."""
    s = chunk.sensors[int(chunk.sensor_id[0])]
    u, v = np.meshgrid((np.arange(nu) + 0.5) / nu * s["w"], (np.arange(nv) + 0.5) / nv * s["h"])
    d = np.stack([(u.ravel() - s["w"] / 2 - s["cx"]) / s["f"], (v.ravel() - s["h"] / 2 - s["cy"]) / s["f"],
                  np.ones(u.size)], -1)                                             # camera rays
    x0, y0, x1, y1 = bounds
    cov = np.zeros(len(chunk.C))
    for k in range(len(chunk.C)):
        r = d @ chunk.R[k].T
        t = (ground_z - chunk.C[k, 2]) / np.where(r[:, 2] < -1e-6, r[:, 2], np.nan)
        p = chunk.C[k, :2] + t[:, None] * r[:, :2]
        cov[k] = np.mean((p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1))
    return cov


def write_colmap(out, chunk, keep, P, rgb):
    sp = out / "sparse/0"
    sp.mkdir(parents=True, exist_ok=True)
    s = chunk.sensors[int(chunk.sensor_id[keep[0]])]
    # COLMAP / OpenCV: x' += 2 p1 x y + p2 (r^2 + 2 x^2); Metashape has p1 and p2 the other way round.
    # Both put the centre of pixel (0, 0) at (0.5, 0.5).
    params = [s["f"], s["f"], s["w"] / 2 + s["cx"], s["h"] / 2 + s["cy"], s["k1"], s["k2"], s["p2"], s["p1"],
              s["k3"], 0.0, 0.0, 0.0]
    (sp / "cameras.txt").write_text("# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n"
                                    f"1 FULL_OPENCV {s['w']} {s['h']} " + " ".join(f"{p:.10g}" for p in params) + "\n")
    lines = ["# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME", "# (empty 2D point line)"]
    for i, k in enumerate(keep, 1):
        Rcw = chunk.R[k].T
        t = -Rcw @ chunk.C[k]
        q = rot_to_qvec(Rcw)
        lines += [f"{i} " + " ".join(f"{x:.10f}" for x in q) + " " + " ".join(f"{x:.6f}" for x in t)
                  + f" 1 {chunk.photo_path(k).name}", ""]
    (sp / "images.txt").write_text("\n".join(lines) + "\n")
    with open(sp / "points3D.txt", "w") as f:
        f.write("# POINT3D_ID X Y Z R G B ERROR TRACK[]\n")
        for i, (p, c) in enumerate(zip(P, rgb), 1):
            f.write(f"{i} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]} 0\n")


def write_images(out, chunk, keep, factors):
    from PIL import Image
    (out / "images").mkdir(parents=True, exist_ok=True)
    for f in factors:
        (out / f"images_{f}").mkdir(exist_ok=True)
    for n, k in enumerate(keep):
        src = chunk.photo_path(k)
        link = out / "images" / src.name
        if not link.exists():
            link.symlink_to(src)
        todo = [f for f in factors if not (out / f"images_{f}" / src.name).exists()]
        if todo:
            with Image.open(src) as im:
                exif = im.info.get("exif", b"")
                im = im.convert("RGB")
                for f in todo:
                    im.reduce(f).save(out / f"images_{f}" / src.name, quality=95, exif=exif)
        if n % 50 == 0:
            print(f"[gs] images {n}/{len(keep)}", flush=True)


def _qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def check_projection(out, factor):
    """Read the written COLMAP files back, project points3D into the first / middle / last photo with the
    FULL_OPENCV model and draw them next to the photo (photo edges in yellow) -> <out>/check_projection.jpg.
    Building outlines should coincide. Points outside the field of view are dropped before the distortion (the
    polynomial folds back beyond the image corner and would smear them into radial streaks)."""
    import cv2
    sp = out / "sparse/0"
    cam = (sp / "cameras.txt").read_text().splitlines()[1].split()
    W, H = int(cam[2]), int(cam[3])
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = map(float, cam[4:13])
    imgs = [ln.split() for ln in (sp / "images.txt").read_text().splitlines() if ln and ln[0] != "#"]
    pts = np.loadtxt(sp / "points3D.txt", comments="#", usecols=(1, 2, 3, 4, 5, 6))
    P, C = pts[:, :3], pts[:, 3:].astype(np.uint8)
    # undistorted radius of the image corners (+5 %): beyond it the distortion polynomial is not valid
    r_max = 1.05 * max(np.hypot(u / fx, v / fy) for u in (-cx, W - cx) for v in (-cy, H - cy))
    rows = []
    for e in (imgs[0], imgs[len(imgs) // 2], imgs[-1]):
        X = P @ _qmat(np.array(e[1:5], float)).T + np.array(e[5:8], float)
        ok = X[:, 2] > 1
        ok[ok] = np.hypot(X[ok, 0] / X[ok, 2], X[ok, 1] / X[ok, 2]) < r_max
        x, y = X[ok, 0] / X[ok, 2], X[ok, 1] / X[ok, 2]
        r2 = x * x + y * y
        rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        u = (fx * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + cx) / factor
        v = (fy * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + cy) / factor
        w, h = W // factor, H // factor
        ui, vi = np.floor(u).astype(int), np.floor(v).astype(int)
        m = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        o = np.argsort(-X[ok, 2][m])                        # far first, near overwrites
        ren = np.zeros((h, w, 3), np.uint8)
        ren[vi[m][o], ui[m][o]] = C[ok][m][o][:, ::-1]
        ren = cv2.dilate(ren, np.ones((3, 3), np.uint8))
        photo = cv2.imread(str(out / f"images_{factor}" / e[9]))
        ren[cv2.Canny(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), 80, 160) > 0] = (0, 255, 255)
        rows.append(np.hstack([photo, ren]))
    cv2.imwrite(str(out / "check_projection.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"[gs] projection check -> {out / 'check_projection.jpg'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="site config (origin, bbox_utm) of the twin to align to")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", default=CHUNK_DEFAULT, help="Metashape <project>.files/<chunk> directory")
    ap.add_argument("--component", type=int, default=1)
    ap.add_argument("--photos", default=PHOTOS_DEFAULT)
    ap.add_argument("--min-cover", type=float, default=0.15,
                    help="keep photos with at least this fraction of the image on the site (ground plane)")
    ap.add_argument("--margin", type=float, default=40.0, help="initial points this far outside the site too (m)")
    ap.add_argument("--voxel", type=float, default=0.4,
                    help="initial point voxel size (m); 0.4 gives ~1 M points on blue_wall + 40 m margin")
    ap.add_argument("--factors", type=int, nargs="*", default=[2, 4], help="reduced image copies to write")
    ap.add_argument("--align-ref", default=None,
                    help="points npz (xyz, twin frame) to estimate the aerial -> twin shift against "
                         "(default data/<site>/points_sub20.npz; 'none' keeps --shift)")
    ap.add_argument("--shift", type=float, nargs=3, default=SHIFT_INIT)
    ap.add_argument("--priors", action="store_true",
                    help="also write the geometric priors of scripts/gs_geo_train.py: Metashape depth + multi-view "
                         "confidence per photo (priors_<f>/) and the bare-earth DEM of the site twin (dem.npz)")
    ap.add_argument("--priors-factor", type=int, default=4, help="training image reduction the depth priors match")
    ap.add_argument("--dem-offset", type=float, default=0.0,
                    help="twin ground minus photogrammetry ground (m); blue_wall: 0.11 (2026 LiDAR vs 2023 photos)")
    a = ap.parse_args()

    t0 = time.time()
    site = json.loads(Path(a.config).read_text())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    origin = np.array(site["origin"], float)
    b = np.array(site["bbox_utm"], float)
    bounds = (b[0] - origin[0], b[1] - origin[1], b[2] - origin[0], b[3] - origin[1])
    cfg = dict(chunk_dir=a.chunk, component=a.component, photos_dir=a.photos, origin=list(origin))

    # 1) depth-map cloud around the site (with the initial shift), then the shift onto the twin's points
    raw = out / "cloud_raw.npz"
    chunk = MS.Chunk(dict(cfg, align_shift=list(a.shift)))
    if not raw.exists():
        m = a.margin
        MS.build_cloud(chunk, (bounds[0] - m, bounds[1] - m, bounds[2] + m, bounds[3] + m), raw)
    cloud = MS.Cloud(raw)
    shift = np.array(a.shift, float)
    ref = a.align_ref or str(ROOT / "data" / site["name"] / "points_sub20.npz")
    info = {}
    if ref != "none" and Path(ref).exists():
        from build_twin_aerial import estimate_align
        info = estimate_align(cloud, ref, init=(0, 0, 0))
        shift = shift + np.array(info["shift"])
        print(f"[gs] aerial -> twin shift {np.round(shift, 3).tolist()} (nn median {info['nn_median']:.3f} m)")
    else:
        print(f"[gs] no reference points ({ref}); shift {shift.tolist()}")
    delta = shift - np.array(a.shift, float)
    chunk = MS.Chunk(dict(cfg, align_shift=list(shift)), verbose=False)

    # 2) photos that see the site
    xyz = cloud.xyz.astype(np.float64) + delta
    inside = (xyz[:, 0] >= bounds[0]) & (xyz[:, 0] <= bounds[2]) & (xyz[:, 1] >= bounds[1]) & (xyz[:, 1] <= bounds[3])
    ground_z = float(np.percentile(xyz[inside, 2], 20))
    cov = site_coverage(chunk, bounds, ground_z)
    keep = np.nonzero(cov >= a.min_cover)[0]
    keep = keep[np.argsort([chunk.labels[k] for k in keep])]
    keep = np.array([k for k in keep if chunk.photo_path(k).exists()])
    print(f"[gs] {len(keep)} / {len(cov)} photos cover >= {a.min_cover:.0%} of the site "
          f"(ground z {ground_z:.1f} m, cover median {np.median(cov[keep]):.2f})", flush=True)

    # 3) initial points
    P, rgb, _ = voxel_reduce(xyz, a.voxel, extra=cloud.rgb.astype(np.float64))
    rgb = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    print(f"[gs] initial points {len(P)/1e6:.2f} M (voxel {a.voxel} m, from {len(xyz)/1e6:.1f} M)", flush=True)

    write_colmap(out, chunk, keep, P, rgb)
    write_images(out, chunk, keep, a.factors)
    meta = dict(site=site["name"], config=str(a.config), chunk=a.chunk, component=a.component, photos=a.photos,
                origin=list(origin), bounds_local=list(bounds), shift=shift.tolist(), align=info,
                ground_z=ground_z, min_cover=a.min_cover, n_photos=int(len(keep)), n_points=int(len(P)),
                factors=a.factors, frame="twin local: x east, y north, z up (m)")
    (out / "export.json").write_text(json.dumps(meta, indent=2))
    if a.factors:
        check_projection(out, max(a.factors))
    if a.priors:
        from umass_lidar import gs_priors
        from umass_lidar.sim_assets import load_terrain_data
        gs_priors.write_depth_priors(chunk, [chunk.photo_path(k).name for k in keep], out, a.priors_factor)
        ground = ROOT / "assets/twin" / site["name"] / "ground"
        if ground.with_suffix(".json").exists():
            gm, gh = load_terrain_data(ground)
            gs_priors.write_dem(out, gh, gm.get("mesh_res", 0.25), offset=a.dem_offset)
            print(f"[gs] DEM {gh.shape} from {ground} (offset {a.dem_offset} m) -> {out / 'dem.npz'}", flush=True)
        else:
            print(f"[gs] no twin ground at {ground}: no dem.npz", flush=True)
    print(f"[gs] done in {time.time() - t0:.0f} s -> {out}")
    print(f"[gs] next: python scripts/train_gs.py {out} --name <experiment> "
          f"--max-gaussians {max(1_000_000, int(np.ceil(len(P) / 1e5)) * 100_000)}")


if __name__ == "__main__":
    main()
