#!/usr/bin/env python
"""EE2023 aerial photos + Metashape poses of one or more chunks -> COLMAP-format dataset for Gaussian splatting (3DGRUT).

No SfM is run: camera poses and the adjusted calibration come from the Metashape project (umass_lidar.metashape),
the initial points from back-projected Metashape depth maps. Everything is expressed in the twin's local frame
(configs/<site>.json origin), after a constant shift aerial -> twin frame estimated against the twin's own points
(one per chunk, which also removes chunk-to-chunk offsets), so the splats line up with the twin's collision mesh.

    <out>/sparse/0/cameras.txt     one FULL_OPENCV camera per chunk sensor (Metashape k1..k3, p1/p2 swapped)
    <out>/sparse/0/images.txt      world -> camera poses of the photos that see the site
    <out>/sparse/0/points3D.txt    initial points (depth-map cloud, voxel-reduced)
    <out>/images/                  symlinks to the full-resolution photos (several chunks: <Region>_<label>.JPG)
    <out>/images_<f>/              photos reduced by f (JPEG, EXIF kept), for dataset.downsample_factor=f
    <out>/export.json              site, chunks + their shifts, chunk overlap gaps, selection and counts
    <out>/check_projection.jpg     points3D projected into 3 photos (outlines must coincide)
    <out>/cloud_raw[_<chunk>].npz  depth-map cloud cache per chunk (delete it to rebuild)

    python scripts/export_gs_aerial.py --config configs/blue_wall.json --out data/gs/blue_wall_aerial
    python scripts/export_gs_aerial.py --config configs/education.json --out data/gs/education_aerial \\
        --chunk Set2/16 Set2/15 Set1/41 --priors

Tiles of a large site (scripts/gs_tiles.py): --align-only measures the chunk shifts over the whole site and stops;
a tile config (gs_tiles.py split) carries those shifts ("chunk_shifts", used as they are) and its rotated core /
training rectangles ("tile": photos are chosen by coverage of the core, initial points kept inside the training
rectangle + --margin), and --cloud-cache points the tiles at the whole-site depth-map clouds.

Env: reading the Metashape depth maps needs OpenEXR, which is in the processing env `umasslidar` (not in
`umasstwin`). Then train with scripts/train_gs.py (3DGRUT venv, scripts/setup_3dgrut.sh).
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from umass_lidar import metashape as MS                                   # noqa: E402
from umass_lidar.structure import voxel_reduce                            # noqa: E402

EE2023 = "~/mydata/worldmodel/rss2027/EE2023"
CHUNK_DEFAULT = EE2023 + "/AlignedChunksViaPointClouds/AllCampusUAS_Survey_SubregionSet_2_CloudAligned.files/15"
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


def in_rect(xy, rect, grow=0.0):
    """Points (N, >=2) inside a rotated rectangle {center, u, v, half} (twin local frame) grown by grow (m)."""
    d = np.asarray(xy)[:, :2] - np.asarray(rect["center"])
    return (np.abs(d @ np.asarray(rect["u"])) <= rect["half"][0] + grow) & \
        (np.abs(d @ np.asarray(rect["v"])) <= rect["half"][1] + grow)


def site_coverage(chunk, bounds, ground_z, nu=32, nv=22, rect=None):
    """Fraction of each photo (pixel grid, distortion ignored) whose ray hits the plane z = ground_z inside bounds
    (or inside the rotated rectangle rect)."""
    rays = {}
    for sid, s in chunk.sensors.items():
        u, v = np.meshgrid((np.arange(nu) + 0.5) / nu * s["w"], (np.arange(nv) + 0.5) / nv * s["h"])
        rays[sid] = np.stack([(u.ravel() - s["w"] / 2 - s["cx"]) / s["f"],
                              (v.ravel() - s["h"] / 2 - s["cy"]) / s["f"], np.ones(u.size)], -1)   # camera rays
    x0, y0, x1, y1 = bounds
    cov = np.zeros(len(chunk.C))
    for k in range(len(chunk.C)):
        r = rays[int(chunk.sensor_id[k])] @ chunk.R[k].T
        t = (ground_z - chunk.C[k, 2]) / np.where(r[:, 2] < -1e-6, r[:, 2], np.nan)
        p = chunk.C[k, :2] + t[:, None] * r[:, :2]
        ok = np.isfinite(p[:, 0])
        cov[k] = np.mean(ok & (in_rect(np.nan_to_num(p), rect) if rect is not None else
                               (p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)))
    return cov


def write_colmap(out, photos, P, rgb):
    """photos: list of (chunk, camera index k, image name). One FULL_OPENCV camera per (chunk, sensor)."""
    sp = out / "sparse/0"
    sp.mkdir(parents=True, exist_ok=True)
    cams, cam_lines = {}, ["# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]"]
    lines = ["# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME", "# (empty 2D point line)"]
    for i, (chunk, k, name) in enumerate(photos, 1):
        key = (id(chunk), int(chunk.sensor_id[k]))
        if key not in cams:
            s = chunk.cam(k)
            cams[key] = len(cams) + 1
            # COLMAP / OpenCV: x' += 2 p1 x y + p2 (r^2 + 2 x^2); Metashape has p1 and p2 the other way round.
            # Both put the centre of pixel (0, 0) at (0.5, 0.5).
            params = [s["f"], s["f"], s["w"] / 2 + s["cx"], s["h"] / 2 + s["cy"], s["k1"], s["k2"], s["p2"], s["p1"],
                      s["k3"], 0.0, 0.0, 0.0]
            cam_lines.append(f"{cams[key]} FULL_OPENCV {s['w']} {s['h']} " + " ".join(f"{p:.10g}" for p in params))
        Rcw = chunk.R[k].T
        t = -Rcw @ chunk.C[k]
        q = rot_to_qvec(Rcw)
        lines += [f"{i} " + " ".join(f"{x:.10f}" for x in q) + " " + " ".join(f"{x:.6f}" for x in t)
                  + f" {cams[key]} {name}", ""]
    (sp / "cameras.txt").write_text("\n".join(cam_lines) + "\n")
    (sp / "images.txt").write_text("\n".join(lines) + "\n")
    with open(sp / "points3D.txt", "w") as f:
        f.write("# POINT3D_ID X Y Z R G B ERROR TRACK[]\n")
        for i, (p, c) in enumerate(zip(P, rgb), 1):
            f.write(f"{i} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]} 0\n")
    return len(cams)


def write_images(out, photos, factors):
    from PIL import Image
    (out / "images").mkdir(parents=True, exist_ok=True)
    for f in factors:
        (out / f"images_{f}").mkdir(exist_ok=True)
    for n, (chunk, k, name) in enumerate(photos):
        src = chunk.photo_path(k)
        link = out / "images" / name
        if not link.is_symlink():
            link.symlink_to(src)
        todo = [f for f in factors if not (out / f"images_{f}" / name).exists()]
        if todo:
            with Image.open(src) as im:
                exif = im.info.get("exif", b"")
                im = im.convert("RGB")
                for f in todo:
                    im.reduce(f).save(out / f"images_{f}" / name, quality=95, exif=exif)
        if n % 50 == 0:
            print(f"[gs] images {n}/{len(photos)}", flush=True)


def _qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def check_projection(out, factor):
    """Read the written COLMAP files back, project points3D into the first photo of every camera (single camera:
    first / middle / last photo) with its FULL_OPENCV model and draw them next to the photo (photo edges in yellow) -> <out>/check_projection.jpg.
    Building outlines should coincide. Points outside the field of view are dropped before the distortion (the
    polynomial folds back beyond the image corner and would smear them into radial streaks)."""
    import cv2
    sp = out / "sparse/0"
    cams = {}
    for ln in (sp / "cameras.txt").read_text().splitlines():
        if ln and ln[0] != "#":
            c = ln.split()
            cams[c[0]] = (int(c[2]), int(c[3]), *map(float, c[4:13]))
    imgs = [ln.split() for ln in (sp / "images.txt").read_text().splitlines() if ln and ln[0] != "#"]
    pts = np.loadtxt(sp / "points3D.txt", comments="#", usecols=(1, 2, 3, 4, 5, 6))
    P, C = pts[:, :3], pts[:, 3:].astype(np.uint8)
    pick = {e[8]: e for e in reversed(imgs)}                        # first photo of every camera
    sel = list(pick.values()) if len(pick) > 1 else [imgs[0], imgs[len(imgs) // 2], imgs[-1]]
    rows = []
    for e in sel:
        W, H, fx, fy, cx, cy, k1, k2, p1, p2, k3 = cams[e[8]]
        # undistorted radius of the image corners (+5 %): beyond it the distortion polynomial is not valid
        r_max = 1.05 * max(np.hypot(u / fx, v / fy) for u in (-cx, W - cx) for v in (-cy, H - cy))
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
        cv2.putText(photo, e[9], (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        rows.append(np.hstack([photo, ren]))
    rows = [cv2.resize(r, (rows[0].shape[1], round(r.shape[0] * rows[0].shape[1] / r.shape[1]))) for r in rows]
    cv2.imwrite(str(out / "check_projection.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"[gs] projection check -> {out / 'check_projection.jpg'}", flush=True)


CHUNK_ALIAS = {"Set1": EE2023 + "/AlignedChunksViaPointClouds/AllCampusUASSurvey_SubregionSet_1.files",
               "Set2": EE2023 + "/AlignedChunksViaPointClouds/AllCampusUAS_Survey_SubregionSet_2_CloudAligned.files"}


def resolve_chunk(c):
    """'Set2/16' -> the Metashape chunk directory; anything else is a path."""
    head, _, tail = c.partition("/")
    return str(Path(CHUNK_ALIAS[head]).expanduser() / tail) if head in CHUNK_ALIAS and tail else str(Path(c).expanduser())


def chunk_tag(c):
    head, _, tail = c.partition("/")
    return f"{head.lower()}_{tail}" if head in CHUNK_ALIAS else Path(c).parent.name.split("_")[-1].replace(".files", "") \
        + "_" + Path(c).name


def coarse_dz(src, ref, cell=2.0):
    """Median height offset ref - src over cells both clouds cover (highest point per cell: roofs and ground)."""
    def top(P):
        k = np.floor(P[:, :2] / cell).astype(np.int64)
        key = k[:, 0] * 1_000_003 + k[:, 1]
        o = np.lexsort((-P[:, 2], key))
        u, i = np.unique(key[o], return_index=True)
        return u, P[o][i, 2]
    ka, za = top(src); kb, zb = top(ref)
    _, ia, ib = np.intersect1d(ka, kb, return_indices=True)
    return float(np.median(zb[ib] - za[ia])) if len(ia) > 100 else 0.0, int(len(ia))


def overlap_gap(A, B, voxel=0.25, n=60000):
    """Median distance from points of A to the nearest point of B, over the cells (5 m) both clouds cover."""
    from scipy.spatial import cKDTree
    ca = set(map(tuple, np.floor(A[:, :2] / 5).astype(int))); cb = set(map(tuple, np.floor(B[:, :2] / 5).astype(int)))
    both = ca & cb
    if not both:
        return None, 0
    keep = np.array([tuple(c) in both for c in np.floor(A[:, :2] / 5).astype(int)])
    a = A[keep]
    a = a[np.random.default_rng(0).choice(len(a), min(n, len(a)), replace=False)]
    b, _, _ = voxel_reduce(B.astype(np.float64), voxel)
    d = cKDTree(b).query(a, distance_upper_bound=2.0, workers=-1)[0]
    return float(np.median(d[np.isfinite(d)])), len(both) * 25


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="site config (origin, bbox_utm) of the twin to align to")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", nargs="+", default=[CHUNK_DEFAULT],
                    help="Metashape chunk(s): <project>.files/<chunk> directories or Set1/<id>, Set2/<id>; "
                         "every chunk gets its own shift onto the twin")
    ap.add_argument("--component", type=int, default=1)
    ap.add_argument("--photos", default=None,
                    help="photo folder (single chunk only); default: each photo's path from the chunk's frame.zip")
    ap.add_argument("--min-cover", type=float, default=0.15,
                    help="keep photos with at least this fraction of the image on the site (ground plane)")
    ap.add_argument("--margin", type=float, default=40.0, help="initial points this far outside the site too (m)")
    ap.add_argument("--voxel", type=float, default=0.4,
                    help="initial point voxel size (m); 0.4 gives ~1 M points on blue_wall + 40 m margin")
    ap.add_argument("--factors", type=int, nargs="*", default=[2, 4], help="reduced image copies to write")
    ap.add_argument("--align-ref", default=None,
                    help="points npz (xyz, twin frame) to estimate the aerial -> twin shift against "
                         "(default data/<site>/points_sub20.npz, else data/<site>/cloud.npz; 'none' keeps --shift)")
    ap.add_argument("--shift", type=float, nargs=3, default=None,
                    help="initial aerial -> twin shift (the search spans +-4 m around it; the height is re-estimated "
                         "per chunk). Default: -3 -6 -28.2 against a handheld LiDAR reference (points_sub20.npz), "
                         "0 0 0 against a LAS twin from Airborne.las (the same photogrammetry)")
    ap.add_argument("--priors", action="store_true",
                    help="also write the geometric priors of scripts/gs_geo_train.py: Metashape depth + multi-view "
                         "confidence per photo (priors_<f>/) and the bare-earth DEM of the site twin (dem.npz)")
    ap.add_argument("--priors-factor", type=int, default=4, help="training image reduction the depth priors match")
    ap.add_argument("--dem-offset", type=float, default=0.0,
                    help="twin ground minus photogrammetry ground (m); blue_wall: 0.11 (2026 LiDAR vs 2023 photos)")
    ap.add_argument("--align-only", action="store_true",
                    help="build the chunk clouds, measure each chunk's shift and the overlap gaps, write export.json "
                         "and stop (scripts/gs_tiles.py split runs this on the whole site)")
    ap.add_argument("--cloud-cache", default=None,
                    help="folder with cloud_raw_<chunk>.npz to read (e.g. the whole-site clouds of --align-only); "
                         "default --out. Points outside this site's box are dropped")
    a = ap.parse_args()

    t0 = time.time()
    site = json.loads(Path(a.config).read_text())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    origin = np.array(site["origin"], float)
    b = np.array(site["bbox_utm"], float)
    bounds = (b[0] - origin[0], b[1] - origin[1], b[2] - origin[0], b[3] - origin[1])
    multi = len(a.chunk) > 1
    if multi and a.photos:
        ap.error("--photos works with a single chunk only")
    ref = a.align_ref
    if ref is None:
        ref = next((str(p) for p in (ROOT / "data" / site["name"] / "points_sub20.npz",
                                     ROOT / "data" / site["name"] / "cloud.npz") if p.exists()), "none")
    if ref != "none":
        R = np.load(ref)["xyz"]
        R = R[np.random.default_rng(0).choice(len(R), min(len(R), 2_000_000), replace=False)].astype(np.float64)
    if a.shift is None:
        a.shift = site.get("cloud_init_shift") or \
            (list(SHIFT_INIT) if "points_sub20" in Path(ref).name else [0.0, 0.0, 0.0])
    m = a.margin
    box = (bounds[0] - m, bounds[1] - m, bounds[2] + m, bounds[3] + m)
    tile = site.get("tile")                           # gs_tiles.py: rotated core / training rectangles (local frame)
    given = site.get("chunk_shifts", {})              # gs_tiles.py: shifts measured once on the whole site
    cache = Path(a.cloud_cache) if a.cloud_cache else out

    # 1) per chunk: depth-map cloud around the site, then its own shift onto the twin's points
    chunks, metas, clouds = [], [], []
    for c in a.chunk:
        cdir, tag = resolve_chunk(c), chunk_tag(c)
        cfg = dict(chunk_dir=cdir, component=a.component, photos_dir=a.photos, origin=list(origin))
        raw = cache / ("cloud_raw.npz" if not multi else f"cloud_raw_{tag}.npz")
        chunk = MS.Chunk(dict(cfg, align_shift=list(a.shift)))
        if not raw.exists():
            MS.build_cloud(chunk, box, raw)
        cloud = MS.Cloud(raw)
        if a.cloud_cache:                             # a whole-site cloud: this site's box only
            idx = cloud.query(box)
            cloud = SimpleNamespace(xyz=cloud.xyz[idx], rgb=cloud.rgb[idx])
            print(f"[gs] {tag}: {len(idx)/1e6:.1f} M cached points in the box", flush=True)
        if len(cloud.xyz) < 1000:                     # a tile outside this chunk's footprint
            print(f"[gs] {tag}: no depth points over the site; chunk skipped", flush=True)
            continue
        shift = np.array(a.shift, float)
        info = {}
        if c in given:
            shift = np.array(given[c], float)
            info = dict(source="config chunk_shifts")
            print(f"[gs] {tag}: aerial -> twin shift {np.round(shift, 3).tolist()} (from the config)", flush=True)
        elif ref != "none":
            from build_twin_aerial import estimate_align
            dz, ncell = coarse_dz(cloud.xyz[::7].astype(np.float64), R)
            print(f"[gs] {tag}: coarse height offset {dz:+.2f} m over {ncell} cells", flush=True)
            info = estimate_align(cloud, ref, init=(0, 0, dz))
            shift = shift + np.array(info["shift"])
            print(f"[gs] {tag}: aerial -> twin shift {np.round(shift, 3).tolist()} "
                  f"(nn median {info['nn_median']:.3f} m, {info['inlier_frac_0p5']*100:.0f} % of the reference "
                  f"within 0.5 m)", flush=True)
        else:
            print(f"[gs] {tag}: no reference points; shift {shift.tolist()}")
        delta = shift - np.array(a.shift, float)
        chunk = MS.Chunk(dict(cfg, align_shift=list(shift)), verbose=False)
        xyz = cloud.xyz.astype(np.float64) + delta
        Pv, rgbv, _ = voxel_reduce(xyz, min(a.voxel, 0.2), extra=cloud.rgb.astype(np.float64))
        if tile:                                      # initial points: training rectangle + margin only
            k = in_rect(Pv, tile["train"], grow=m)
            Pv, rgbv = Pv[k], rgbv[k]
        clouds.append((Pv, rgbv))
        chunks.append(chunk)
        metas.append(dict(chunk=c, dir=cdir, tag=tag, shift=shift.tolist(), cloud_init_shift=list(a.shift), align=info))
        del cloud, xyz

    if a.align_only:                                  # gs_tiles.py split: shifts + gaps of the whole site, no dataset
        gaps = {}
        for i in range(len(clouds)):
            for j in range(i + 1, len(clouds)):
                g, area = overlap_gap(clouds[i][0], clouds[j][0])
                if g is not None:
                    gaps[f"{metas[i]['tag']}~{metas[j]['tag']}"] = dict(median_m=g, overlap_m2=area)
                    print(f"[gs] overlap {metas[i]['tag']} ~ {metas[j]['tag']}: median gap {g:.3f} m over "
                          f"{area / 1e4:.1f} ha", flush=True)
        (out / "export.json").write_text(json.dumps(dict(site=site["name"], config=str(a.config), chunks=metas,
                                                         overlap=gaps, origin=list(origin), align_ref=ref,
                                                         align_only=True), indent=2))
        print(f"[gs] align only: done in {time.time() - t0:.0f} s -> {out / 'export.json'}")
        return

    # 2) photos that see the site
    Z = np.concatenate([P[:, 2][(P[:, 0] >= bounds[0]) & (P[:, 0] <= bounds[2]) &
                                (P[:, 1] >= bounds[1]) & (P[:, 1] <= bounds[3])] for P, _ in clouds])
    ground_z = float(np.percentile(Z, 20))
    photos = []
    for chunk, meta in zip(chunks, metas):
        cov = site_coverage(chunk, bounds, ground_z, rect=tile["core"] if tile else None)
        keep = np.nonzero(cov >= a.min_cover)[0]
        keep = keep[np.argsort([chunk.labels[k] for k in keep])]
        keep = [int(k) for k in keep if chunk.photo_path(k).exists()]
        meta.update(n_photos=len(keep), cover_median=float(np.median(cov[keep])) if keep else 0.0)
        print(f"[gs] {meta['tag']}: {len(keep)} / {len(cov)} photos cover >= {a.min_cover:.0%} of the site "
              f"(cover median {meta['cover_median']:.2f})", flush=True)
        for k in keep:
            src = chunk.photo_path(k)
            photos.append((chunk, k, f"{src.parent.name}_{src.name}" if multi else src.name))
    names = [n for _, _, n in photos]
    assert len(set(names)) == len(names), "duplicate image names"
    print(f"[gs] {len(photos)} photos in total (ground z {ground_z:.1f} m)", flush=True)

    # 3) chunk-to-chunk consistency where two chunks see the same ground (after their shifts)
    gaps = {}
    for i in range(len(clouds)):
        for j in range(i + 1, len(clouds)):
            g, area = overlap_gap(clouds[i][0], clouds[j][0])
            if g is not None:
                gaps[f"{metas[i]['tag']}~{metas[j]['tag']}"] = dict(median_m=g, overlap_m2=area)
                print(f"[gs] overlap {metas[i]['tag']} ~ {metas[j]['tag']}: median gap {g:.3f} m over "
                      f"{area / 1e4:.1f} ha", flush=True)

    # 4) initial points (union of the chunks)
    P, rgb, _ = voxel_reduce(np.concatenate([c[0] for c in clouds]), a.voxel,
                             extra=np.concatenate([c[1] for c in clouds]))
    rgb = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    print(f"[gs] initial points {len(P)/1e6:.2f} M (voxel {a.voxel} m)", flush=True)

    n_cams = write_colmap(out, photos, P, rgb)
    write_images(out, photos, a.factors)
    meta = dict(site=site["name"], config=str(a.config), chunks=metas, overlap=gaps, component=a.component,
                photos=a.photos, origin=list(origin), bounds_local=list(bounds), align_ref=ref,
                ground_z=ground_z, min_cover=a.min_cover, n_photos=len(photos), n_cameras=n_cams, n_points=int(len(P)),
                factors=a.factors, tile=tile, frame="twin local: x east, y north, z up (m)")
    if not multi:                            # keys of the single-chunk export (kept for older readers)
        meta.update(chunk=metas[0]["dir"], shift=metas[0]["shift"], align=metas[0]["align"])
    (out / "export.json").write_text(json.dumps(meta, indent=2))
    if a.factors:
        check_projection(out, max(a.factors))
    if a.priors:
        from umass_lidar import gs_priors
        from umass_lidar.sim_assets import load_terrain_data
        for chunk in chunks:
            sel = [(k, n) for c, k, n in photos if c is chunk]
            if sel:
                gs_priors.write_depth_priors(chunk, [k for k, _ in sel], [n for _, n in sel], out, a.priors_factor)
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
