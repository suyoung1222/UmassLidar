#!/usr/bin/env python
"""EE2023 RTK photos (Mavic 3E, Region08_09_10_15_16) of one site -> COLMAP dataset for Gaussian splatting (3DGRUT).

The RTK camera positions (XMP, fixed solution, ~1 cm) are ground truth, but the photos carry only the nominal gimbal
angles, so the orientations (and the lens) come from one SfM run with the RTK positions as priors:

    nadir photos near the site  ->  SIFT (pycolmap)  ->  spatial matching on the RTK positions
    ->  incremental mapping + bundle adjustment with position priors (DJI factory lens as the start)
    ->  residuals SfM camera centre vs RTK (how well SfM and the GT agree)
    ->  constant shift RTK frame -> site LAS (Airborne.las crop) frame, so the splats sit on the twin

    <out>/sparse/0/{cameras,images,points3D}.txt   FULL_OPENCV camera, poses and initial points in the site frame
    <out>/images/, images_2/, images_4/            symlinks to the photos, reduced copies (EXIF kept)
    <out>/colmap/                                  SfM database + raw model (RTK frame)
    <out>/export.json                              site, photos, SfM vs RTK residuals, RTK -> LAS shift, counts
    <out>/check_projection.jpg                     initial points drawn into 3 photos

    python scripts/select_region.py --name north_village --bbox 702660 4697340 702990 4697670   # LAS crop (+margin)
    python scripts/export_gs_rtk.py --name north_village --bbox 702700 4697380 702950 4697630 \
        --las data/sites/north_village.las --out data/gs/north_village_rtk
    python scripts/train_gs.py data/gs/north_village_rtk --name nv_rtk_f4

Env: umasstwin (pycolmap 3.12, laspy). Heights: the RTK height datum is whatever the XMP AbsoluteAltitude holds; the
shift to the LAS frame absorbs it (export.json records it).
"""
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from umass_lidar.resepi import utm_forward                               # noqa: E402
from umass_lidar.structure import voxel_reduce                           # noqa: E402

RTK_DEFAULT = "~/mydata/worldmodel/rss2027/EE2023/Aerial Images/Region08_09_10_15_16"


def read_xmp(path):
    b = Path(path).open("rb").read(100000)
    i = b.find(b"<x:xmpmeta")
    x = b[i:b.find(b"</x:xmpmeta>", i)].decode(errors="ignore")

    def g(k):
        m = re.search(k + r'="([^"]*)"', x)
        return m.group(1) if m else None
    lon = g("GpsLongitude") or g("GpsLongtitude")
    if g("GpsLatitude") is None or lon is None:
        return None
    return dict(lat=float(g("GpsLatitude")), lon=float(lon), alt=float(g("AbsoluteAltitude")),
                rtk_flag=int(g("RtkFlag") or -1), std_h=float(g("RtkStdLon") or "nan"),
                std_v=float(g("RtkStdHgt") or "nan"), pitch=float(g("GimbalPitchDegree") or "nan"),
                dewarp=g("DewarpData"))


def dewarp_params(dewarp, w, h):
    """DJI DewarpData 'date;fx,fy,cx,cy,k1,k2,p1,p2,k3' (cx, cy offsets from the image centre) -> FULL_OPENCV."""
    v = [float(s) for s in dewarp.split(";")[1].split(",")]
    fx, fy, dx, dy, k1, k2, p1, p2, k3 = v
    return [fx, fy, w / 2 + dx, h / 2 + dy, k1, k2, p1, p2, k3, 0.0, 0.0, 0.0]


def read_las_crop(path, origin, voxel):
    import laspy
    las = laspy.read(str(path))
    xyz = np.stack([las.x - origin[0], las.y - origin[1], las.z - origin[2]], 1)
    rgb = np.stack([las.red, las.green, las.blue], 1).astype(np.float64)
    if rgb.max() > 255:
        rgb /= 256.0
    P, C, _ = voxel_reduce(xyz, voxel, extra=rgb)
    return P, np.clip(np.round(C), 0, 255).astype(np.uint8)


def coarse_offset(src, ref, cell=1.0):
    """Median offset ref - src on a 2D grid (highest point per cell: roofs and ground), for a start shift."""
    def top(P):
        k = np.floor(P[:, :2] / cell).astype(np.int64)
        key = k[:, 0] * 1_000_003 + k[:, 1]
        o = np.lexsort((-P[:, 2], key))
        u, i = np.unique(key[o], return_index=True)
        return dict(zip(u.tolist(), P[o][i, 2].tolist()))
    a, b = top(src), top(ref)
    d = np.array([b[k] - a[k] for k in a.keys() & b.keys()])
    return float(np.median(d)), len(d)


def write_reduced(out, names, factors):
    from PIL import Image
    for f in factors:
        (out / f"images_{f}").mkdir(exist_ok=True)
    for n, name in enumerate(names):
        todo = [f for f in factors if not (out / f"images_{f}" / name).exists()]
        if todo:
            with Image.open(out / "images" / name) as im:
                exif = im.info.get("exif", b"")
                im = im.convert("RGB")
                for f in todo:
                    im.reduce(f).save(out / f"images_{f}" / name, quality=95, exif=exif)
        if n % 50 == 0:
            print(f"[gs] images {n}/{len(names)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                    help="site, UTM 18N")
    ap.add_argument("--out", required=True)
    ap.add_argument("--photos", default=RTK_DEFAULT, help="folder searched recursively for *.JPG")
    ap.add_argument("--las", default=None, help="site LAS crop (select_region.py) for the frame shift and points")
    ap.add_argument("--margin", type=float, default=40.0, help="photos with the centre this far outside the site too")
    ap.add_argument("--max-size", type=int, default=2640, help="SIFT image size")
    ap.add_argument("--threads", type=int, default=6,
                    help="SIFT / matching threads (each CPU SIFT thread holds a 20 MP photo: 32 threads ran out of RAM)")
    ap.add_argument("--prior-std", type=float, default=0.03, help="floor of the RTK position std in the BA (m)")
    ap.add_argument("--init", choices=["sfm", "las", "both"], default="both", help="initial points")
    ap.add_argument("--voxel", type=float, default=0.4, help="LAS initial point voxel (m)")
    ap.add_argument("--factors", type=int, nargs="*", default=[2, 4])
    ap.add_argument("--refine-dist", action="store_true",
                    help="also refine the distortion in the final BA (default: keep the DJI factory distortion)")
    ap.add_argument("--redo-sfm", action="store_true", help="delete colmap/ (features too) and run SfM again")
    ap.add_argument("--redo-mapping", action="store_true", help="keep the features and matches, map again")
    a = ap.parse_args()

    import pycolmap
    t0 = time.time()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = a.bbox

    # 1) RTK photos near the site
    photos = sorted(Path(a.photos).expanduser().rglob("*.JPG"))
    meta = {}
    for p in photos:
        m = read_xmp(p)
        if m is None or m["rtk_flag"] != 50 or not m["pitch"] < -80:
            continue
        E, N = utm_forward(np.array([m["lat"]]), np.array([m["lon"]]), 18)
        m["E"], m["N"] = float(E[0]), float(N[0])
        if x0 - a.margin <= m["E"] <= x1 + a.margin and y0 - a.margin <= m["N"] <= y1 + a.margin:
            meta[p.name] = dict(m, path=str(p))
    names = sorted(meta)
    if len(names) < 10:
        sys.exit(f"only {len(names)} RTK nadir photos near the site")
    alts = np.array([meta[n]["alt"] for n in names])
    ref_P = ref_C = None
    if a.las:                                       # origin height near the ground (10th percentile of the LAS)
        ref_P, ref_C = read_las_crop(a.las, np.array([x0, y0, 0.0]), a.voxel)
        z0 = float(np.percentile(ref_P[:, 2], 10))
        ref_P[:, 2] -= z0
    else:
        z0 = float(np.median(alts) - 120.0)
    origin = np.array([x0, y0, z0])
    prior = {n: np.array([meta[n]["E"] - x0, meta[n]["N"] - y0, meta[n]["alt"] - z0]) for n in names}
    print(f"[gs] {len(names)} RTK photos (median std {np.nanmedian([meta[n]['std_h'] for n in names]):.3f} m), "
          f"origin {np.round(origin, 3).tolist()}", flush=True)

    img_dir = out / "images"
    img_dir.mkdir(exist_ok=True)
    for n in names:
        if not (img_dir / n).exists():
            (img_dir / n).symlink_to(meta[n]["path"])

    # 2) SfM with RTK position priors (RTK frame = site-local E, N, AbsoluteAltitude - z0)
    cdir = out / "colmap"
    if a.redo_sfm and cdir.exists():
        shutil.rmtree(cdir)
    cdir.mkdir(exist_ok=True)
    db_path, sparse = cdir / "database.db", cdir / "sparse"
    if a.redo_mapping and sparse.exists():
        shutil.rmtree(sparse)
    from PIL import Image
    with Image.open(img_dir / names[0]) as im:
        W, H = im.size
    cam0 = dewarp_params(meta[names[0]]["dewarp"], W, H)
    if not (sparse / "0").exists() and not db_path.exists():
        ro = pycolmap.ImageReaderOptions()
        ro.camera_model = "FULL_OPENCV"
        ro.camera_params = ",".join(f"{v:.10g}" for v in cam0)
        so = pycolmap.SiftExtractionOptions()
        so.max_image_size = a.max_size
        so.use_gpu = False
        so.num_threads = a.threads
        print("[gs] SIFT ...", flush=True)
        pycolmap.extract_features(str(db_path), str(img_dir), image_names=names,
                                  camera_mode=pycolmap.CameraMode.SINGLE, camera_model="FULL_OPENCV",
                                  reader_options=ro, sift_options=so)
    if not (sparse / "0").exists():
        # the image reader already stored the EXIF GPS (WGS84, uncorrected heights) as priors: replace them with the
        # RTK positions in the site frame
        db = pycolmap.Database()
        db.open(str(db_path))
        db.clear_pose_priors()
        for img in db.read_all_images():
            m = meta[img.name]
            sh, sv = max(a.prior_std, m["std_h"]), max(a.prior_std, m["std_v"])
            db.write_pose_prior(img.image_id, pycolmap.PosePrior(
                prior[img.name], np.diag([sh * sh, sh * sh, sv * sv]), pycolmap.PosePriorCoordinateSystem.CARTESIAN))
        db.close()
        mo = pycolmap.SpatialMatchingOptions()
        mo.max_num_neighbors, mo.max_distance, mo.ignore_z = 30, 200.0, False
        mo.num_threads = a.threads
        sm = pycolmap.SiftMatchingOptions()
        sm.use_gpu = False
        sm.num_threads = a.threads
        print("[gs] spatial matching ...", flush=True)
        pycolmap.match_spatial(str(db_path), sift_options=sm, matching_options=mo)
        io = pycolmap.IncrementalPipelineOptions()
        io.use_prior_position = True
        io.use_robust_loss_on_prior_position = True
        # the DJI factory lens stays fixed while the model grows: refining 8 distortion terms + principal point on
        # the 2-image initial pair diverged (k3 -1.4, cx +246 px) and no further photo registered
        io.ba_refine_focal_length = False
        io.ba_refine_principal_point = False
        io.ba_refine_extra_params = False
        sparse.mkdir(exist_ok=True)
        print("[gs] incremental mapping with RTK priors ...", flush=True)
        recs = pycolmap.incremental_mapping(str(db_path), str(img_dir), str(sparse), options=io)
        best = max(recs, key=lambda k: recs[k].num_reg_images())
        rec = recs[best]
        # then one global BA over all photos refines the lens (focal + principal point; distortion with --refine-dist)
        bo = pycolmap.BundleAdjustmentOptions()
        bo.refine_focal_length, bo.refine_principal_point, bo.refine_extra_params = True, True, a.refine_dist
        e0 = rec.compute_mean_reprojection_error()
        pycolmap.bundle_adjustment(rec, bo)
        print(f"[gs] lens BA: reprojection {e0:.3f} -> {rec.compute_mean_reprojection_error():.3f} px", flush=True)
        shutil.rmtree(sparse / "0", ignore_errors=True)
        (sparse / "0").mkdir(parents=True)
        rec.write(str(sparse / "0"))
    rec = pycolmap.Reconstruction(str(sparse / "0"))

    def pose(img):
        T = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        return T.rotation.matrix(), np.asarray(T.translation)
    regs = [img for img in rec.images.values() if img.has_pose]
    Cs = {img.name: -pose(img)[0].T @ pose(img)[1] for img in regs}
    # the BA keeps the RTK frame; a Sim3 to the priors guards against a model that ignored them
    rn = sorted(Cs)
    src, dst = np.array([Cs[n] for n in rn]), np.array([prior[n] for n in rn])
    sim = pycolmap.align_reconstruction_to_locations(rec, rn, dst, 3, pycolmap.RANSACOptions(max_error=0.5))
    if sim is not None:
        rec.transform(sim)
        regs = [img for img in rec.images.values() if img.has_pose]
        Cs = {img.name: -pose(img)[0].T @ pose(img)[1] for img in regs}
        src = np.array([Cs[n] for n in rn])
    res = src - dst
    rmse_h = float(np.sqrt(np.mean(np.sum(res[:, :2] ** 2, 1))))
    rmse_v = float(np.sqrt(np.mean(res[:, 2] ** 2)))
    cam = rec.cameras[regs[0].camera_id]
    print(f"[gs] SfM: {len(regs)}/{len(names)} photos registered, {len(rec.points3D)} points, reprojection "
          f"{rec.compute_mean_reprojection_error():.3f} px; camera centre vs RTK: RMSE horizontal {rmse_h*100:.1f} cm, "
          f"vertical {rmse_v*100:.1f} cm (max {np.abs(res).max()*100:.1f} cm)", flush=True)

    # 3) RTK frame -> LAS frame (constant shift), initial points
    sfm_P = np.array([p.xyz for p in rec.points3D.values()])
    sfm_C = np.array([p.color for p in rec.points3D.values()], np.uint8)
    shift, align = np.zeros(3), {}
    if ref_P is not None:
        dz, ncell = coarse_offset(sfm_P, ref_P)
        from build_twin_aerial import estimate_align

        class _C:
            xyz = (sfm_P + [0, 0, dz]).astype(np.float32)
        refz = out / "ref_las.npz"
        np.savez(refz, xyz=ref_P.astype(np.float32))
        align = estimate_align(_C, refz, init=(0, 0, 0))
        shift = np.array(align["shift"]) + [0, 0, dz]
        align["coarse_dz"], align["coarse_cells"] = dz, ncell
        print(f"[gs] RTK -> LAS frame shift {np.round(shift, 3).tolist()} m (NN median {align['nn_median']:.3f} m)",
              flush=True)
    pts, cols = [], []
    if a.init in ("sfm", "both"):
        pts.append(sfm_P + shift); cols.append(sfm_C)
    if a.init in ("las", "both") and ref_P is not None:
        pts.append(ref_P); cols.append(ref_C)
    P, Cc = np.concatenate(pts), np.concatenate(cols)

    # 4) COLMAP text in the site (LAS) frame
    sp = out / "sparse/0"
    sp.mkdir(parents=True, exist_ok=True)
    prm = list(cam.params)
    (sp / "cameras.txt").write_text("# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n"
                                    f"1 FULL_OPENCV {cam.width} {cam.height} " + " ".join(f"{v:.10g}" for v in prm) + "\n")
    from export_gs_aerial import check_projection, rot_to_qvec
    lines = ["# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME", "# (empty 2D point line)"]
    for i, img in enumerate(sorted(regs, key=lambda m: m.name), 1):
        R, t = pose(img)
        C = -R.T @ t + shift
        t2 = -R @ C
        lines += [f"{i} " + " ".join(f"{v:.10f}" for v in rot_to_qvec(R)) + " " + " ".join(f"{v:.6f}" for v in t2)
                  + f" 1 {img.name}", ""]
    (sp / "images.txt").write_text("\n".join(lines) + "\n")
    with open(sp / "points3D.txt", "w") as f:
        f.write("# POINT3D_ID X Y Z R G B ERROR TRACK[]\n")
        for i, (p, c) in enumerate(zip(P, Cc), 1):
            f.write(f"{i} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]} 0\n")
    write_reduced(out, sorted(img.name for img in regs), a.factors)
    info = dict(site=a.name, bbox_utm=list(a.bbox), origin=origin.tolist(), photos=a.photos, las=a.las,
                n_photos=len(names), n_registered=len(regs), n_sfm_points=len(sfm_P), n_init_points=int(len(P)),
                init=a.init, factory_camera=cam0, refined_camera=prm,
                sfm_vs_rtk=dict(rmse_horizontal_m=rmse_h, rmse_vertical_m=rmse_v,
                                max_abs_m=float(np.abs(res).max()), mean_m=res.mean(0).tolist(),
                                reprojection_px=float(rec.compute_mean_reprojection_error())),
                rtk_to_las_shift=shift.tolist(), align=align, factors=a.factors,
                frame="site local (LAS frame): x east, y north, z up (m), origin = origin")
    (out / "export.json").write_text(json.dumps(info, indent=2))
    if a.factors:
        check_projection(out, max(a.factors))
    print(f"[gs] done in {time.time() - t0:.0f} s -> {out}")
    print(f"[gs] next: python scripts/train_gs.py {out} --name <experiment> "
          f"--max-gaussians {max(1_000_000, int(np.ceil(len(P) / 1e5)) * 100_000)}")


if __name__ == "__main__":
    main()
