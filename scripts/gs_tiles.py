#!/usr/bin/env python
"""Gaussian splatting of a site too large for one GPU run: split it into tiles, train them one by one, merge.

    split  the site polygon (a rotated rectangle, configs/<site>.json polygon_utm) -> grid of tiles. Each tile has a
           core (the part it keeps) and a training rectangle (core + --overlap). The aerial -> twin shift of every
           chunk is measured once on the whole site (export_gs_aerial.py --align-only, whole-site depth-map clouds
           in <out>/align/), so all tiles share one frame and merging needs no transform.
           -> <out>/<tile>.json (site config of the tile), <out>/tiles.json, <out>/tiles.png
    run    per tile: export_gs_aerial.py (photos covering the core, cached whole-site clouds, given shifts), then
           train_gs.py --geo (iterations from the photo count); tiles with a ckpt_last.pt are skipped.
    merge  keep, from every tile's ckpt_last.pt, the Gaussians whose centre lies in its core (cores partition the
           site: no duplicates) -> one checkpoint, then the NuRec USDZ via gs_strip_ground.py (--crop, --twin).

    conda activate umasslidar                                          # split / run (OpenEXR for the depth maps)
    python scripts/gs_tiles.py split --config configs/campus.json --grid 2 2 --overlap 50 \\
        --chunk Set2/14 Set2/15 Set2/10 --out data/gs/campus_tiles
    python scripts/gs_tiles.py run data/gs/campus_tiles
    third_party/3dgrut/.venv/bin/python scripts/gs_tiles.py merge data/gs/campus_tiles   # merge (torch)
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data/gs/runs"


def rect_of_polygon(poly):
    """4 corners (twin local, in order) -> rotated rectangle {center, u, v, half}; u along the first edge."""
    p = np.asarray(poly, float)
    e1, e2 = p[1] - p[0], p[3] - p[0]
    L1, L2 = np.linalg.norm(e1), np.linalg.norm(e2)
    u, v = e1 / L1, e2 / L2
    if abs(u @ v) > 0.02:
        raise SystemExit(f"site polygon is not a rectangle (edge angle {np.degrees(np.arccos(abs(u @ v))):.1f} deg)")
    v = v - (v @ u) * u
    v /= np.linalg.norm(v)
    return dict(center=p.mean(0).tolist(), u=u.tolist(), v=v.tolist(), half=[L1 / 2, L2 / 2])


def rect_corners(r, grow=0.0):
    c, u, v = (np.asarray(r[k]) for k in ("center", "u", "v"))
    a, b = r["half"][0] + grow, r["half"][1] + grow
    return np.array([c - a * u - b * v, c + a * u - b * v, c + a * u + b * v, c - a * u + b * v])


def run_dirs(name):
    return sorted((RUNS / name).glob("*/ckpt_last.pt"))


# ------------------------------------------------------------------ split

def split(a):
    site = json.loads(Path(a.config).read_text())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    origin = np.array(site["origin"], float)
    if "polygon_utm" not in site:
        raise SystemExit(f"{a.config} has no polygon_utm")
    poly = np.array(site["polygon_utm"], float)[:, :2] - origin[:2]
    S = rect_of_polygon(poly)

    align = out / "align"
    if not (align / "export.json").exists():
        cmd = [sys.executable, str(ROOT / "scripts/export_gs_aerial.py"), "--config", str(a.config), "--out",
               str(align), "--chunk", *a.chunk, "--align-only"]
        print("[tiles]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    ex = json.loads((align / "export.json").read_text())
    shifts = {m["chunk"]: m["shift"] for m in ex["chunks"]}
    init = ex["chunks"][0]["cloud_init_shift"]
    for k, g in ex.get("overlap", {}).items():
        flag = "" if g["median_m"] < 0.3 else "   <-- more than 0.3 m: a chunk is off"
        print(f"[tiles] chunk gap {k}: {g['median_m']:.3f} m over {g['overlap_m2'] / 1e4:.1f} ha{flag}")

    c, u, v = np.asarray(S["center"]), np.asarray(S["u"]), np.asarray(S["v"])
    gx, gy = a.grid
    ha, hb = S["half"][0] / gx, S["half"][1] / gy
    tiles = []
    for i in range(gx):
        for j in range(gy):
            cc = c + (-S["half"][0] + (2 * i + 1) * ha) * u + (-S["half"][1] + (2 * j + 1) * hb) * v
            core = dict(center=cc.tolist(), u=u.tolist(), v=v.tolist(), half=[ha, hb])
            train = dict(core, half=[ha + a.overlap, hb + a.overlap])
            tc = rect_corners(train)
            lo, hi = tc.min(0) + origin[:2], tc.max(0) + origin[:2]
            tid = f"t{i}{j}"
            cfg = dict(site, bbox_utm=[float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])],
                       polygon_utm=(tc + origin[:2]).round(2).tolist(),
                       tile=dict(id=tid, grid=[gx, gy], index=[i, j], overlap=a.overlap, core=core, train=train,
                                 site_config=str(a.config)),
                       chunk_shifts=shifts, cloud_init_shift=init, chunks=list(a.chunk))
            (out / f"{tid}.json").write_text(json.dumps(cfg, indent=2))
            tiles.append(dict(id=tid, config=str(out / f"{tid}.json"), core_ha=4 * ha * hb / 1e4,
                              train_ha=4 * (ha + a.overlap) * (hb + a.overlap) / 1e4))
            print(f"[tiles] {tid}: core {2 * ha:.0f} x {2 * hb:.0f} m ({tiles[-1]['core_ha']:.1f} ha), training "
                  f"{2 * (ha + a.overlap):.0f} x {2 * (hb + a.overlap):.0f} m", flush=True)
    (out / "tiles.json").write_text(json.dumps(dict(site=site["name"], config=str(a.config), site_rect=S, grid=[gx, gy],
                                                    overlap=a.overlap, chunks=list(a.chunk), shifts=shifts,
                                                    tiles=tiles), indent=2))
    draw(site, S, out, tiles)


def draw(site, S, out, tiles):
    import cv2
    g = ROOT / "assets/twin" / site["name"]
    h = np.load(g / "ground_height.npy")
    res = float(json.loads((g / "ground.json").read_text()).get("mesh_res", 0.25))
    f = max(1, int(round(1.0 / res)))                       # ~1 m per pixel
    hh = h[::f, ::f]
    lo, hi = np.nanpercentile(hh, [2, 98])
    img = cv2.applyColorMap((np.clip((hh - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_BONE)
    img = np.ascontiguousarray(img[::-1])                    # north up
    px = lambda P: np.stack([P[:, 0] / (res * f), img.shape[0] - P[:, 1] / (res * f)], 1).astype(np.int32)  # noqa
    cv2.polylines(img, [px(rect_corners(S))], True, (255, 255, 255), 2)
    cols = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0)]
    for n, t in enumerate(tiles):
        tl = json.loads(Path(t["config"]).read_text())["tile"]
        col = cols[n % len(cols)]
        cv2.polylines(img, [px(rect_corners(tl["core"]))], True, col, 2)
        cv2.polylines(img, [px(rect_corners(tl["train"]))], True, col, 1)
        cc = px(np.array([tl["core"]["center"]]))[0]
        cv2.putText(img, t["id"], tuple(int(x) for x in cc), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 3)
    cv2.imwrite(str(out / "tiles.png"), img)
    print(f"[tiles] overview -> {out / 'tiles.png'}")


# ------------------------------------------------------------------ run

def run(a):
    out = Path(a.tiles)
    T = json.loads((out / "tiles.json").read_text())
    todo = [t for t in T["tiles"] if not a.only or t["id"] in a.only]
    for t in todo:
        name = f"{T['site']}_{t['id']}"
        if run_dirs(name) and not a.force:
            print(f"[tiles] {t['id']}: {run_dirs(name)[-1]} exists, skipped", flush=True)
            continue
        ds = out / t["id"]
        t0 = time.time()
        if not (ds / "export.json").exists():
            cmd = [sys.executable, str(ROOT / "scripts/export_gs_aerial.py"), "--config", t["config"], "--out", str(ds),
                   "--chunk", *T["chunks"], "--cloud-cache", str(out / "align"), "--margin", str(a.margin),
                   "--voxel", str(a.voxel), "--priors"]
            print("[tiles]", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)
        ex = json.loads((ds / "export.json").read_text())
        iters = int(np.clip(round(a.visits * ex["n_photos"] / 1000) * 1000, a.min_iters, a.max_iters))
        print(f"[tiles] {t['id']}: {ex['n_photos']} photos, {ex['n_points'] / 1e6:.2f} M initial points -> "
              f"{iters} iterations", flush=True)
        if ex["n_points"] > a.max_gaussians:
            raise SystemExit(f"{t['id']}: {ex['n_points']} initial points > --max-gaussians; raise --voxel")
        cap = a.max_gaussians
        for attempt in range(a.retries + 1):
            before = set((RUNS / name).glob("*")) if (RUNS / name).exists() else set()
            cmd = [sys.executable, str(ROOT / "scripts/train_gs.py"), str(ds), "--name", name, "--geo", "--iters",
                   str(iters), "--max-gaussians", str(cap), "--", f"strategy.perturb.noise_lr={a.noise_lr}"]
            print("[tiles]", " ".join(cmd), flush=True)
            if subprocess.run(cmd).returncode == 0:
                break
            # a 10 M run sits near the 24 GB limit and can run out of GPU memory on a heavy view: drop the failed
            # run folder (its intermediate ckpts are ~7 GB each) and train again with fewer Gaussians
            for d in set((RUNS / name).glob("*")) - before:
                shutil.rmtree(d, ignore_errors=True)
            if attempt == a.retries:
                raise SystemExit(f"{t['id']}: training failed {a.retries + 1} times")
            cap = int(cap * 0.8)
            print(f"[tiles] {t['id']}: training failed; retry with --max-gaussians {cap}", flush=True)
        for d in run_dirs(name)[-1].parent.glob("ours_*"):        # intermediate checkpoints: ~7 GB each
            for ck in d.glob("ckpt_*.pt"):
                ck.unlink()
        print(f"[tiles] {t['id']}: done in {(time.time() - t0) / 3600:.2f} h", flush=True)


# ------------------------------------------------------------------ merge

def merge(a):
    import torch
    sys.path.insert(0, str(ROOT / "scripts"))
    from export_gs_aerial import in_rect
    out = Path(a.tiles)
    T = json.loads((out / "tiles.json").read_text())
    merged, keys, summary = None, None, {}
    for t in T["tiles"]:
        ck = run_dirs(f"{T['site']}_{t['id']}")
        if not ck:
            raise SystemExit(f"{t['id']}: no ckpt_last.pt under {RUNS / (T['site'] + '_' + t['id'])}")
        c = torch.load(ck[-1], map_location="cpu", weights_only=False)
        c.pop("optimizer", None)
        core = json.loads(Path(t["config"]).read_text())["tile"]["core"]
        p = c["positions"].detach().numpy()
        keep = in_rect(p, core) & (p[:, 2] >= a.z_band[0]) & (p[:, 2] <= a.z_band[1])
        N = len(p)
        kt = torch.from_numpy(keep)
        part = {k: v.detach()[kt].clone() for k, v in c.items() if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == N}
        summary[t["id"]] = dict(ckpt=str(ck[-1]), n=int(N), kept=int(keep.sum()))
        print(f"[tiles] {t['id']}: {int(keep.sum())} of {N} Gaussians in the core", flush=True)
        if merged is None:
            merged, keys = c, sorted(part)
            for k in keys:
                merged[k] = [part[k]]
        else:
            if sorted(part) != keys:
                raise SystemExit(f"{t['id']}: checkpoint tensors {sorted(part)} differ from {keys}")
            for k in keys:
                merged[k].append(part[k])
            merged["scene_extent"] = max(float(merged["scene_extent"]), float(c["scene_extent"]))
        del c
    for k in keys:
        merged[k] = torch.nn.Parameter(torch.cat(merged[k]), requires_grad=True)
    n = len(merged["positions"])
    dst = Path(a.out) if a.out else RUNS / f"{T['site']}_merged"
    dst.mkdir(parents=True, exist_ok=True)
    torch.save(merged, dst / "ckpt_merged.pt")
    (dst / "merge.json").write_text(json.dumps(dict(tiles=summary, n=n, z_band=a.z_band), indent=2))
    print(f"[tiles] merged {n / 1e6:.2f} M Gaussians -> {dst / 'ckpt_merged.pt'}", flush=True)
    if a.export:
        site_cfg = T["config"]
        for kind, extra in (("crop", []), ("hybrid", ["--twin", T["site"]])):
            cmd = [sys.executable, str(ROOT / "scripts/gs_strip_ground.py"), str(dst / "ckpt_merged.pt"), "--crop",
                   site_cfg, *extra, "--out", str(dst / f"export_{kind}_nurec.usdz")]
            print("[tiles]", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("--config", required=True)
    s.add_argument("--grid", type=int, nargs=2, default=[2, 2])
    s.add_argument("--overlap", type=float, default=50.0, help="training rectangle beyond the core (m)")
    s.add_argument("--chunk", nargs="+", required=True)
    s.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("tiles")
    r.add_argument("--only", nargs="*", default=None, help="tile ids (default: all)")
    r.add_argument("--force", action="store_true")
    r.add_argument("--margin", type=float, default=20.0, help="initial points beyond the training rectangle (m)")
    r.add_argument("--voxel", type=float, default=0.5)
    r.add_argument("--visits", type=float, default=110.0, help="iterations per photo (education: 90 k / 821)")
    r.add_argument("--min-iters", type=int, default=60000)
    r.add_argument("--max-iters", type=int, default=120000)
    r.add_argument("--max-gaussians", type=int, default=10_000_000)
    r.add_argument("--noise-lr", type=float, default=5000.0, help="MCMC perturbation (gaussian_splatting.md, education)")
    r.add_argument("--retries", type=int, default=2, help="retrain a failed tile (GPU OOM) with 0.8x the Gaussian cap")
    m = sub.add_parser("merge")
    m.add_argument("tiles")
    m.add_argument("--out", default=None, help="default data/gs/runs/<site>_merged")
    m.add_argument("--z-band", type=float, nargs=2, default=[-30.0, 120.0])
    m.add_argument("--no-export", dest="export", action="store_false")
    a = ap.parse_args()
    {"split": split, "run": run, "merge": merge}[a.cmd](a)


if __name__ == "__main__":
    main()
