"""Geometric priors for Gaussian splatting from the EE2023 photogrammetry (used by scripts/gs_geo_train.py).

The EE2023 point cloud is Metashape multi-view stereo from the same photos, not an independent sensor: what it adds to
the splats is MVS's "one opaque surface per ray" assumption, which photometric splatting lacks (on near-nadir photos
the splats otherwise spread a surface over several depths along the rays, e.g. ground sunk metres below the terrain).
So the priors are weak, confidence weighted, and off where MVS is unreliable:

    depth  per training photo, the Metashape depth map resampled to the (distorted) training image grid as distance
           along the pixel ray, with a confidence from multi-view consistency (how many neighbouring depth maps agree)
    dem    bare-earth height grid of the site twin (nothing can lie below it)

Files (next to the COLMAP dataset):  <data>/priors_<f>/<photo>.npz (dist float16 m, conf uint8 0..255),
<data>/dem.npz (h, res, x0, y0, offset).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def undistort(xd, yd, s, iters=10):
    """Metashape image model inverse: distorted normalised coords -> pinhole normalised coords (fixed point)."""
    x, y = xd.copy(), yd.copy()
    for _ in range(iters):
        r2 = x * x + y * y
        rad = 1 + r2 * (s["k1"] + r2 * (s["k2"] + r2 * s["k3"]))
        dx = s["p1"] * (r2 + 2 * x * x) + 2 * s["p2"] * x * y
        dy = s["p2"] * (r2 + 2 * y * y) + 2 * s["p1"] * x * y
        x, y = (xd - dx) / rad, (yd - dy) / rad
    return x, y


def _sample(d, u, v):
    """Nearest sample of depth map d at continuous pixel coords (pixel centre at +0.5); 0 outside."""
    iu, iv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    ok = (iu >= 0) & (iv >= 0) & (iu < d.shape[1]) & (iv < d.shape[0])
    out = np.zeros(u.shape, np.float32)
    out[ok] = d[iv[ok], iu[ok]]
    return out


def consistency(chunk, k, depth_k, cal_k, cache, n_nbr=8, rel_tol=0.01):
    """Number of the n_nbr nearest cameras whose depth map agrees (|z - z_map| < rel_tol z) with each pixel of k."""
    w, h, f, cx, cy = cal_k
    vv, uu = np.nonzero(depth_k > 0)
    z = depth_k[vv, uu].astype(np.float64)
    Xc = np.stack([(uu + 0.5 - (w / 2 + cx)) / f * z, (vv + 0.5 - (h / 2 + cy)) / f * z, z], -1)
    P = Xc @ chunk.R[k].T + chunk.C[k]
    dist = np.linalg.norm(chunk.C - chunk.C[k], axis=1)
    dist[k] = np.inf
    count = np.zeros(len(z), np.uint8)
    used = 0
    for j in np.argsort(dist):
        if used >= n_nbr or not np.isfinite(dist[j]):
            break
        if j not in cache:
            cache[j] = chunk.depth(int(j))
        dj, calj = cache[j]
        if dj is None:
            continue
        used += 1
        wj, hj, fj, cxj, cyj = calj
        Q = (P - chunk.C[j]) @ chunk.R[j]
        front = Q[:, 2] > 1.0
        uj = np.where(front, fj * Q[:, 0] / np.maximum(Q[:, 2], 1e-6) + wj / 2 + cxj, -1)
        vj = np.where(front, fj * Q[:, 1] / np.maximum(Q[:, 2], 1e-6) + hj / 2 + cyj, -1)
        zj = _sample(dj, uj, vj)
        count += ((zj > 0) & (np.abs(zj - Q[:, 2]) < rel_tol * Q[:, 2])).astype(np.uint8)
    conf = np.zeros(depth_k.shape, np.uint8)
    conf[vv, uu] = count
    return conf, used


def depth_prior(chunk, k, factor, depth_k, cal_k, conf_k):
    """Depth map of camera k (undistorted pinhole, 1/8 res) -> ray distance + confidence on the training grid of the
    distorted photo reduced by factor (pixel centres at +0.5, as COLMAP / 3DGRUT)."""
    s = chunk.cam(k)
    W, H = s["w"] // factor, s["h"] // factor
    u, v = np.meshgrid((np.arange(W) + 0.5) * factor, (np.arange(H) + 0.5) * factor)
    xd = (u - (s["w"] / 2 + s["cx"])) / s["f"]
    yd = (v - (s["h"] / 2 + s["cy"])) / s["f"]
    x, y = undistort(xd, yd, s)
    w, h, f, cx, cy = cal_k
    z = _sample(depth_k, f * x + w / 2 + cx, f * y + h / 2 + cy)
    c = _sample(conf_k.astype(np.float32), f * x + w / 2 + cx, f * y + h / 2 + cy)
    dist = z * np.sqrt(1 + x * x + y * y)
    # 2 agreeing neighbours = fully confident (the nearest cameras include other flight lines facing the other way, so
    # a pixel is rarely seen by more than a few of them; the agreement itself is ~0.05 % of the depth on blue_wall)
    conf = np.clip(np.round(c / 2.0 * 255), 0, 255).astype(np.uint8)
    conf[z <= 0] = 0
    return dist.astype(np.float16), conf


def write_depth_priors(chunk, names, out, factor, n_nbr=8, rel_tol=0.01, verbose=True):
    """priors_<factor>/<name>.npz for every photo name of the dataset (chunk labels + .JPG)."""
    d = Path(out) / f"priors_{factor}"
    d.mkdir(parents=True, exist_ok=True)
    index = {f"{lab}.JPG": k for k, lab in enumerate(chunk.labels)}
    cache, stats = {}, []
    for n, name in enumerate(names):
        k = index[name]
        if k not in cache:
            cache[k] = chunk.depth(int(k))
        dk, cal = cache[k]
        if dk is None:
            continue
        conf_k, _ = consistency(chunk, k, dk, cal, cache, n_nbr, rel_tol)
        dist, conf = depth_prior(chunk, k, factor, dk, cal, conf_k)
        np.savez_compressed(d / f"{Path(name).stem}.npz", dist=dist, conf=conf)
        stats.append(((dist > 0).mean(), (conf == 255).mean()))
        if len(cache) > 300:                     # keep memory bounded (depth maps are 1/8 res, ~1.2 MB each)
            for key in list(cache)[:100]:
                cache.pop(key)
        if verbose and n % 20 == 0:
            print(f"[priors] {n}/{len(names)} {name}: valid {stats[-1][0]*100:.0f} %, confident {stats[-1][1]*100:.0f} %",
                  flush=True)
    s = np.array(stats)
    if verbose and len(s):
        print(f"[priors] {len(s)} depth priors -> {d} (valid {s[:, 0].mean()*100:.0f} %, confident "
              f"{s[:, 1].mean()*100:.0f} % of the pixels)", flush=True)
    return d


def write_dem(out, h, res, offset=0.0, x0=0.0, y0=0.0):
    """Bare-earth height grid h[iy, ix] (cell (ix, iy) at x0 + ix res, y0 + iy res, site frame) minus offset."""
    np.savez(Path(out) / "dem.npz", h=(h - offset).astype(np.float32), res=res, x0=x0, y0=y0, offset=offset)
