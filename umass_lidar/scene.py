"""What a simulator backend loads for a twin: the collision meshes (ground + 3D structures, after the drivable-area
corrections) and where the visual tiles are. Backend neutral (numpy / scipy / trimesh only, no simulator import);
umass_lidar/sim.py (Isaac Gym) adds these meshes to its sim, an Isaac Sim backend writes them into its USD stage.

    for name, V, F in collision_meshes(twin_dir, meta, "voxel"):
        ...  # static triangle mesh, friction 1, restitution 0
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .mesh import load_glb_zup

COLLISION_FILES = {"mesh": "structure_collision.npz", "voxel": "structure_collision_voxel.npz"}


def flatten_cleared(V, twin_root, meta):
    """Lower the collision ground to the bare ground where the drivable-area edits say "this is ground"
    (ignored obstacle speckles, allow polygons; see nav.load_drivable_edits), so the 0.6 m obstacle
    stubs there do not stop a robot the planner sends through. Structure collision is not touched."""
    from . import nav
    gf, sf = twin_root / "ground_ground.npy", twin_root / "ground_semantic.npy"
    if not (gf.exists() and sf.exists()):
        return V
    g, sem = np.load(gf), np.load(sf)
    res = meta["mesh_res"]
    clear = nav.cleared_mask(sem.shape, res, sem != 0, nav.load_drivable_edits(twin_root)) & ((sem == 1) | (sem == 2))
    if not clear.any():
        return V
    ix = np.clip((V[:, 0] / res).astype(np.int64), 0, sem.shape[1] - 1)
    iy = np.clip((V[:, 1] / res).astype(np.int64), 0, sem.shape[0] - 1)
    hit = clear[iy, ix]
    V = V.copy()
    V[hit, 2] = g[iy[hit], ix[hit]]
    print(f"[twin] collision ground flattened on {hit.sum() * res * res:.0f} m2 (drivable-area edits)")
    return V


def drop_outside_ground(V, F, twin_root, meta, margin_m=2.0):
    """Ground collision faces over the no-data area outside the site (no-data connected to the map border),
    farther than margin_m from any data. Nothing can be planned there, and the Isaac Gym viewer crashes
    (segfault in draw_viewer) once all collision meshes together exceed about 21.5 M triangles, which
    the full 0.25 m ground grid plus the voxel structure collision does on a large site."""
    from scipy import ndimage
    sf = twin_root / "ground_semantic.npy"
    if not sf.exists():
        return F
    sem = np.load(sf)
    res = meta["mesh_res"]
    lab, _ = ndimage.label(sem == 3)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    outside = np.isin(lab, edge[edge > 0])
    outside = ndimage.binary_erosion(outside, iterations=max(1, int(round(margin_m / res))), border_value=1)
    c = np.asarray(V)[F].mean(1)
    ix = np.clip((c[:, 0] / res).astype(np.int64), 0, sem.shape[1] - 1)
    iy = np.clip((c[:, 1] / res).astype(np.int64), 0, sem.shape[0] - 1)
    drop = outside[iy, ix]
    if drop.any():
        print(f"[twin] ground collision: {drop.sum()} of {len(F)} faces outside the site (no data) removed")
    return F[~drop]


def drop_low_clutter(V, F, twin_root, meta, below_m=2.0, keep_margin_m=0.5):
    """Structure collision faces lower than below_m above the bare ground, over cells that the planner treats
    as ground (semantic ground, or speckles ignored by the drivable-area edits) and farther than keep_margin_m
    from any obstacle it still avoids. In LiDAR twins these are fragments meshed from a few low-branch or noise
    returns: too sparse to be an obstacle in the semantic grid, but they stop a robot on open paving.
    Only done while the speckle filter is on (nav.load_drivable_edits). Walls, cars, large trunks (still obstacles
    in the planner) and everything above below_m keep their collision; a pole as small as a speckle does not."""
    from scipy import ndimage

    from . import nav
    gf, sf = twin_root / "ground_ground.npy", twin_root / "ground_semantic.npy"
    edits = nav.load_drivable_edits(twin_root)
    if not (gf.exists() and sf.exists()) or not edits[0]["max_m2"]:
        return F
    g, sem = np.load(gf), np.load(sf)
    res = meta["mesh_res"]
    # allow polygons are not counted as ground here: a wall inside one keeps its 3D collision
    avoid = (sem != 0) & ~nav.speckle_mask(sem != 0, res, edits[0]["max_m2"])
    avoid = ndimage.binary_dilation(avoid, iterations=max(1, int(round(keep_margin_m / res))))
    c = V[F].mean(1)
    ix = np.clip((c[:, 0] / res).astype(np.int64), 0, sem.shape[1] - 1)
    iy = np.clip((c[:, 1] / res).astype(np.int64), 0, sem.shape[0] - 1)
    drop = ~avoid[iy, ix] & (c[:, 2] - g[iy, ix] < below_m)
    if drop.any():
        print(f"[twin] structure collision: {drop.sum()} low clutter faces over drivable ground removed "
              f"(speckle filter on; drivable_edits.json speckle_m2 = 0 keeps them)")
    return F[~drop]


def structure_mode(structure_collision, collision=True):
    """'mesh' / 'voxel' / 'none' from the --collision value (True / False / None accepted as mesh / none)."""
    if not collision:
        return "none"
    return {True: "mesh", False: "none", None: "none"}.get(structure_collision, structure_collision)


def collision_meshes(twin_dir, meta, structure_collision="mesh"):
    """[(name, V float64 Nx3, F int Mx3)] of the twin's static collision in local metres, z up:
    "ground" (the 2.5D ground mesh with its 0.6 m obstacle stubs, drivable-area edits applied, no-data border
    removed) and, unless structure_collision is "none", "structure" (scripts/build_collision.py output:
    "mesh" = <variant>/structure_collision.npz, "voxel" = structure_collision_voxel.npz, low clutter removed)."""
    twin_dir = Path(twin_dir)
    mesh = load_glb_zup(twin_dir.parent / "ground.glb")
    V = flatten_cleared(np.asarray(mesh.vertices, np.float64), twin_dir.parent, meta)
    out = [("ground", V, drop_outside_ground(V, np.asarray(mesh.faces), twin_dir.parent, meta))]
    mode = structure_mode(structure_collision)
    if mode != "none":
        sc = twin_dir / COLLISION_FILES[mode]
        if sc.exists():
            d = np.load(sc)
            F = drop_low_clutter(d["V"], d["F"], twin_dir.parent, meta)
            out.append(("structure", d["V"], F))
            print(f"[twin] structure collision ({mode}): {len(F)} faces")
        else:
            flag = " --mode voxel" if mode == "voxel" else ""
            print(f"[twin] no {sc.name}; structures are visual-only "
                  f"(run scripts/build_collision.py{flag} in the processing env)")
    return out
