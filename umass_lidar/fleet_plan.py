"""Fleet route planning without the simulator (no isaacgym import), shared by scripts/plan_fleet.py and
scripts/run_fleet.py.

A plan is one JSON file (plan.json):

    {"format": "fleet_plan/1", "twin": "<config name>", "config": "configs/<name>.json", "variant": "full",
     "frame": "local metres (x east, y north) from the twin origin", "origin_utm": [E, N, h],
     "params": {"max_slope": 15.0, "agl": 5.0, "clearance": 2.0},
     "robots": [{"name": "ugv1", "type": "ugv", "model": "warthog",
                 "waypoints": [[x, y], ...],      # as given (clicked / scripted), first = start
                 "snapped":   [[x, y], ...],      # UGV: waypoints moved onto drivable ground
                 "path":      [[x, y], ...],      # UGV: A* ground path;  UAV: [[x, y, z], ...] flight polyline
                 "ends":      [i, ...],           # path index of every waypoint after the start
                 "alts":      [z, ...],           # UAV only: altitude of every leg
                 "route_len": metres}, ...]}

The older routes.json (robots + waypoints only) is the same file without the planned fields; run_fleet.py
plans those on load.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import nav, uav as U
from .sim_assets import FLEET_COLORS, ROOT, load_terrain_data, resolve_twin, robot_config

FORMAT = "fleet_plan/1"
FRAME = "local metres (x east, y north) from the twin origin"
UGV_DEFAULT, UAV_DEFAULT = "warthog", "starling"
DEFAULT_PARAMS = dict(max_slope=15.0, agl=5.0, clearance=2.0)


# ---------------------------------------------------------------- world

def load_world(config=None, variant="full", need_dsm=True):
    """Everything planning needs about a twin: dict(h, sem, res, origin, size_xy, twin, dsm, edits, meta, cfg,
    config, variant, base_png)."""
    twin, cfg = resolve_twin(config, variant)
    gprefix = twin.parent / "ground"
    meta, h = load_terrain_data(gprefix)
    sem = np.load(str(gprefix) + "_semantic.npy")
    res = meta["mesh_res"]
    world = dict(h=h, sem=sem, res=res, origin=np.array(meta["origin"]), size_xy=np.array(meta["size_xy"], float),
                 twin=twin, dsm=None, edits=nav.load_drivable_edits(twin.parent), meta=meta, cfg=cfg,
                 config=str(config or ROOT / "configs/blue_wall.json"), variant=variant,
                 base_png=twin.parent / "map_base.png")
    if need_dsm:
        world["dsm"] = U.surface_model(h, U.structure_top(twin, h.shape, res), res)
    return world


def fleet_spec(n_ugv, n_uav, ugv_model=UGV_DEFAULT, uav_model=UAV_DEFAULT):
    return [dict(name=f"ugv{i + 1}", type="ugv", model=ugv_model) for i in range(n_ugv)] + \
           [dict(name=f"uav{i + 1}", type="uav", model=uav_model) for i in range(n_uav)]


def colors_of(spec):
    return {r["name"]: FLEET_COLORS[i % len(FLEET_COLORS)] for i, r in enumerate(spec)}


# ---------------------------------------------------------------- planners

def plan_ground(h, res, sem, pts, rcfg, max_slope, rng, min_len=40.0, edits=None):
    """A* ground route through pts (first = start) -> (path (N, 2), snapped waypoints, path index of every
    waypoint after the start). pts None = a random route of at least min_len. edits: manual drivable-area
    corrections (nav.load_drivable_edits)."""
    trav = dict(max_slope_deg=max_slope, robot_radius=rcfg["track"] * 0.5 + 0.35, blocked=sem != 0, edits=edits)
    if pts is None:
        path = nav.sample_route(h, res, rng, min_len=min_len, **trav)
        return path, [tuple(path[0]), tuple(path[-1])], [len(path) - 1]
    snap = nav.snap_points(h, res, pts, clearance=1.0, **trav)
    for p, (q, d) in zip(pts, snap):
        if d > 0:
            print(f"[plan] waypoint {np.round(p, 1)} snapped {d:.1f} m to drivable {np.round(q, 1)}")
    wps = [q for q, _ in snap]
    legs, ends = [], []
    for a, b in zip(wps[:-1], wps[1:]):
        leg = nav.plan_path(h, res, a, b, **trav)
        if leg is None:
            raise ValueError(f"no drivable path {np.round(a, 1)} -> {np.round(b, 1)}")
        legs.append(leg if not legs else leg[1:])
        ends.append(sum(len(l) for l in legs) - 1)
    return np.concatenate(legs), wps, ends


def plan_robot(r, pts, world, params=None):
    """Plan one robot (r = dict(name, type, model)) through pts. Returns the plan.json robot entry
    (numpy arrays for path); raises ValueError / KeyError when it cannot be planned."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    h, res, size = world["h"], world["res"], world["size_xy"]
    pts = [tuple(map(float, q[:2])) for q in pts]
    if len(pts) < 2:
        raise ValueError("a route needs a start and at least one waypoint")
    for q in pts:
        if not (0 <= q[0] < size[0] and 0 <= q[1] < size[1]):
            raise ValueError(f"waypoint {np.round(q, 1)} is outside the twin")
    entry = dict(name=r["name"], type=r["type"], model=r["model"], waypoints=[list(q) for q in pts])
    if r["type"] == "ugv":
        path, wps, ends = plan_ground(h, res, world["sem"], pts, robot_config(r["model"]), p["max_slope"],
                                      np.random.default_rng(0), edits=world["edits"])
        entry.update(snapped=[list(map(float, q)) for q in wps], path=np.asarray(path, float), ends=list(map(int, ends)))
    else:
        if r["model"] not in U.MODELS:
            raise KeyError(f"UAV model '{r['model']}' unknown (available: {sorted(U.MODELS)})")
        if world["dsm"] is None:
            raise ValueError("load_world(need_dsm=True) is needed to plan UAVs")
        path, ends, alts = U.plan_flight(h, world["dsm"], res, pts, p["agl"], p["clearance"])
        path[0, 2] += 0.12                                    # body centre resting on the ground
        entry.update(path=np.asarray(path, float), ends=list(map(int, ends)), alts=[float(z) for z in alts])
    entry["route_len"] = float(np.linalg.norm(np.diff(entry["path"], axis=0), axis=1).sum())
    return entry


def plan_fleet(spec, pts_of, world, params=None):
    """Plan every robot of spec ({name: waypoints}). Returns the list of plan.json robot entries."""
    out = []
    for r in spec:
        try:
            e = plan_robot(r, pts_of[r["name"]], world, params)
        except (ValueError, KeyError) as err:
            raise ValueError(failure_message(r, pts_of[r["name"]], err)) from err
        print(f"[plan] {r['name']}: {len(e['waypoints'])} waypoints, {e['route_len']:.1f} m", flush=True)
        out.append(e)
    return out


def failure_message(r, pts, err):
    """Readable reason why plan_robot failed (which click it was, for the waypoint window)."""
    msg = str(err)
    m = re.search(r"point \(([-\d.]+), ([-\d.]+)\) is", msg)
    if m and r["type"] == "ugv":                               # snap failure: say which click it was
        k = int(np.argmin([np.hypot(p[0] - float(m.group(1)), p[1] - float(m.group(2))) for p in pts]))
        what = "the start" if k == 0 else f"waypoint {k}"
        msg = f"{what} is not on drivable ground" if k == 0 else f"{what} cannot be reached from the start (red / orange area)"
    return f"{r['name']}: {msg}"


def selector(world, max_slope):
    """selectable(robot, start) for waypoint_ui.pick_routes: cells a UGV can be sent to (drivable, and once
    its start is placed, connected to that start); None (everywhere) for UAVs."""
    reach = {}
    h, res, sem = world["h"], world["res"], world["sem"]

    def selectable(r, start):
        if r["type"] != "ugv":
            return None
        if r["model"] not in reach:
            rc = robot_config(r["model"])
            coarse, cres = nav.coarse_mask(h, res, 0.5, max_slope_deg=max_slope, robot_radius=rc["track"] * 0.5 + 0.35,
                                           blocked=sem != 0, edits=world["edits"])
            lab, _ = ndimage.label(coarse, structure=np.ones((3, 3)))
            near = ndimage.distance_transform_edt(~coarse, return_distances=False, return_indices=True)
            reach[r["model"]] = (coarse, cres, lab, near)
        coarse, cres, lab, near = reach[r["model"]]
        if start is None:
            return coarse, None
        i = int(np.clip(start[1] / cres, 0, coarse.shape[0] - 1)); j = int(np.clip(start[0] / cres, 0, coarse.shape[1] - 1))
        return coarse, lab == lab[near[0][i, j], near[1][i, j]]  # region of the drivable cell nearest to the start
    return selectable


def pick_and_plan(spec, world, params=None, initial=None):
    """Waypoint window (umass_lidar/waypoint_ui.py); every robot is planned when its route is confirmed.
    Returns the plan.json robot entries, or None if the window was closed."""
    from .waypoint_ui import pick_routes
    p = {**DEFAULT_PARAMS, **(params or {})}
    done = {}

    def validate(r, pts):
        try:
            done[r["name"]] = plan_robot(r, pts, world, p)
        except (ValueError, KeyError) as e:
            return False, failure_message(r, pts, e), None
        e = done[r["name"]]
        print(f"[plan] {r['name']}: {len(pts)} waypoints, {e['route_len']:.1f} m", flush=True)
        return True, "", np.asarray(e["path"])[:, :2]

    print("[plan] click the waypoints of each robot in the window, Enter = next robot", flush=True)
    pts_of = pick_routes(world["base_png"], world["size_xy"], spec, colors_of(spec), validate=validate,
                         selectable=selector(world, p["max_slope"]))
    if pts_of is None:
        return None
    return [done[r["name"]] for r in spec]


def start_warnings(entries, min_gap=2.0):
    starts = [np.asarray(e["path"][0][:2], float) for e in entries]
    for i in range(len(entries)):
        for j in range(i):
            d = float(np.linalg.norm(starts[i] - starts[j]))
            if d < min_gap:
                print(f"[plan] WARNING: {entries[i]['name']} and {entries[j]['name']} start {d:.1f} m apart")


# ---------------------------------------------------------------- files

def _jsonable(e):
    return {k: (np.round(np.asarray(v, float), 4).tolist() if k == "path" else v) for k, v in e.items()}


def save_plan(path, entries, world, params=None, note=None):
    """Write plan.json (+ plan.png next to it). Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        config = str(Path(world["config"]).resolve().relative_to(ROOT))
    except ValueError:
        config = str(world["config"])
    doc = dict(format=FORMAT, twin=world["cfg"]["name"], config=config, variant=world["variant"], frame=FRAME,
               origin_utm=list(map(float, world["meta"]["origin"])), crs=world["cfg"].get("crs"),
               params={**DEFAULT_PARAMS, **(params or {})}, created=time.strftime("%Y-%m-%d %H:%M:%S"),
               **(dict(note=note) if note else {}), robots=[_jsonable(e) for e in entries])
    path.write_text(json.dumps(doc, indent=1))
    draw_map(world["base_png"], world["size_xy"], entries, colors_of(entries), path.with_suffix(".png"))
    return path


def load_plan(path):
    """plan.json (or an older routes.json). Paths come back as numpy arrays; robots without "path" are
    waypoint-only and still have to be planned (plan_robot)."""
    doc = json.loads(Path(path).read_text())
    for e in doc["robots"]:
        if "path" in e:
            e["path"] = np.asarray(e["path"], float)
    return doc


def check_plan(doc, world):
    """Raise if a saved plan does not belong to this twin."""
    if doc.get("twin") not in (None, world["cfg"]["name"]):
        raise ValueError(f"plan is for twin '{doc['twin']}', not '{world['cfg']['name']}' (use --config of that twin)")
    o = doc.get("origin_utm")
    if o is not None and np.abs(np.asarray(o[:2]) - world["origin"][:2]).max() > 0.01:
        raise ValueError("plan origin_utm differs from the twin origin (the twin was rebuilt on another region?)")
    size = world["size_xy"]
    for e in doc["robots"]:
        if "path" in e:
            P = e["path"]
            if (P[:, 0].min() < 0) or (P[:, 1].min() < 0) or (P[:, 0].max() >= size[0]) or (P[:, 1].max() >= size[1]):
                raise ValueError(f"{e['name']}: saved path leaves the twin")


def draw_map(base_png, size_xy, robots, colors, out, key="path", px_per_m=None):
    """Routes or travelled paths on the twin's map, one colour per robot. robots: plan entries (dicts,
    key "path", waypoints "waypoints") or run_fleet robots (attributes, e.g. key="plan_xyz" / "traj", .wps)."""
    import cv2
    img = cv2.imread(str(base_png))
    s = img.shape[1] / size_xy[0] if px_per_m is None else px_per_m
    H = img.shape[0]
    px = lambda P: np.column_stack([np.asarray(P)[:, 0] * s, H - np.asarray(P)[:, 1] * s]).astype(np.int32)   # noqa: E731
    th = max(2, int(round(img.shape[1] / 700)))
    for r in robots:
        get = (lambda k: r[k]) if isinstance(r, dict) else (lambda k: getattr(r, k))
        name = get("name")
        P = np.asarray(get(key))
        if len(P) < 2:
            continue
        wps = (r.get("snapped") or r["waypoints"]) if isinstance(r, dict) else r.wps
        bgr = tuple(int(255 * c) for c in colors[name][::-1])
        cv2.polylines(img, [px(P)], False, (0, 0, 0), th + 3, cv2.LINE_AA)
        cv2.polylines(img, [px(P)], False, bgr, th, cv2.LINE_AA)
        for j, w in enumerate(wps):
            u = tuple(int(v) for v in px([w])[0])
            cv2.circle(img, u, th * 3, bgr, -1, cv2.LINE_AA); cv2.circle(img, u, th * 3, (0, 0, 0), 2, cv2.LINE_AA)
            if j == 0:
                for col, t_ in (((0, 0, 0), th + 3), ((255, 255, 255), max(1, th - 1))):
                    cv2.putText(img, name, (u[0] + th * 4, u[1] + th * 2), 0, 0.3 * th, col, t_, cv2.LINE_AA)
    cv2.imwrite(str(out), img)
