"""Replay of externally planned UAV / UGV missions (no simulator import), used by scripts/replay_trajectories.py
(Isaac Gym) and the Isaac Sim replay: mission loading, alignment, tracks, robot poses, chase-camera placement and
the top-view drawing.

Input (one mission = two files from the multi-robot planner):
    <name>_poses.csv   robot, t, x, y, z, yaw, state      10 Hz, planner map frame with y flipped (x' = x,
                                                          y' = -y), "metres" that are planner units, not metres
    <name>_plan.json   meta (map, depot, altitudes), road_nodes, tasks (pos, appear), events, robots (steps)

The planner map is a rotated crop of the twin, so the poses go through a similarity transform
(configs/traj_align/<map>.json: local_xy = scale * R(rot) @ [x, y] + offset) into the twin's local metres.
Altitudes are not scaled: a UAV "flying" sample (planner z = 30) flies at max(ground + agl, DSM + clearance),
a planner z of 0.5 (UAV on the UGV, recharging) sits on the deck of the UGV the plan names, z = 0 sits on the ground.
The planner switches altitude in one sample, so landings and take-offs are made vertical (see build_tracks), and it
lets UGVs share a road or a spot, so they are kept apart (see deconflict_ugvs).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from .rig import quat_rpy
from .sim_assets import ROOT

RATE_HZ = 10.0
UGV_DECK_M = 0.343          # Warthog: top of chassis.stl (0.318) + base_link -> chassis_link (0.025)


# ---------------------------------------------------------------- mission

def mission_files(path):
    """'<dir>/<name>_poses.csv', '<dir>/<name>_plan.json' or '<dir>/<name>' -> (poses csv, plan json or None)."""
    p = Path(path)
    stem = p.name
    for suf in ("_poses.csv", "_plan.json"):
        if stem.endswith(suf):
            stem = stem[:-len(suf)]
    poses, plan = p.parent / f"{stem}_poses.csv", p.parent / f"{stem}_plan.json"
    if not poses.exists():
        raise FileNotFoundError(f"{poses} not found")
    return poses, (plan if plan.exists() else None)


def load_mission(path):
    """-> dict(name, meta, tasks, nodes, steps, robots={name: dict(type, t, xy, z, yaw, state)})."""
    poses, plan_path = mission_files(path)
    rows = {}
    with open(poses, newline="") as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["robot"], []).append(r)
    robots = {}
    for name, rs in sorted(rows.items(), key=lambda kv: (kv[0][:3] != "ugv", kv[0])):      # UGVs first
        robots[name] = dict(type="uav" if name.startswith("uav") else "ugv",
                            t=np.array([float(r["t"]) for r in rs]),
                            xy=np.array([[float(r["x"]), float(r["y"])] for r in rs]),
                            z=np.array([float(r["z"]) for r in rs]),
                            yaw=np.array([float(r["yaw"]) for r in rs]),
                            state=np.array([r["state"] for r in rs]))
    plan = json.loads(plan_path.read_text()) if plan_path else {}
    meta = plan.get("meta", {})
    name = poses.name[:-len("_poses.csv")]
    if "map" not in meta:
        meta["map"] = name.split("_")[0]
    visits, recharges = [], []                       # (task id, time it was served); UAV -> UGV recharges
    used = {"0"} if "0" in plan.get("road_nodes", {}) else set()    # depot + every node a step goes to
    for r in plan.get("robots", []):
        for s in r.get("steps", []):
            if s.get("node") is not None:
                used.add(str(s["node"]))
            if s.get("kind") == "visit" and "task" in s:
                visits.append((s["task"], float(s["arrive"])))
            elif s.get("kind") == "recharge" and s.get("ugv") is not None:
                recharges.append(dict(robot=r["robot"], ugv=f"ugv{s['ugv']}", arrive=float(s["arrive"]),
                                      finish=float(s["finish"])))
    return dict(name=name, poses=str(poses), plan=str(plan_path) if plan_path else None, meta=meta,
                tasks=plan.get("tasks", []), nodes=plan.get("road_nodes", {}), events=plan.get("events", []),
                visits=visits, recharges=recharges, robots=robots, used_nodes=sorted(used, key=int),
                duration=max(float(r["t"][-1]) for r in robots.values()))


# ---------------------------------------------------------------- alignment

class Alignment:
    """planner (x, y') -> twin local metres: scale * R(rot) @ p + offset, then an optional fine adjustment
    (dscale and drot about the centre of the planner square, then a shift dx, dy in metres)."""

    def __init__(self, scale, rot_deg, offset, dx=0.0, dy=0.0, drot_deg=0.0, dscale=1.0, source=None):
        self.scale, self.rot, self.offset = float(scale), float(rot_deg), np.asarray(offset, float)
        self.dx, self.dy, self.drot, self.dscale, self.source = dx, dy, drot_deg, dscale, source
        self.center = self._base(np.array([[5000.0, -5000.0]]))[0]

    @classmethod
    def load(cls, path, **adjust):
        d = json.loads(Path(path).read_text())
        return cls(d["scale"], d["rot_deg"], d["offset"], source=str(path), **adjust)

    @staticmethod
    def _R(deg):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        return np.array([[c, -s], [s, c]])

    def _base(self, P):
        return self.scale * np.asarray(P, float) @ self._R(self.rot).T + self.offset

    def to_local(self, P):
        Q = self._base(P)
        Q = self.dscale * (Q - self.center) @ self._R(self.drot).T + self.center
        return Q + [self.dx, self.dy]

    @property
    def yaw_offset(self):
        """Planner yaw + this = local yaw (rad); a similarity has no mirror."""
        return np.radians(self.rot + self.drot)

    @property
    def m_per_unit(self):
        return self.scale * self.dscale

    def as_dict(self):
        return dict(scale=self.scale, rot_deg=self.rot, offset=self.offset.tolist(), dx=self.dx, dy=self.dy,
                    drot_deg=self.drot, dscale=self.dscale, source=self.source,
                    effective_m_per_unit=self.m_per_unit)


def default_alignment_path(map_name):
    return ROOT / "configs" / "traj_align" / f"{map_name}.json"


# ---------------------------------------------------------------- tracks in the twin

def _grid(g, res, xy):
    r = np.clip((xy[:, 1] / res).astype(np.int64), 0, g.shape[0] - 1)
    c = np.clip((xy[:, 0] / res).astype(np.int64), 0, g.shape[1] - 1)
    return g[r, c]


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def bare_ground(world):
    """Bare-ground height grid of the twin (ground_ground.npy, no 0.6 m obstacle stubs: under tree canopies and next
    to clutter the collision grid h is raised, which would lift a UGV), h where it has no value."""
    from pathlib import Path
    f = Path(world["twin"]).parent / "ground_ground.npy"
    if not f.exists():
        return world["h"]
    g = np.load(f).astype(np.float64)
    return np.where(np.isfinite(g), g, world["h"]) if g.shape == world["h"].shape else world["h"]


def _wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def _at(t, X, tau):
    """Columns of X (sampled at t) at times tau (linear)."""
    X = np.asarray(X, float)
    return np.column_stack([np.interp(tau, t, X[:, k]) for k in range(X.shape[1])]) if X.ndim == 2 \
        else np.interp(tau, t, X)


def _yaw_at(t, yaw, tau):
    return _wrap(np.interp(tau, t, np.unwrap(yaw)))


def _idx(t, tau):
    return np.clip(np.searchsorted(t, tau, side="right") - 1, 0, len(t) - 1)


def _runs(mask):
    """[(start, end)] inclusive index ranges where mask is True."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def deconflict_ugvs(t, ugvs, sem=None, res=0.25, gap=3.0, side=2.5, catch_up=1.5, settle_s=8.0, lag_smooth_s=5.0):
    """The planner treats robots as points, so UGVs share a road or a parking spot. Taken in name order, each UGV is
    kept clear of the ones before it (in place; adds "lag" [s] and "offset" [m] arrays):
      * convoy: while a UGV ahead of it is driving within `gap` m, it follows its own path late (rate 0.5 or 0 instead
        of 1) until the gap is open, and catches up afterwards at up to `catch_up` x its planned speed;
      * parking: where it would still be closer than `side` m to another UGV (both waiting at a node, or passing a
        parked one), it moves sideways (right / left of its heading, 1 or 2 slots, never onto a roof cell), eased in and
        out over `settle_s` s."""
    dt = float(t[1] - t[0])
    done = []
    for name in sorted(ugvs):
        r = ugvs[name]
        X, Y, S = r["xy"], r["yaw"], r["state"]
        n = len(t)
        tau = t.copy()
        if done:
            act = [(d["xy"], d["visible"] & d["moving"]) for d in done]
            tau[0] = t[0]
            for k in range(1, n):
                base = tau[k - 1]
                qs = [P[k] for P, M in act if M[k]]
                rates = ([catch_up] if base < t[k] - 1e-9 else []) + [1.0, 0.5]
                tau[k] = base
                if not qs:
                    tau[k] = min(base + rates[0] * dt, t[k])
                    continue
                pb = np.array([np.interp(base, t, X[:, 0]), np.interp(base, t, X[:, 1])])
                for rr in rates:
                    c = min(base + rr * dt, t[k])
                    p = np.array([np.interp(c, t, X[:, 0]), np.interp(c, t, X[:, 1])])
                    if all(np.hypot(*(p - q)) >= gap or np.hypot(*(p - q)) > np.hypot(*(pb - q)) + 1e-9 for q in qs):
                        tau[k] = c
                        break
            w = max(1, int(round(lag_smooth_s / dt)))
            lag = ndimage.uniform_filter1d(t - tau, 2 * w + 1, mode="nearest")
            tau = np.minimum(np.maximum.accumulate(t - np.maximum(lag, t - tau)), t)
        P, yaw = _at(t, X, tau), _yaw_at(t, Y, tau)
        state = S[_idx(t, tau)]
        vis = state != "absent"
        off = np.zeros(n)
        if done:
            perp = np.column_stack([np.sin(yaw), -np.cos(yaw)])               # right of the heading
            O = np.stack([d["xy"] for d in done])
            OV = np.stack([d["visible"] for d in done])
            cands = np.array([0.0, side, -side, 2 * side, -2 * side])
            ok = np.zeros((len(cands), n), bool)
            for ci, cand in enumerate(cands):
                Q = P + cand * perp
                dmin = np.where(OV, np.linalg.norm(O - Q[None], axis=2), np.inf).min(0)
                ok[ci] = dmin >= side + (1.0 if cand == 0 else 0.0) - 1e-6     # back in lane only with room to spare
                if sem is not None and cand != 0:
                    ok[ci] &= _grid(sem, res, Q) != 2
            target = np.zeros(n)
            cur = 0
            for k in range(n):                              # keep the slot it is in while that slot stays free
                if not ok[cur, k]:
                    free = np.flatnonzero(ok[:, k])
                    cur = int(free[0]) if len(free) else cur
                target[k] = cands[cur]
            a = dt / settle_s
            off[0] = target[0]
            for k in range(1, n):
                off[k] = off[k - 1] + a * (target[k] - off[k - 1])
            P = P + off[:, None] * perp
        v = np.r_[0.0, np.linalg.norm(np.diff(P, axis=0), axis=1) / dt]
        r.update(xy=P, yaw=yaw, state=state, visible=vis, lag=t - tau, offset=off, moving=v > 0.02)
        done.append(r)
    return ugvs


def build_tracks(mission, align, world, agl=30.0, clearance=2.0, ramp_s=30.0, climb_s=15.0,
                 ugv_base=0.0, uav_rest=0.0, deck=UGV_DECK_M, deconflict=True, deck_slot_m=0.3):
    """Per robot, local arrays at the planner's 10 Hz: t, xy, z (base link), yaw, state, visible (+ UGV lag / offset).

    Heights come from world["ground"] (bare ground, see bare_ground()) when present, else the collision height grid h.
    ugv_base / uav_rest: base-link height above the ground of a UGV / UAV resting on it (measured in the sim;
    0 for a map-only preview).
    UGVs: deconflict_ugvs() keeps them apart (convoy lag, parking slots).
    UAVs: planner z >= 5 -> fly at max(ground + agl, dsm + clearance), smoothed over climb_s so it climbs before an
    obstacle; 0 < z < 5 -> recharging on the deck of the UGV the plan names (where that UGV really is), side by side
    when two share it; z = 0 -> on the ground. The planner switches altitude in one sample, so a landing is made
    vertical: the UAV flies the last stretch at 1.5x to arrive ramp_s early, hovers over the UGV and descends for
    ramp_s; a take-off climbs for ramp_s first and flies the first stretch at 1.5x to be back on schedule."""
    h, res, dsm, sem = world.get("ground", world["h"]), world["res"], world.get("dsm"), world.get("sem")
    robots = mission["robots"]
    t = next(iter(robots.values()))["t"]
    assert all(len(r["t"]) == len(t) and np.allclose(r["t"], t) for r in robots.values()), "robots on different clocks"
    n = len(t)
    out = {}
    ugvs = {}
    for name, r in robots.items():
        if r["type"] != "ugv":
            continue
        xy = align.to_local(r["xy"])
        yaw = _wrap(r["yaw"] + align.yaw_offset)
        step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        if (step > 1e-3).any():                          # before it first moves the planner's yaw is a default 0:
            k0 = int(np.argmax(step > 1e-3)) + 1         # face the way it will drive off
            yaw[:k0] = yaw[k0]
        ugvs[name] = dict(xy=xy, yaw=yaw, state=r["state"].copy())
    if deconflict and len(ugvs) > 1:
        deconflict_ugvs(t, ugvs, sem, res)
    for name, u in ugvs.items():
        u.setdefault("lag", np.zeros(n)); u.setdefault("offset", np.zeros(n))
        out[name] = dict(type="ugv", t=t, xy=u["xy"], z=_grid(h, res, u["xy"]) + ugv_base, yaw=u["yaw"],
                         state=u["state"], visible=u["state"] != "absent", lag=u["lag"], offset=u["offset"])

    # ---- UAVs: low runs (on a deck / on the ground), their UGV, landing / take-off windows
    recharges = {}
    for rp in mission.get("recharges", []):
        recharges.setdefault(rp["robot"], []).append(rp)
    plans = {}
    for name, r in robots.items():
        if r["type"] != "uav":
            continue
        vis = r["state"] != "absent"
        fly = (r["z"] >= 5.0) & vis
        low = []
        for s, e in _runs(~fly & vis):
            on_deck = r["z"][s] > 0.01
            ugv = None
            if on_deck:
                cand = [rp for rp in recharges.get(name, []) if rp["arrive"] - 1.0 <= t[s] <= rp["finish"] + 1.0]
                if cand and cand[0]["ugv"] in out:
                    ugv = cand[0]["ugv"]
                elif out:                                    # no plan: the nearest UGV
                    p = align.to_local(r["xy"][s:s + 1])[0]
                    ugv = min(out, key=lambda u: np.linalg.norm(out[u]["xy"][s] - p))
            low.append(dict(s=s, e=e, ugv=ugv))
        plans[name] = dict(fly=fly, low=low, vis=vis)
    # deck slots: UAVs on the same UGV at overlapping times sit apart along its heading
    pad = int(ramp_s * RATE_HZ)
    by_ugv = {}
    for name, pl in plans.items():
        for lr in pl["low"]:
            if lr["ugv"]:
                lr["slot"] = 0.0
                by_ugv.setdefault(lr["ugv"], []).append(lr)
    for lst in by_ugv.values():
        for i, a_ in enumerate(lst):
            for b_ in lst[i + 1:]:
                if a_["s"] - pad <= b_["e"] + pad and b_["s"] - pad <= a_["e"] + pad:
                    a_["slot"], b_["slot"] = deck_slot_m, -deck_slot_m
    for name, r in robots.items():
        if r["type"] != "uav":
            continue
        pl = plans[name]
        fly, low = pl["fly"], pl["low"]
        xy_d = align.to_local(r["xy"])
        yaw_d = _wrap(r["yaw"] + align.yaw_offset)
        # time warp of the horizontal motion: [(t_out, t_data)] knots, identity elsewhere
        segs = _runs(fly)
        knots = [(t[0], t[0]), (t[-1], t[-1])]
        windows = []                                         # (kind, t0, t1, low run)
        for lr in low:
            s, e = lr["s"], lr["e"]
            if s > 0 and fly[s - 1]:                        # landing at t[s]
                fs = next(a for a, b in segs if a <= s - 1 <= b)
                share = 0.5 if any(lr2["e"] < s and lr2["e"] + 1 >= fs for lr2 in low) else 1.0
                L = min(ramp_s, share * (t[s] - t[fs]) / 3.0)
                ta = t[s]
                knots += [(ta - 3 * L, ta - 3 * L), (ta - L, ta), (ta - 1e-6, ta)]
                windows.append(("landing", ta - L, ta, lr))
            if e < n - 1 and fly[e + 1]:                    # take-off at t[e + 1]
                fe = next(b for a, b in segs if a <= e + 1 <= b)
                share = 0.5 if any(lr2["s"] > e and lr2["s"] - 1 <= fe for lr2 in low) else 1.0
                L = min(ramp_s, share * (t[fe] - t[e + 1]) / 3.0)
                td = t[e + 1]
                knots += [(td, td), (td + L, td), (td + 3 * L, td + 3 * L)]
                windows.append(("take-off", td, td + L, lr))
        kt, kv = map(np.array, zip(*sorted(set(knots))))
        tw = np.interp(t, kt, kv)
        xy = _at(t, xy_d, tw)
        yaw = _yaw_at(t, yaw_d, tw)
        g = _grid(h, res, xy)
        z_fly = g + agl
        if dsm is not None:
            z_fly = np.maximum(z_fly, _grid(dsm, res, xy) + clearance)
        w = max(1, int(round(climb_s * RATE_HZ)))
        z_fly = ndimage.uniform_filter1d(ndimage.maximum_filter1d(z_fly, 2 * w + 1, mode="nearest"),
                                         2 * w + 1, mode="nearest")
        z = z_fly.copy()
        state = r["state"].copy().astype(object)

        def rest_pose(lr, ks):
            """(xy, z, yaw) of the UAV resting for indices ks: on its UGV's deck slot, or on the ground."""
            if lr["ugv"]:
                U = out[lr["ugv"]]
                hd = U["yaw"][ks]
                p = U["xy"][ks] + lr["slot"] * np.column_stack([np.cos(hd), np.sin(hd)])
                return p, U["z"][ks] + deck + uav_rest, hd
            p = np.repeat(xy_d[lr["s"]][None], len(ks), 0)
            return p, _grid(h, res, p) + uav_rest, yaw_d[ks]

        for lr in low:
            ks = np.arange(lr["s"], lr["e"] + 1)
            xy[ks], z[ks], yaw[ks] = rest_pose(lr, ks)
        for kind, t0, t1, lr in windows:
            ks = np.flatnonzero((t >= t0) & (t < t1))
            if not len(ks):
                continue
            u = (t[ks] - t0) / max(t1 - t0, 1e-6)
            if kind == "landing":                            # hover over the UGV, then straight down
                p_rest, z_rest, yaw_rest = rest_pose(lr, ks)
                k0 = max(ks[0] - 1, 0)
                b = _smoothstep(u / 0.3)[:, None]
                xy[ks] = xy[ks] + (p_rest - xy[ks]) * b
                z[ks] = z_rest + (z_fly[k0] - z_rest) * (1 - _smoothstep(u))
                yaw[ks] = _wrap(yaw[ks] + _wrap(yaw_rest - yaw[ks]) * b[:, 0])
            else:                                            # straight up from where it rested, then away
                k_end = lr["e"]
                p0, z0 = xy[k_end].copy(), z[k_end]
                k1 = min(ks[-1] + 1, n - 1)
                b = _smoothstep((u - 0.7) / 0.3)[:, None]
                xy[ks] = p0 + (xy[ks] - p0) * b
                z[ks] = z0 + (z_fly[k1] - z0) * _smoothstep(u)
            state[ks] = np.where(np.isin(state[ks], ("flying", "idle", "done")), kind, state[ks])
        out[name] = dict(type="uav", t=t, xy=xy, z=z, yaw=yaw, state=state.astype(str), visible=pl["vis"])
    return out


def sample(track, T):
    """Pose at planner time T (linear between the 10 Hz samples): (xyz, yaw, state, visible)."""
    t = track["t"]
    i = int(np.clip(np.searchsorted(t, T, side="right") - 1, 0, len(t) - 1))
    j = min(i + 1, len(t) - 1)
    a = 0.0 if j == i or t[j] <= t[i] else float(np.clip((T - t[i]) / (t[j] - t[i]), 0.0, 1.0))
    if not (track["visible"][i] and track["visible"][j]):
        a = 0.0
    xy = (1 - a) * track["xy"][i] + a * track["xy"][j]
    z = (1 - a) * track["z"][i] + a * track["z"][j]
    dy = (track["yaw"][j] - track["yaw"][i] + np.pi) % (2 * np.pi) - np.pi
    return np.r_[xy, z], float(track["yaw"][i] + a * dy), str(track["state"][i]), bool(track["visible"][i])


def trail(track, T):
    """Visited positions up to planner time T (xy, local), absent samples left out."""
    n = int(np.searchsorted(track["t"], T, side="right"))
    vis = track["visible"][:n]
    return track["xy"][:n][vis]


def task_points(mission, align):
    """[(task id, local xy, appear time, served time or None)]."""
    served = {}
    for tid, ta in mission["visits"]:
        served[tid] = min(ta, served.get(tid, np.inf))
    out = []
    for tk in mission["tasks"]:
        p = align.to_local(np.array([tk["pos"]], float))[0]
        out.append((tk["task"], p, float(tk.get("appear", 0.0)), served.get(tk["task"])))
    return out


def mission_bounds(tracks, margin=0.08):
    """(center xy, span xy) of everything the robots visit, with a margin, for a top view framed on the mission."""
    P = np.vstack([tr["xy"][tr["visible"]] for tr in tracks.values()])
    lo, hi = P.min(0), P.max(0)
    span = (hi - lo) * (1 + 2 * margin) + 10.0
    return (lo + hi) / 2, span


# ---------------------------------------------------------------- drawing

def text(img, s, org, color, scale=0.6, thick=2):
    """Coloured text with a black outline (cv2 BGR image, color in BGR)."""
    import cv2
    org = (int(org[0]), int(org[1]))
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_overlay(world, mission, tracks, align, colors, out_png, max_px=2400):
    """Aligned trajectories, tasks, road nodes and the planner square on the twin's map_base.png."""
    import cv2
    img = cv2.imread(str(world["base_png"]))
    f = min(1.0, max_px / max(img.shape[:2]))
    if f < 1.0:
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    s = img.shape[1] / world["size_xy"][0]
    H = img.shape[0]
    px = lambda P: np.column_stack([np.asarray(P)[:, 0] * s, H - np.asarray(P)[:, 1] * s]).astype(np.int32)  # noqa: E731
    th = max(2, int(round(img.shape[1] / 900)))
    sq = align.to_local(np.array([[0, 0], [10000, 0], [10000, -10000], [0, -10000]], float))
    cv2.polylines(img, [px(sq)], True, (255, 255, 255), th, cv2.LINE_AA)
    for name, tr in tracks.items():
        bgr = tuple(int(255 * c) for c in colors[name][::-1])
        P = px(tr["xy"][tr["visible"]])
        w = 2 * th if tr["type"] == "ugv" else th
        cv2.polylines(img, [P], False, (0, 0, 0), w + 3, cv2.LINE_AA)
        cv2.polylines(img, [P], False, bgr, w, cv2.LINE_AA)
    for _, p, _, _ in task_points(mission, align):
        u = tuple(px([p])[0])
        cv2.circle(img, u, 3 * th, (255, 255, 255), -1, cv2.LINE_AA); cv2.circle(img, u, 3 * th, (0, 0, 0), 2, cv2.LINE_AA)
    for k, n in mission["nodes"].items():
        u = tuple(px(align.to_local(np.array([n], float)))[0])
        cv2.circle(img, u, 4 * th, (0, 200, 0), -1, cv2.LINE_AA); cv2.circle(img, u, 4 * th, (0, 0, 0), 2, cv2.LINE_AA)
    for name, tr in tracks.items():
        bgr = tuple(int(255 * c) for c in colors[name][::-1])
        i = int(np.argmax(tr["visible"]))
        u = px(tr["xy"][i:i + 1])[0]
        text(img, name, (u[0] + 6 * th, u[1] - 4 * th), bgr, 0.35 * th, max(1, th - 1))
    for i, name in enumerate(tracks):
        bgr = tuple(int(255 * c) for c in colors[name][::-1])
        text(img, name, (12 * th, (16 + 14 * i) * th), bgr, 0.4 * th, max(1, th - 1))
    cv2.imwrite(str(out_png), img)


# ---------------------------------------------------------------- posing + views (any simulator backend)

HIDE_Z = -500.0             # an "absent" robot is parked this far under the twin


def robot_pose(kind, pos, yaw, visible, ground, res):
    """(pos, quat xyzw) a replayed robot is set to: hidden under the twin when not visible, a UGV tilted to the bare
    ground under its wheels (ground: bare-ground height grid, see bare_ground), a UAV level."""
    if not visible:
        return np.r_[pos[:2], HIDE_Z], quat_rpy(0.0, 0.0, yaw)
    if kind == "ugv":
        c, s = np.cos(yaw), np.sin(yaw)
        L, W = 0.7, 0.55
        hz = _grid(ground, res, np.array([pos[:2] + [L * c, L * s], pos[:2] - [L * c, L * s],
                                          pos[:2] + [-W * s, W * c], pos[:2] - [-W * s, W * c]]))
        pitch = -np.arctan2(hz[0] - hz[1], 2 * L)
        roll = np.arctan2(hz[2] - hz[3], 2 * W)
        return pos, quat_rpy(roll, pitch, yaw)
    return pos, quat_rpy(0.0, 0.0, yaw)


CHASE_OFFSETS = np.radians([0, 45, -45, 90, -90, 135, -135, 180])


def _chase_eye(pos, a_, d, tgt, world, margin):
    """Camera position d behind (pos, heading a_), raised until its line of sight to tgt clears the DSM."""
    c = np.array([pos[0] - d * np.cos(a_), pos[1] - d * np.sin(a_), pos[2] + 0.45 * d])
    dsm = world.get("cam_dsm")
    if dsm is not None:
        s = np.linspace(0.0, 0.6, 13)          # not the 40 % next to the robot: a robot hugging a wall stays framed
        xy = c[:2] + s[:, None] * (tgt[:2] - c[:2])
        need = _grid(dsm, world["res"], xy) + margin
        c[2] = min(max(c[2], float(np.max((need - s * tgt[2]) / (1 - s)))), pos[2] + 1.95 * d)   # lift <= 1.5 d
    return c


def chase_view(cam, pos, yaw, world, first=False, smooth=0.3, margin=1.0, switch_m=3.0):
    """(eye, target) of a chase camera (behind the robot, yaw smoothed, as rig.chase_eye) that keeps the robot in
    sight: when a building (roof cells of the semantic grid; tree canopies are ignored, the robot is under them
    anyway) blocks the view from behind, the camera swings round the robot (45 deg steps) to the side that needs the
    least lift, then rises until the line of sight clears world["cam_dsm"] by `margin`. It only changes side when that
    saves more than switch_m of height, so it does not flicker. cam: any object with .dist and .yaw (None at first);
    the smoothing state (yaw, side, z_lift) is kept on it."""
    cam.yaw = yaw if cam.yaw is None or first else cam.yaw + smooth * ((yaw - cam.yaw + np.pi) % (2 * np.pi) - np.pi)
    d = cam.dist
    tgt = np.array([pos[0], pos[1], pos[2] + 0.1 * d])
    base_z = pos[2] + 0.45 * d
    eyes = [_chase_eye(pos, cam.yaw + o, d, tgt, world, margin) for o in CHASE_OFFSETS]
    lift = np.array([e[2] - base_z for e in eyes]) + 0.5 * np.abs(CHASE_OFFSETS)    # prefer behind the robot
    cur = getattr(cam, "side", 0)
    best = int(np.argmin(lift))
    if first or lift[best] < lift[cur] - switch_m:
        cur = best
    cam.side = cur
    c = eyes[cur]
    z_prev = getattr(cam, "z_lift", None)
    if z_prev is not None and not first and c[2] < z_prev:       # rise at once, come down smoothly
        c[2] = z_prev + smooth * (c[2] - z_prev)
    cam.z_lift = c[2]
    return c, tgt


def draw_top(img, top, T, robots, tracks, tasks, nodes, mission, colors, gz, speed):
    """Trajectories (planner time <= T) projected on the ground, robot name riding on each head, tasks, nodes."""
    import cv2
    img = np.ascontiguousarray(img)
    flat = lambda X: np.column_stack([np.asarray(X)[:, :2], np.full(len(X), gz)])  # noqa: E731
    heads = []
    for p in robots:
        rgb = tuple(int(255 * c) for c in colors[p.name])
        P = trail(tracks[p.name], T)
        if len(P) > 1:
            Q = top.project(flat(P[::2] if len(P) > 4000 else P))
            w = 4 if p.kind == "ugv" else 2
            cv2.polylines(img, [Q], False, (0, 0, 0), w + 3, cv2.LINE_AA)
            cv2.polylines(img, [Q], False, rgb, w, cv2.LINE_AA)
        if p.visible:
            heads.append((p, tuple(int(v) for v in top.project(flat(p.pos[None]))[0]), rgb))
    for q in nodes:
        u = tuple(int(v) for v in top.project(flat(q[None]))[0])
        cv2.circle(img, u, 7, (0, 200, 0), -1, cv2.LINE_AA); cv2.circle(img, u, 7, (0, 0, 0), 2, cv2.LINE_AA)
    for _, q, appear, served in tasks:               # over the trails, so served tasks stay visible
        if appear > T:
            continue
        u = tuple(int(v) for v in top.project(flat(q[None]))[0])
        if served is not None and served <= T:
            cv2.circle(img, u, 5, (150, 150, 150), -1, cv2.LINE_AA); cv2.circle(img, u, 5, (0, 0, 0), 1, cv2.LINE_AA)
        else:
            cv2.circle(img, u, 6, (255, 255, 255), -1, cv2.LINE_AA); cv2.circle(img, u, 6, (0, 0, 0), 2, cv2.LINE_AA)
    for p, u, rgb in heads:                          # robot markers: UGV square, UAV disc
        if p.kind == "ugv":
            cv2.rectangle(img, (u[0] - 7, u[1] - 7), (u[0] + 7, u[1] + 7), rgb, -1, cv2.LINE_AA)
            cv2.rectangle(img, (u[0] - 7, u[1] - 7), (u[0] + 7, u[1] + 7), (0, 0, 0), 2, cv2.LINE_AA)
    for p, u, rgb in heads:
        if p.kind == "uav":
            cv2.circle(img, u, 8, rgb, -1, cv2.LINE_AA); cv2.circle(img, u, 8, (0, 0, 0), 2, cv2.LINE_AA)
    placed = []
    for p, u, rgb in heads:                        # names last, so no line covers them
        org = [u[0] + 10, u[1] + (-12 if p.kind == "uav" else 26)]     # UAV name above its head, UGV below
        while any(abs(org[0] - o[0]) < 60 and abs(org[1] - o[1]) < 22 for o in placed):
            org[1] += 24 if p.kind == "ugv" else -24                    # robots on the same spot: stack
        placed.append(tuple(org))
        text(img, p.name, org, rgb, 0.6, 2)
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    text(img, f"{mission['name']}   t = {T:6.0f} s   (x{speed:g})", (10, 24), (255, 255, 255), 0.6, 2)
    W, H = img.shape[1], img.shape[0]                 # legend + state: bottom right, on a translucent panel
    x0, y0 = W - 210, H - 12 - 24 * len(robots)
    panel = img[y0 - 8:H - 4, x0 - 8:W - 4]
    panel[:] = (0.45 * panel).astype(np.uint8)
    for i, p in enumerate(robots):
        rgb = tuple(int(255 * c) for c in colors[p.name])
        text(img, f"{p.name}  {p.state}", (x0, y0 + 16 + 24 * i), rgb, 0.55, 2)
    recent = [e for e in mission["events"] if T - 90.0 <= e["time"] <= T]
    for i, e in enumerate(recent):
        what = {"add_task": f"+{e['tasks']} tasks", "remove_ugv": "-1 UGV", "add_uav": "+1 UAV",
                "remove_uav": "-1 UAV", "add_ugv": "+1 UGV"}.get(e["kind"], e["kind"])
        text(img, f"event t={e['time']:.0f} s: {what}", (10, img.shape[0] - 16 - 26 * i), (255, 230, 80), 0.6, 2)
    return img


def write_tracks(path, tracks, origin):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["robot", "t", "x", "y", "z", "yaw", "state", "utm_e", "utm_n", "h", "lag_s", "offset_m"])
        for name, tr in tracks.items():
            lag, off = tr.get("lag"), tr.get("offset")
            for i in range(len(tr["t"])):
                x, y = tr["xy"][i]
                z = tr["z"][i]
                w.writerow([name, f"{tr['t'][i]:.1f}", f"{x:.3f}", f"{y:.3f}", f"{z:.3f}", f"{tr['yaw'][i]:.4f}",
                            tr["state"][i], f"{x + origin[0]:.3f}", f"{y + origin[1]:.3f}", f"{z + origin[2]:.3f}",
                            f"{lag[i]:.1f}" if lag is not None else "", f"{off[i]:.2f}" if off is not None else ""])


class PoseLog:
    """poses_rendered.csv: what a replay frame actually rendered, for comparing backends. One row per robot (base
    link pose in the world) and per camera (OpenCV optical camera-to-world T_wc) and frame; r00..r22 row-major."""

    COLS = ["t", "name", "kind", "x", "y", "z"] + [f"r{i}{j}" for i in range(3) for j in range(3)]

    def __init__(self, path):
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(self.COLS)

    def add(self, T, name, kind, M):
        M = np.asarray(M, float)
        self.w.writerow([f"{T:.2f}", name, kind] + [f"{v:.6f}" for v in M[:3, 3]] +
                        [f"{v:.8f}" for v in M[:3, :3].ravel()])

    def close(self):
        self.f.close()


def pose_matrix(pos, quat):
    """4x4 from (xyz, quat xyzw)."""
    from .rig import quat_to_R
    M = np.eye(4)
    M[:3, :3] = quat_to_R(np.asarray(quat, float) / np.linalg.norm(quat))
    M[:3, 3] = pos
    return M
