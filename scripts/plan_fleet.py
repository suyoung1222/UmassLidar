"""Plan fleet routes and save them, without starting the simulator (run_fleet.py --plan runs them later).

    conda activate umasstwin

    # 1) click the waypoints of 3 UGVs and 5 UAVs on the map -> plans/campus/route_a/plan.json + plan.png
    python scripts/plan_fleet.py --config configs/campus.json --ugv 3 --uav 5 --out plans/campus/route_a

    # 2) scripted waypoints, no window (repeat --robot; type and model from the name / --ugv-model, --uav-model)
    python scripts/plan_fleet.py --config configs/campus.json --out plans/campus/route_b \
        --robot ugv1 400 300 520 410 --robot uav1 400 310 700 650

    # 3) re-plan the waypoints of an existing plan.json / routes.json (e.g. after editing the drivable area
    #    or changing --max-slope / --agl), or open them in the window to edit them (--edit)
    python scripts/plan_fleet.py --config configs/campus.json --from plans/campus/route_a/plan.json --out plans/campus/route_a2

    # then
    python scripts/run_fleet.py --plan plans/campus/route_a/plan.json --headless

What is saved (plan.json, format in umass_lidar/fleet_plan.py): the robots, their waypoints, and the planned
route of each one: the A* ground path for a UGV, the 3D flight polyline for a UAV. run_fleet.py --plan drives
exactly these paths (no A* at run time); run_fleet.py --plan ... --replan plans the saved waypoints again.
plan.png next to it shows the routes on the map. Waypoints are local metres (x east, y north) from the twin
origin, as on map.png; --utm takes UTM E N instead.

No Isaac Gym is imported, so this runs without LD_LIBRARY_PATH and without a GPU.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from umass_lidar import fleet_plan as FP  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="twin config (default: the config named in --from, else configs/blue_wall.json)")
    ap.add_argument("--variant", default="full")
    ap.add_argument("--ugv", type=int, default=1, help="number of UGVs (waypoint window)")
    ap.add_argument("--uav", type=int, default=1, help="number of UAVs (waypoint window)")
    ap.add_argument("--ugv-model", default=FP.UGV_DEFAULT, help="UGV model from assets/robots/robots.json")
    ap.add_argument("--uav-model", default=FP.UAV_DEFAULT)
    ap.add_argument("--robot", nargs="+", action="append", metavar=("NAME", "X Y"),
                    help="scripted route: NAME x0 y0 x1 y1 ... (start first); NAME starting with ugv / uav sets the type. "
                         "Repeat for every robot. No window.")
    ap.add_argument("--utm", action="store_true", help="--robot coordinates are UTM E N")
    ap.add_argument("--from", dest="src", default=None, help="plan.json / routes.json whose waypoints are planned again")
    ap.add_argument("--edit", action="store_true", help="with --from: open the waypoint window (routes start empty: "
                    "the window does not preload clicks) instead of re-planning the saved waypoints as they are")
    ap.add_argument("--max-slope", type=float, default=FP.DEFAULT_PARAMS["max_slope"])
    ap.add_argument("--agl", type=float, default=FP.DEFAULT_PARAMS["agl"], help="UAV height above ground [m]")
    ap.add_argument("--clearance", type=float, default=FP.DEFAULT_PARAMS["clearance"], help="UAV min height above structures [m]")
    ap.add_argument("--note", default=None, help="free text stored in plan.json")
    ap.add_argument("--out", default=None, help="output folder (default plans/<twin>/<time>); plan.json + plan.png")
    a = ap.parse_args()

    src = FP.load_plan(a.src) if a.src else None
    config = a.config or (str(ROOT / src["config"]) if src and src.get("config") else None)
    if config is None and src and src.get("twin"):
        config = str(ROOT / "configs" / f"{src['twin']}.json")
    variant = src.get("variant", a.variant) if src and not a.config else a.variant
    world = FP.load_world(config, variant)
    if src:
        FP.check_plan({**src, "robots": []}, world)
    params = dict(max_slope=a.max_slope, agl=a.agl, clearance=a.clearance)
    name = world["cfg"]["name"]

    if a.robot:
        spec, pts_of = [], {}
        for item in a.robot:
            rname, xs = item[0], [float(v) for v in item[1:]]
            if len(xs) < 4 or len(xs) % 2:
                sys.exit(f"[plan] --robot {rname}: needs x y pairs, start + at least one waypoint")
            kind = "uav" if rname.lower().startswith("uav") else "ugv" if rname.lower().startswith("ugv") else None
            if kind is None:
                sys.exit(f"[plan] --robot {rname}: name must start with ugv or uav")
            pts = [(xs[i], xs[i + 1]) for i in range(0, len(xs), 2)]
            if a.utm:
                pts = [(p[0] - world["origin"][0], p[1] - world["origin"][1]) for p in pts]
            spec.append(dict(name=rname, type=kind, model=a.ugv_model if kind == "ugv" else a.uav_model))
            pts_of[rname] = pts
        entries = None
    elif src and not a.edit:
        spec = [dict(name=r["name"], type=r["type"], model=r["model"]) for r in src["robots"]]
        pts_of = {r["name"]: r["waypoints"] for r in src["robots"]}
        entries = None
    else:
        spec = ([dict(name=r["name"], type=r["type"], model=r["model"]) for r in src["robots"]] if src
                else FP.fleet_spec(a.ugv, a.uav, a.ugv_model, a.uav_model))
        if not spec:
            sys.exit("[plan] no robots: use --ugv N and / or --uav N")
        entries = FP.pick_and_plan(spec, world, params)
        if entries is None:
            sys.exit("[plan] waypoint selection cancelled")

    if entries is None:
        try:
            entries = FP.plan_fleet(spec, pts_of, world, params)
        except (ValueError, KeyError) as e:
            sys.exit(f"[plan] {e}")
    FP.start_warnings(entries)
    out = Path(a.out) if a.out else ROOT / "plans" / name / time.strftime("%y%m%d_%H%M%S")
    path = FP.save_plan(out / "plan.json", entries, world, params, note=a.note)
    total = {k: sum(e["route_len"] for e in entries if e["type"] == k) for k in ("ugv", "uav")}
    print(f"[plan] {len(entries)} robots, UGV {total['ugv']:.0f} m + UAV {total['uav']:.0f} m planned -> {path}")
    print(f"[plan] map: {path.with_suffix('.png')}")
    try:
        shown = path.resolve().relative_to(ROOT)
    except ValueError:
        shown = path
    print(f"[plan] run:  python scripts/run_fleet.py --plan {shown} --headless")


if __name__ == "__main__":
    main()
