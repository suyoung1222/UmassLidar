# Navigation: more tools

Extra navigation tools and the earlier single-purpose experiments. The main workflow (drivable-area edits, teleoperation, fleet navigation, planner replay) is in [README.md](README.md#4-run-navigation).

## 4d. (PostProcess) Presentation videos with a point-cloud renderer (`render_replay.py`)

Re-renders a finished `run_fleet` run from the coloured point cloud (looks better than the twin meshes; presentation only).

```bash
# any run_fleet output folder; videos go to <run>/replay/
python scripts/render_replay.py outputs/fleet/pond_261128_131434
# stills of every view at trajectory frames 300 and 900 (frame column of trajectory_<robot>.csv, 30 Hz)
python scripts/render_replay.py outputs/fleet/pond_261128_131434 --frames 300 900
# an extra fixed camera (eye xyz, target xyz in local metres), e.g. all robots together at the start
python scripts/render_replay.py outputs/fleet/pond_261128_131434 --camera 130 80 25  143 97 0 --frames 30
```

- Output: `topview.mp4`, `<robot>_chase.mp4`, `<robot>_ego.mp4` (runs recorded with `--record-ego`), `custom.mp4` (`--camera`), `<view>_<frame>.png` (`--frames`).
- Options: `--point-size` (0.2 m), `--edl`, `--fog` (1500 m), `--ss`, `--chase-dist`, `--chase-dist-uav`, `--chase-pitch`, `--keep-ground-points`, `--no-ground`, `--quality` (6).

--- below is modyfying.

## 4f. ETC 
### Single UGV (`run_nav.py`)
```bash
conda activate umasstwin
# structure collision: voxel (recommended default, collision with holes filled, structure_collision_voxel.npz)
python scripts/run_nav.py --config configs/library.json --waypoints 150 140 190 130 215 100 240 60 \
    --out outputs/nav/library_000 --headless --collision voxel
# structure collision: mesh (collision simplified from the visual mesh. This is what you get if --collision is omitted)
python scripts/run_nav.py --config configs/library.json --waypoints 150 140 190 130 215 100 240 60 \
    --out outputs/nav/library_000_mesh --headless --collision mesh
# no structure collision (structures are visual only, collision is ground + 0.6 m stubs)
python scripts/run_nav.py --config configs/library.json --waypoints 150 140 190 130 215 100 240 60 \
    --out outputs/nav/library_000_none --headless --collision none
```

- Waypoints: local m from `assets/twin/<name>/map.png`, first = start. `--plan-only` checks the path first.

### Single UAV (`run_uav.py`)

```bash
conda activate umasstwin
# structure collision: voxel (recommended default)
python scripts/run_uav.py --waypoints 95 150  103 166  125 172  138 168 \
    --out outputs/uav/run_000 --headless --collision voxel    # same for other twins, e.g. --config configs/library.json
# no structure collision (for mesh collision use --collision mesh or omit it)
python scripts/run_uav.py --waypoints 95 150  103 166  125 172  138 168 \
    --out outputs/uav/run_000_nocol --headless --collision none
# collision test: fly low, ignoring structure height (when ON, it is blocked by the wall of the box structure)
python scripts/run_uav.py --waypoints 104 171 130 171 --agl 1.5 --clearance -100 --speed 2 --max-seconds 40 \
    --out outputs/uav/box_on --headless
```

- Flies each leg at `max(ground + --agl (6 m), structure top + --clearance (2 m))`. Camera: `--cam-pitch-deg` (30), `--depth-max` (20 m).
- Vehicle: `--uav starling` (default) or `--uav quad`. Control levels: `apply_motors`, `ctbr`, `velocity` (`umass_lidar/uav.py`).
- Output: `combined.mp4`, `d455_rgb/depth.mp4`, `depth/*.png` (uint16 mm), `trajectory.csv`, `result.json` (`structure_hit`, `contact_steps`, `first_contact`).

### One UGV + one UAV on the same path (`run_team.py`)

```bash
conda activate umasstwin
python scripts/run_team.py --config configs/library.json --waypoints 150 140 190 130 215 100 240 60 \
    --out outputs/team/library_voxel --headless --collision voxel     # or --collision mesh / none
python scripts/run_team.py --waypoints 95 150  103 166  125 172  138 168 \
    --out outputs/team/blue_wall_voxel --headless --collision voxel   # snowy bluewall (configs/blue_wall.json)
python scripts/run_team.py --config configs/blue_wall_aerial.json --waypoints 95 150  103 166  125 172  138 168 \
    --out outputs/team/blue_wall_aerial_voxel --headless --collision voxel
```

- Both follow the same A* path; the UAV flies above it at `max(ground + --agl (5 m), structure top + --clearance (2 m))`, `--uav-speed` = UGV speed.
- Output: `combined.mp4`, `topview.mp4`, `chase.mp4`, `ugv_/uav_rgb/depth.mp4`, `depth_ugv/`, `depth_uav/`, `trajectory_ugv/uav.csv`, `result.json`.

### Robot details and the live viewer

| Robot | Flag | Notes |
|---|---|---|
| Warthog | `--robot warthog` (default) | official URDF; 260 kg, track 1.14 m, wheel radius 0.3 m |
| LIMO / Jackal / Husky | `--robot limo` etc. | AgileX / Clearpath descriptions |
| Starling 2 Max | `--uav starling` (default) | 566 g; thrust, motor constants and drag are estimates; camera is the D455-like RGB-D |
| Generic quad | `--uav quad` | 1 kg, 6 N per rotor |

```bash
conda activate umasstwin
python scripts/prepare_robots.py              # Warthog, Jackal, Husky (+ LIMO with --limo-desc)
python scripts/prepare_robots.py --starling   # Starling 2 Max meshes -> assets/robots/starling/meshes/
```

- `--speed` defaults to the robot's top speed capped at 1 m/s. Warthog yaw-rate loop: `yaw_feedback` in `assets/robots/robots.json`.
- Viewer keys: `1` / `2` follow UGV / UAV, `0` free camera, arrows orbit / zoom, `P` pause. `run_team.py --follow {ugv,uav,free}`,
  `run_nav.py` / `run_uav.py --free-camera`, `run_team.py --no-record` (CSVs and `result.json` only; recording is ~10× slower).

```bash
conda activate umasstwin
# Warthog + Starling in the pond twin, live, following the Warthog
python scripts/run_team.py --config configs/pond.json --waypoints 160 300 185 400 140 460 135 330 \
    --speed 3 --collision voxel --no-record --out outputs/team/pond_live
```
