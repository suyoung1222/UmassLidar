# UmassLidar

A repo that builds digital twins of the UMass Amherst campus from point clouds (drone photogrammetry and
handheld LiDAR), and runs UGV / UAV navigation experiments and driving-data collection inside them.

- **Two simulator backends, same twins and outputs**: Isaac Gym Preview 4 (env `umasstwin`, `scripts/*.py`) and
  Isaac Sim 5.1 (env `umasstwin-isim`, `scripts/isim/*.py`, see [4f](#4f-isaac-sim-backend-scriptsisim)).
  The commands below use Isaac Gym; teleoperation is Isaac Gym only for now.
- **Main pipeline** (Quick guideline): crop a site from the EE2023 campus point cloud (`Airborne.las`) → digital twin with ortho ground
  → UGV / UAV fleet navigation, teleoperation and planner replay in Isaac Gym or Isaac Sim.
- **Handheld LiDAR twin**: a twin from a walked RESEPI session (LiDAR + photos + INS): [handheld_twin.md](handheld_twin.md).

# Datasets
Downloads, file layouts and how each dataset was made: [dataset.md](dataset.md).

# Quick guideline
## 1. Select region.

```bash
conda activate umasstwin
# (first time only) generate the full overview map
python scripts/las_overview.py --las ~/Desktop/Airborne.las --out data/overview
```
```bash
# draw a rectangle (or a polygon) on the map and crop that area to a LAS
export name="pond"
python scripts/select_region.py --name "$name" --polygon
```

- Controls: left drag = rectangle, `p` = polygon (click corners, click the first one to close), scroll = zoom, right drag = pan, `Enter` = crop, `Esc` = cancel, `q` = quit.
- Output: `data/sites/<name>.las` (same CRS as the source) + `<name>.json` (bbox, polygon, area, point count). Outside the polygon becomes no-data.
- Limits: `--max-side` (500 m), `--max-area` (25 ha). Other inputs: `--las`, `--overview`, `--out`.
- No display: `--bbox XMIN YMIN XMAX YMAX` or `--poly X0 Y0 X1 Y1 ...` (UTM).

## 2. Build twin from the region

```bash
conda activate umasstwin
python scripts/build_twin_site.py --las "data/sites/${name}.las"                
python scripts/build_collision.py --config "configs/${name}.json"               
python scripts/build_collision.py --config "configs/${name}.json" --mode voxel  
```

- Input: point positions + colours; the ground is textured from the EE2023 ortho tiles when they exist (`--ortho DIR`, `--no-ortho`).
- Output: `configs/<name>.json` (first run), `assets/twin/<name>/` (`ground.glb`, `map.png`, `full/` tiles + `twin.json`), cache in `data/<name>/`.
- Rerun only exports; recompute a stage with `--redo ground|cloud|ortho|bake`. `--region X0 Y0 X1 Y1` builds a quick `crop` variant.
- Quality (needs `--redo bake`): `--tex-res` (0.03 with ortho), `--ortho-res` (0.03; ≥ 0.033 for sites wider than ~980 m), `--smooth 0.07`, `--fill 0.6`, `--voxel 0.12`, `--min-h 0.4`.
- **Structure collision** (`build_collision.py`, run after every (re)build; mesh first, then voxel; `--variant crop` for the crop variant).
  Buildings / trees / cars are visual only until this runs. Pick one at run time with `--collision {mesh,voxel,none}` (scripts default to `mesh`):
  - **mesh** → `full/structure_collision.npz`: the visual mesh simplified. Fast, but holes in the visual mesh stay holes.
  - **voxel** → `full/structure_collision_voxel.npz`: built from the points (`--voxel 0.125` occupancy, `--close 0.375` fills gaps ≤ ~0.75 m,
    `--min-voxels 12`, `--min-h 0.3`). Closed shell, ~5× the faces of mesh; `--no-hide` keeps its faces visible.
  - **none**: structures are visual only (collision = ground + 0.6 m stubs).

## 3. Prepare the robots (once)

Default UGV: **Clearpath Warthog**, default UAV: **ModalAI Starling 2 Max**. Models are downloaded into `third_party/` (gitignored).

```bash
conda activate umasstwin
python scripts/prepare_robots.py              # Warthog (also Jackal, Husky) -> assets/robots/<name>/ + robots.json
python scripts/prepare_robots.py --starling   # Starling 2 Max meshes -> assets/robots/starling/meshes/
```

- Without the Starling meshes the UAV falls back to a box-and-disc body with the same dynamics. Model details: [navigation.md](navigation.md).

## 4. Run navigation 

More tools (point-cloud replay videos `render_replay.py`, single UGV / UAV / team runs, robot details): [navigation.md](navigation.md).

## 4a. Correct the drivable area (automatic speckle filter + optional hand edits)

UGV drivable area = semantic grid (ground / obstacle / roof / no data) + slope limit + robot footprint. Two corrections are applied on top
wherever a UGV route is planned (`plan_fleet`, `run_fleet`, `run_nav`, `run_team`, `run_teleop`); the twin files are not changed.

1. **Speckle filter** (on, 0.5 m²): isolated obstacle blobs up to this size are ignored, in planning and in collision.
2. **Polygons** (optional): **allow** makes cells drivable (ground collision stubs lowered, 3D structure collision kept), **block** forbids them (planning only).

```bash
conda activate umasstwin
python scripts/edit_drivable.py --config configs/${name}.json
```

- Keys: wheel / right drag / `F` = zoom / pan / full map, `H` = hide colours, `S` = filter size (0 → 0.25 → 0.5 → 1 → 2 m²),
  `A` / `B` = allow / block polygon, left click = corner, `Backspace` = undo corner, `Enter` = save polygon, `D` + click = delete, `Esc` / `Q`.
- Colours: red = not drivable, orange = cut off from the largest area, yellow = ignored specks.
- Saved to `assets/twin/<name>/drivable_edits.json`. No display: `--speckle M2`, `--allow X0 Y0 ...`, `--block ...`, `--list`, `--clear`.


## 4b. teleoperation (single UAV or single UGV)

```bash
conda activate umasstwin
# drive a Warthog: click the start on the map, press Enter, then the sim opens
python scripts/run_teleop.py --config configs/${name}.json --platform ugv --collision voxel
# fly a Starling from a given start (local metres), no map window
python scripts/run_teleop.py --config configs/${name}.json --platform uav --start 340 450 --collision voxel
```

- Start: `--start X Y` or click on the map; `--yaw DEG` (0 = east).
- Keys (click the Isaac Gym window first): `I` `K` forward / back, `J` `L` turn, UAV also `U` `O` strafe and `Y` `H` up / down, `=` `-` speed.
- View: `1` follow, `M` top view, `0` free camera, `N` trajectory, arrows orbit / zoom, `P` pause.
- Options: `--speed` (3 m/s), `--turn` (1.2 rad/s), `--climb` (2 m/s), `--agl` (3 m), `--collision {mesh,voxel,none}`.
- Output (`--out`, default `outputs/teleop/<twin>_<platform>_<time>/`): `trajectory.csv`, `trajectory.png`, `result.json`.

## 4c. manual waypoint navigation (single ~ multi UAV-UGV)
`scripts/run_fleet.py`: any number of UGVs and UAVs in one twin, each with its own waypoints.

```bash
conda activate umasstwin
# 2 Warthogs + 1 Starling in the pond twin: pick the waypoints on the map, then the sim opens
python scripts/run_fleet.py --config configs/${name}.json --ugv 2 --uav 1 --speed 3 --collision voxel
```

**Plan first, run later.** `plan_fleet.py` picks / scripts the waypoints, plans the routes (UGV A*, UAV flight altitude) and saves
`plan.json` + `plan.png` without Isaac Gym. `run_fleet.py --plan` drives exactly those paths.

```bash
# window: click the waypoints of 3 UGVs + 5 UAVs, save -> plans/campus/route_a/plan.json + plan.png
python scripts/plan_fleet.py --config configs/campus.json --ugv 3 --uav 5 --out plans/campus/route_a
# scripted, no window: NAME x0 y0 x1 y1 ... per robot (local metres as on map.png, or --utm)
python scripts/plan_fleet.py --config configs/campus.json --out plans/campus/route_b \
    --robot ugv1 447.8 488.2 686.8 514.8 --robot uav1 978.8 341.8 892.2 773.8
# plan the waypoints of a saved plan / routes.json again (after drivable-area edits, other --max-slope / --agl / --clearance)
python scripts/plan_fleet.py --from plans/campus/route_a/plan.json --max-slope 10 --out plans/campus/route_a_slope10

python scripts/run_fleet.py --plan plans/campus/route_a/plan.json --headless --max-seconds 3600
python scripts/run_fleet.py --plan plans/campus/route_a/plan.json --replan     # same waypoints, planned again at run time
```

- `plan.json`: twin, origin, parameters, and per robot the waypoints and planned `path` (format in `umass_lidar/fleet_plan.py`).
  A plan of another twin is refused. From code: `FP.load_world`, `FP.plan_fleet`, `FP.save_plan` (`from umass_lidar import fleet_plan as FP`).
- Robots: `--ugv N`, `--uav N` (named `ugv1..`, `uav1..`), `--ugv-model`, `--uav-model`.
- Modes (`--mode`): `waypoint_select` (default, map window), `file` (`--routes plan.json`, same as `--plan`), `algorithm` (future work: `AlgorithmPolicy` in `run_fleet.py`).
- Waypoint window: left click = add (first = start), right click / `Backspace` = undo, `R` = clear, `Enter` = next robot, `H` = hide colours,
  wheel / right drag / `F` = zoom / pan / full, `Q` = cancel. Red = not drivable, orange = unreachable; clicks within 20 m snap to drivable ground.
- UAV legs fly at `max(ground + --agl (5 m), structure top + --clearance (2 m))`.
- Viewer keys: `1`…`9` follow a robot, `M` top view, `0` free camera, `N` trajectories, arrows orbit / zoom, `T` manual control of the followed robot, `P` pause.
- Other options: `--speed` (UGV, 1 m/s), `--uav-speed` (3 m/s), `--max-slope`, `--collision {mesh,voxel,none}`, `--max-seconds` (900),
  `--plan-only`, `--hold`, `--headless`.

**Output** (`--out`, default `outputs/fleet/<twin>_<time>/`):

| File | Content |
|---|---|
| `plan.json` / `plan.png` | robots, waypoints and planned paths; replay with `--plan` |
| `trajectories.png` | travelled paths on the map |
| `trajectory_<robot>.csv` | 30 Hz pose, yaw, UTM, target waypoint |
| `result.json` | per robot: status (`reached` / `timeout` / `stuck` / `flipped` / `crashed`), distance, waypoint times, goal error |
| `topview.mp4` | `--record` |
| `<robot>_chase.mp4` | `--record-chase` |
| `<robot>_rgb.mp4`, `<robot>_depth.mp4`, `<robot>/rgb/`, `<robot>/depth/` (uint16 mm), `intrinsics.json`, `cameras.csv` (`T_wc`) | `--record-ego`: D455-like RGB-D on every robot |

```bash
python scripts/run_fleet.py --config configs/pond.json --ugv 2 --uav 1 --speed 3 --collision voxel --headless --record-all
```

- `--record-all` = all three; `--record-fps` (10). Back-projection: `X_world = T_wc · [d · K⁻¹ (u, v, 1)ᵀ, 1]`, `d` = depth / 1000.

## 4e. Replay missions of the external UAV-UGV planner (`replay_trajectories.py`)

Input: a planner mission `<name>_poses.csv` + `<name>_plan.json` in `data/trajectories/UAV_UGV_trajectories/`. Every robot is posed
from the CSV each frame (kinematic replay, no physics) and the views are recorded.

```bash
conda activate umasstwin
M=data/trajectories/UAV_UGV_trajectories/education_15tasks_9601001
# 1) alignment only (no Isaac Gym): trajectories, tasks, road nodes on map_base.png -> <out>/alignment.png
python scripts/replay_trajectories.py $M --preview
python scripts/replay_trajectories.py $M --preview --dx 2 --dy -1 --drot 0.5      # fine adjustment on top
# 2) PNG stills at planner times, then the videos (30x: 3454 s of mission -> 115 s of video)
python scripts/replay_trajectories.py $M --headless --stills 0 300 1290 2720
python scripts/replay_trajectories.py $M --headless --record --record-chase --speed 30
```

- Alignment: similarity transform per map in `configs/traj_align/<map>.json` (1–3 m error); fine-tune with `--dx --dy --drot --dscale`.
- Heights: planner z is a state label; the UAV flies at `max(ground + --agl 30, structure top + --clearance 2)`, lands on its UGV for `recharging`
  (`--ramp 30`, `--climb 15`). UGVs sharing a road are kept apart (`--no-deconflict` replays them exactly).
- Output (`--out`, default `outputs/replay/<mission>_<time>/`): `alignment.png` / `.json`, `tracks_local.csv`, `topview.mp4` (`--record`;
  `--top square|north|full`), `<robot>_chase.mp4` (`--record-chase`; `--chase-dist-ugv 8`, `--chase-dist-uav 6`), `still_<t>_*.png` (`--stills`).
- campus needs the `lite` variant (the full twin does not fit in 24 GB GPU memory):

```bash
python scripts/make_lite_twin.py --config configs/campus.json             # --keep 0.5 (fraction of faces)
python scripts/replay_trajectories.py data/trajectories/UAV_UGV_trajectories/campus_45tasks_9602002 \
    --variant lite --headless --record --record-chase --speed 30
```

## 4f. Isaac Sim backend (`scripts/isim/`)

The same experiments in Isaac Sim 5.1 (PhysX 5, RTX rendering), with the same options and outputs as the Isaac Gym scripts.
Runs in its own env, `umasstwin-isim` (see Environments).

```bash
conda activate umasstwin-isim
# twin -> USD, cached in assets/twin/<name>/usd/<variant>/ (the scripts below build it on first use); --render checks one top view
python scripts/isim/build_twin_usd.py --config configs/blue_wall.json --robots --render outputs/blue_wall_top.png
# physics: run_fleet with the Warthog articulation and the Starling rotor model (plan with plan_fleet.py as in 4c)
python scripts/plan_fleet.py --config configs/blue_wall.json --out plans/blue_wall/bw \
    --robot ugv1 117 130 130 140 --robot uav1 80 80 140 150
python scripts/isim/run_fleet.py --plan plans/blue_wall/bw/plan.json --headless --max-seconds 200 --record-all
# kinematic replay of planner missions
python scripts/isim/replay_trajectories.py tests/data/blue_wall_demo --align tests/data/blue_wall_demo_align.json \
    --top north --stills 0 30 60 --headless
```

- Shared code: route following, quadrotor controller / rotor model, recording, alignment and drawings are the Isaac Gym scripts'
  (`umass_lidar/fleet_run.py`, `traj_replay.py`, `rig.py`); only the simulator calls differ (`umass_lidar/isim/`).
- The twin renders unlit (baked texture colours, as in Isaac Gym); robots are lit by a dome. Depth is the RTX
  `distance_to_image_plane`, saved like the Isaac Gym backend (uint16 mm, 0 = out of range).
- Checked on blue_wall against Isaac Gym:
  - replay: robot / camera poses agree to 1e-5 m, stills to 1–9 / 255 mean pixel difference;
  - run_fleet: the same files with the same `intrinsics.json`; ego depth vs a ray cast of the twin is 0.7–1.3 cm median
    (Isaac Gym 3–6 cm, it draws the collision trimesh and lifts the visual tiles 1.5 cm);
  - physics: the Starling flies the same path (2.4 cm); the Warthog follows the same path (0.11 m) but turns slower, because
    skid-steer wheels scrub harder in PhysX 5 (69 s in Isaac Gym, 85 s in Isaac Sim on the bw route).
- No follow camera / keyboard control in the Isaac Sim window yet (use the Isaac Gym scripts for teleoperation).

## 4g. Gaussian splatting from the EE2023 aerial photos (3DGRUT)

A photoreal Gaussian splatting twin of a site, trained with NVIDIA [3DGRUT](https://github.com/nv-tlabs/3dgrut)
(3DGUT renderer, MCMC densification) and exported as a NuRec USDZ for Isaac Sim. No SfM is run: the photos keep the
Metashape poses and lens calibration (GCP-adjusted), and the splats are in the twin's local frame.
Design, the ground-level fog problem, the geometric losses (`--geo`) and the plan: [gaussian_splatting.md](gaussian_splatting.md).

```bash
bash scripts/setup_3dgrut.sh       # once: third_party/3dgrut/.venv (pinned commit, CUDA 11.8, ~10 min)
# photos that see the site + Metashape poses + depth-map points -> COLMAP format (env with OpenEXR: umasslidar)
conda activate umasslidar
python scripts/export_gs_aerial.py --config configs/blue_wall.json --out data/gs/blue_wall_aerial
# train + NuRec export + hold-out evaluation (any env; 3DGRUT runs in its own venv). ~40 min on an RTX 4090
python scripts/train_gs.py data/gs/blue_wall_aerial --name bw_aerial_f4
python scripts/train_gs.py data/gs/blue_wall_aerial --name bw_ppisp -- post_processing.method=ppisp   # extra 3DGRUT overrides
# geometric priors against ground-level fog (gaussian_splatting.md): MVS depth + confidence per photo, bare-earth DEM
python scripts/export_gs_aerial.py --config configs/blue_wall.json --out data/gs/blue_wall_aerial --priors --dem-offset 0.11
python scripts/train_gs.py data/gs/blue_wall_aerial --name bw_geo --geo          # DEM hinge; -- +geo.depth=1.0 +geo.opaque=0.05 adds MVS terms
```

- `export_gs_aerial.py` (defaults: Set2 chunk 15 = Region24, which covers blue_wall):
  - picks the photos with ≥ `--min-cover` 15 % of the image on the site;
  - back-projects the Metashape depth maps around the site (+`--margin` 40 m) and estimates the constant shift
    aerial → twin frame against `data/<site>/points_sub20.npz`;
  - writes one FULL_OPENCV camera (Metashape k1–k3, p1/p2 swapped to OpenCV), `images_2/`, `images_4/` and
    `check_projection.jpg` (points drawn into 3 photos: building outlines must coincide).
- `train_gs.py` holds out every 8th photo; the result goes to `data/gs/runs/<name>/<dataset>-<time>/`
  (`ckpt_last.pt`, `export_last_nurec.usdz`, `metrics.json`, `ours_30000/renders/`).
- blue_wall baseline (2026-12-05, `data/gs/runs/bw_aerial_f4/`): 188 photos at 1368×912, 3 M Gaussians;
  hold-out PSNR 23.9 / SSIM 0.80 / LPIPS 0.27. Sharp inside the site and from the photo altitude (~150 m); at 40 m
  façades smear, at 2 m (UGV) the ground and walls melt: aerial photos alone do not support ground views.
- **RTK region** (Region08_09_10_15_16, Mavic 3E, 1,386 nadir photos, RTK fixed ~1 cm; no Metashape project):
  the positions are ground truth but the orientations are only nominal gimbal angles, so `export_gs_rtk.py` runs one
  SfM (pycolmap, SIFT on CPU, spatial matching, incremental mapping with the RTK positions as priors and the DJI factory
  lens fixed, then a global BA for focal / principal point) and shifts the result into the site's LAS frame:

  ```bash
  conda activate umasstwin
  python scripts/select_region.py --name north_village --bbox 702660 4697340 702990 4697670     # LAS crop (+40 m)
  python scripts/export_gs_rtk.py --name north_village --bbox 702700 4697380 702950 4697630 \
      --las data/sites/north_village.las --out data/gs/north_village_rtk
  python scripts/train_gs.py data/gs/north_village_rtk --name nv_rtk_f4
  ```

  North Village (2026-12-05): 117/117 photos registered, 1.19 px reprojection; SfM camera centres vs RTK RMSE
  14 cm horizontal / 9 cm vertical. RTK → Airborne.las shift (−0.24, −0.19, +27.87) m: the XMP AbsoluteAltitude is
  ellipsoidal, the EE2023 photogrammetry heights are about orthometric (geoid −28.6 m here). CPU SIFT holds one
  20 MP photo per thread (`--threads 6`; 32 threads ran out of RAM).
- **In the simulator**: `scripts/isim/run_fleet.py` and `scripts/isim/replay_trajectories.py` take `--gs <usdz>`: the
  splats replace the twin's tiles (sky kept), physics and collision stay on the twin mesh / voxels
  (`stage.add_gaussians`, which also sets the Volume transform to identity on the stage). `--gs-twin ground` keeps the
  twin's ortho ground tiles (hybrid: use a USDZ without the ground splats from `scripts/gs_strip_ground.py`),
  `--gs-offset DX DY DZ` places splats trained in another twin's frame (gaussian_splatting.md, hybrid ground). blue_wall demo
  (`plans/blue_wall/gs_demo`, UAV at 25 m AGL): both robots REACHED with PhysX; 84 s simulated in 546 s with 5 cameras
  (about 4× the mesh-only render time). The top view looks like the photos, the UGV views are blurred (aerial-only
  splats), and the robot depth images are empty (NuRec volumes do not write the depth annotator).
- Known issues (not fixed yet):
  - **NuRec volume transform**: the export adds a "normalizing" transform built on the assumption that the
    cameras' mean down vector is world down, which is wrong for the −65° oblique photos, so the USDZ opens misplaced.
    With the Volume's `xformOp:transform` set to identity the splats sit exactly in the twin frame and match the hold-out
    photos in Isaac Sim. (The NuRec path ignores the export script's `--no-transform`; the training override
    `export_usd.apply_normalizing_transform=false` controls it.)
  - ~10 % of the Gaussians drift > 1 km away (areas seen only at the edges of a few photos); 3,691 lie beyond the float16
    range, which the NuRec export stores positions in (`overflow encountered in cast`).
  - Region24 is the only processed chunk over blue_wall; other sites need their own Metashape chunk (`--chunk`, `--photos`).

## 5. Compare texture using Blender

```bash
# Without a driving log: place the D455 at LIMO camera height at map coordinates (x y yaw°). yaw 0 = east, 90 = north
blender --python scripts/blender_twin.py -- --twin assets/twin/library/full --at 170 150 90

# Several viewpoints as stills without a window (frame 0, 1, ... = order of --at)
blender -b --python scripts/blender_twin.py -- --twin assets/twin/library/full \
    --at 170 150 90 --at 150 135 0 --render outputs/blender/library --frames 0 2 1

# With a driving log, follow that trajectory
blender --python scripts/blender_twin.py -- --twin assets/twin/library/full --run outputs/nav/library_000
```

- `Numpad 0` = D455 view. Colour: tune `Gain` / `Saturation` / `Gamma` in the `TwinShade` group, then write them to the config as
  `"grade": {...}` and rebuild (step 2). `ShowSource` = 1 shows the colour source of each texel.
- Details: [docs/blender_tuning.md](docs/blender_tuning.md)

---

# Handheld LiDAR twin (`build_twin.py`)

The twin built from a walked RESEPI session (LiDAR + photos + INS, `configs/blue_wall.json`): how to build it, LAS / trajectory
registration, camera calibration, photo texturing, results and open questions are in [handheld_twin.md](handheld_twin.md).
The session's data layout is in [dataset.md](dataset.md).

---

# Environments

One conda env, `umasstwin` (Python 3.8), runs everything: data processing and the Isaac Gym simulation.
It is described by [environment.yml](environment.yml).

```bash
conda env create -f environment.yml
conda activate umasstwin
# Isaac Gym Preview 4 is an NVIDIA download (https://developer.nvidia.com/isaac-gym), not on PyPI
pip install --no-deps -e ~/Downloads/isaacgym/python
# Isaac Gym needs the env's libpython on the library path; store that in the env once
conda env config vars set LD_LIBRARY_PATH=$CONDA_PREFIX/lib && conda activate umasstwin
```

- Python is 3.8 because Isaac Gym Preview 4 supports nothing newer. That pins numpy to 1.23 and a few packages
  (`lazrs`, `pycollada`, `tifffile`) to their last Python 3.8 releases; the versions are fixed in `environment.yml`.
- `--no-deps` skips PyTorch, which Isaac Gym lists as a requirement but this repo never imports (no `gymtorch`).
- After the `config vars` line, `conda activate umasstwin` is all a new shell needs; no `export LD_LIBRARY_PATH` any more.
- Needs Linux and an NVIDIA GPU. Blender (`scripts/blender_twin.py`) is a separate install and runs with its own Python.

The Isaac Sim backend (`scripts/isim/`) needs a second env, `umasstwin-isim` (Python 3.11, Isaac Sim 5.1 from pip),
described by [environment-isaacsim.yml](environment-isaacsim.yml):

```bash
conda env create -f environment-isaacsim.yml
conda activate umasstwin-isim
conda env config vars set LD_LIBRARY_PATH=$CONDA_PREFIX/lib && conda activate umasstwin-isim
python -c "from isaacsim import SimulationApp; SimulationApp({'headless': True}).close()"   # accept the EULA once (Yes)
```

- `LD_LIBRARY_PATH`: Isaac Sim's libraries need the env's newer libstdc++ (CXXABI_1.3.15); without it Kit logs ~140 errors.
- numpy stays at 1.26: Replicator (the camera annotators) fails with numpy 2 (`Unable to write from unknown dtype`).
- About 17 GB. Both envs share the repo, assets and outputs; only the entry scripts differ (`scripts/` vs `scripts/isim/`).

**Checked in `umasstwin`** on a 120 m test site: `select_region.py` → `build_twin_site.py` (ortho ground) → `build_collision.py`
(mesh and voxel) → `prepare_robots.py` (with `--starling`) → `run_fleet.py` (headless, Warthog + Starling, both reached their goals).
**Not re-run there**: `build_twin.py` / `build_twin_aerial.py` (the RESEPI and Metashape pipelines) and `eval_vo.py`, which
were developed in the older envs below; `eval_vo.py` was written against pycolmap 4.2 and the Python 3.8 wheel is 3.12.

<details><summary>Older two-env setup (still works on the original machine)</summary>

| Purpose | conda env |
|---|---|
| Data processing | `umasslidar` (miniforge, py3.10): `source ~/miniforge3/etc/profile.d/conda.sh && conda activate umasslidar` |
| Simulation | `gleam` (anaconda3, py3.8): `source ~/anaconda3/etc/profile.d/conda.sh && conda activate gleam && export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH` |

The two envs live in different conda installs, and a shell only sees the envs of the install whose `conda.sh` it sourced
last, which is what `EnvironmentNameNotFound` means.

</details>

Robot URDFs are built by `scripts/prepare_robots.py` without ROS (Warthog, Jackal and Husky clone the Clearpath repos,
LIMO uses `~/Documents/limo/agilex_open_class/limo/limo_description`). After xacro → URDF and DAE → OBJ conversion it
attaches `d455_link` and records wheel radius, track and camera link in `assets/robots/robots.json`.

# Repo structure

```
configs/blue_wall.json      session config (session_dir, las, bbox_utm, origin)
scripts/
  build_twin.py             session → digital twin (prep / calib / ground / bake / export)
  edit_drivable.py          speckle filter + hand-drawn allow / block polygons over the automatic drivable area
  run_teleop.py             keyboard teleoperation of one UGV or one UAV (Isaac Gym)
  run_fleet.py              main experiment: N UGVs + M UAVs, waypoint picking on the map, live trajectories (Isaac Gym)
  isim/                     Isaac Sim versions: run_fleet.py, replay_trajectories.py, build_twin_usd.py (twin / robots -> USD)
  render_replay.py          re-render a run_fleet run from the coloured point cloud (Potree-like splats + EDL) for presentation
  run_nav.py                UGV waypoint navigation + three-view recording (Isaac Gym)
  run_uav.py                UAV (Starling / quad) waypoint flight + RGB-D recording (Isaac Gym)
  run_team.py               UGV + UAV running together (same A* path) + RGB-D recording of both robots (Isaac Gym)
  build_collision.py        3D structure static collision: mesh mode (simplified visual tiles) / voxel mode (point cloud → closed voxel shell)
  eval_vo.py                SfM from photos only → comparison with INS
  prepare_robots.py         robot URDF preparation (--starling fetches the Starling 2 Max meshes)
  select_region.py          pick an area on the overview map and crop it to a LAS
  build_twin_site.py        cropped coloured point cloud LAS → digital twin (no photos or trajectory)
  build_twin_aerial.py      Metashape aerial photo project → digital twin (EE2023, configs/blue_wall_aerial.json)
  blender_twin.py           open a twin in Blender to tune texture / D455 (docs/blender_tuning.md)
  export_gs_aerial.py       Metashape aerial photos + poses of a site -> COLMAP dataset for Gaussian splatting (4g)
  export_gs_rtk.py          RTK photos (Mavic 3E) of a site -> SfM with RTK position priors -> COLMAP dataset (4g)
  train_gs.py, setup_3dgrut.sh   3DGRUT training / NuRec export wrapper and its installer (third_party/3dgrut/.venv)
  gs_geo_train.py           3DGRUT trainer subclass with the geometric losses (train_gs.py --geo; gaussian_splatting.md)
  gs_strip_ground.py        remove a checkpoint's ground splats -> NuRec USDZ for the hybrid twin (ortho ground + splats)
  las_overview.py, crop_las.py   overview map of a whole LAS (Quick guideline 1); legacy fixed-size crop
umass_lidar/
  resepi.py                 session loader, UTM conversion, LAS shift estimation, tile/voxel cache
  camera.py                 camera model, photo↔LiDAR registration, calibration
  las_terrain.py            LAS → 2.5D ground / obstacle / roof
  structure.py              3D structure mesh (Poisson)
  texture.py                photo projection, intensity model, material table, GLB export
  metashape.py              Metashape chunk loader (pose, depth map → cloud, aerial photo bank)
  gs_priors.py              Gaussian splatting priors: Metashape depth + multi-view confidence per photo, bare-earth DEM
  nav.py                    traversability, A*, pure pursuit
  waypoint_ui.py            waypoint picking window on the top-view map (used by run_fleet.py)
  map_view.py               mouse-wheel zoom / drag pan / full-resolution crop for the top-view map windows
  splat_render.py           headless OpenGL (EGL) point-splat renderer with eye-dome lighting, ground tiles and URDF robot meshes
  uav.py                    quadrotor URDF, rotor model (RotorModel), geometric controller, 3D flight path
  scene.py                  twin collision meshes (ground + structures, drivable-area corrections), any simulator
  rig.py                    quaternions, camera framing / intrinsics / optical pose, chase camera, skid-steer drive, any simulator
  traj_replay.py            external planner missions: alignment, tracks, robot poses, chase view, top-view drawing
  fleet_run.py              run_fleet experiment without the simulator calls (both backends' run_fleet.py are adapters)
  isim/                     Isaac Sim backend: app start, twin / robot USD conversion, stage + cameras, physics robots
  sim.py                    Isaac Gym backend only (sim, twin actor, robots, cameras, viewer)
  sim_assets.py             twin / robot config lookup shared by both envs
  viz.py, mesh.py, io.py    map drawing, 2.5D mesh, I/O for the auxiliary tools
tests/test_core_imports.py  the simulator-free core imports and works in the Isaac Gym env (py3.8) and the Isaac Sim env (py3.11)
assets/twin/<name>/         ground.glb (collision) + <variant>/ tile GLB / PNG / twin_visual.urdf (generated, not in git)
data/<name>/                cache: tiles, voxel, depth map, camera.json (not in git)
data/gs/                    Gaussian splatting datasets (<site>_aerial/) and training runs (runs/<name>/) (not in git)
outputs/                    calib / vo / nav results (not in git)
```

Simulator backends: everything outside `sim.py`, `umass_lidar/isim/` and the entry scripts' sim loops is simulator free
(no `isaacgym`, `isaacsim`, `torch` import) and must keep working on Python 3.8 + numpy 1.23 and Python 3.11 + numpy 2.x,
so both backends share it. Check after changing it:

```bash
conda activate umasstwin && python tests/test_core_imports.py
conda activate umasstwin-isim && python tests/test_core_imports.py
```
