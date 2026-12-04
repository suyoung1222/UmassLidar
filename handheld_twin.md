# Handheld LiDAR Digital Twin (RSS2027, `build_twin.py`)

Takes one session collected on foot with a RESEPI payload as input, builds a photo-textured 3D environment, and
drives one LIMO through waypoints in Isaac Gym while recording three views: **top view / third person / RealSense D455 RGB-D**.

```
RESEPI session                         build_twin.py                                  run_nav.py            (env: umasstwin)
┌───────────────────────┐   prep    ┌──────────────────────────────────────┐      ┌─────────────────────────┐
│ LAS  (LiDAR, 443 M pt)│──────────▶│ LAS↔trajectory shift, tile/voxel cache│      │ Isaac Gym               │
│ camera/*.jpg (795)    │   calib   │ camera f / boresight / per-photo pose │      │  collision: 2.5D ground │
│ ins/ppk.txt (INS)     │──────────▶│ ground : 2.5D height + semantic grid  │─────▶│  visual: textured tiles │
│ *.pcmp / *.pcpp       │   mesh    │ structure: 3D Poisson mesh per 20 m   │      │  LIMO + A* + pure pursuit│
└───────────────────────┘   bake    │ texture: photo → LAS rgb → material   │      │  top / chase / D455 RGB-D│
                                    └──────────────────────────────────────┘      └─────────────────────────┘
```

## 1. How to run

```bash
# 0) (first time only) prepare robot URDFs
conda activate umasstwin
python scripts/prepare_robots.py

# 1) Digital twin build — processing env. Cached per stage, so a rerun only does the missing stages.
python scripts/build_twin.py                       # configs/blue_wall.json, whole area
python scripts/build_twin.py --region 85 170 115 200 --name crop   # quick test on a 30 m area only
python scripts/eval_vo.py                          # (optional) SfM from photos only → compare with INS
python scripts/build_collision.py                  # structure mesh collision (8 s). With crop, also --variant crop
python scripts/build_collision.py --mode voxel     # structure voxel collision (47 s)
```

- Twin output: `assets/twin/blue_wall/` (same layout as the aerial twins), so every navigation script runs on it with
  `--config configs/blue_wall.json` (the default of `run_nav.py` / `run_uav.py` / `run_team.py`): see
  [README.md](README.md#4-run-navigation) and [navigation.md](navigation.md).
- Another session: create `configs/<name>.json` (`session_dir`, `las`, `bbox_utm`, `origin`) and pass it with `--config`.
- Example run of this twin (LIMO): section 5 below.

## 2. Dataset structure

Moved to [dataset.md](dataset.md) (Handheld LiDAR Dataset).

## 3. Pipeline principles

### 3.1 LAS ↔ trajectory registration (`umass_lidar/resepi.py`)

One laser of a spinning LiDAR traces a cone around the spin axis. Using the condition that (point direction · spin axis) in the body frame
must be constant per laser, the world offset between LAS and trajectory, the spin axis and the laser elevations are solved together.
This check also verifies the body attitude convention (x right, y forward, z up; `Rz(−heading)·Rx(pitch)·Ry(roll)`).
Result: spin axis = (0, 0.709, −0.705), laser elevation 12.9° … −14.8° (matches the XT32 spec).

### 3.2 Camera calibration (`umass_lidar/camera.py`)

```
Xc = dR_i · R(rvec) · R_CB0 · R_wb(t_i)ᵀ · (Xw − (p_b(t_i) + R_wb · lever)) + dt_i
u  = f · x/z · (1 + k1 r² + k2 r⁴) + cx
```

1. **Mount orientation** `R_CB0`: search 72 axis combinations by the correlation "photo brightness vs point colour assigned by PCMaster" (correct one 0.45, the rest ≤ 0.09).
2. **Photo ↔ LiDAR map registration**: block-match an image of the LiDAR points rendered from the photo viewpoint against the photo
   to make 2D–3D correspondences. Blocks whose peak is not unique because of the repeating tiles are discarded.
3. **Global optimization**: solve only focal and boresight. The principal point is indistinguishable from the boresight and was fixed;
   distortion and time offset did not improve when solved and were rejected (reverted automatically).
4. **Per-photo pose correction**: a 6-DoF correction per photo with the INS pose as prior (0.3°, 3 cm). This is because with a software trigger
   the exposure time is not exact and per-photo error remains. Corrections exceeding 4 times the prior are discarded.

| Stage | Median reprojection error (at 6000 px) |
|---|---|
| Initial values (`.pcpp` lever arm, f = 16 mm) | 134 px |
| Global optimization (f = 4049 px, boresight pitch −1.83°) | 24 px |
| Per-photo correction (applied to 389 photos, p95 0.33° / 2.8 cm) | 17 px |

17 px is about 1.7 cm at 4 m distance. The registration itself is block matching at 1/16 resolution, so this value includes measurement noise.
Report: `outputs/calib/blue_wall/report.json`.

### 3.3 VO / SfM comparison (`scripts/eval_vo.py`)

COLMAP sequential SfM was run from photos only, without INS or LiDAR, and compared with the INS trajectory.

| Item | Result |
|---|---|
| Registered photos | 488 of 795 (61%) |
| Number of models | split into 41 (largest 26 photos, median 12) |
| 32 good models (377 photos) | median ATE 2.1 cm after Sim(3) alignment, relative rotation error 0.5° |
| 6 wrong models (99 photos) | ATE 1 m or more (wrongly joined because of tile repetition) |
| Focal estimated by SfM | 4090 px (within 1% of the 4049 px of 3.2 and the nominal 4085 px) |

Interpretation: because of still photos at 2.5 s intervals (about 2.7 m apart, camera looking down) and repeating tiles, **photos alone cannot
join the whole trajectory into one**. Within short segments they agree with the INS at cm level, which cross-checks that the INS pose is
reliable. The twin uses "INS pose + LiDAR-map-based photo correction" (3.2). Raw-IMU-based VIO was not done
(with 0.4 Hz photos it equals IMU dead reckoning). Figure: `outputs/vo/blue_wall/sfm_vs_ins.png`.

### 3.4 Mesh (`las_terrain.py`, `structure.py`)

- **Ground (2.5D, 0.25 m grid)**: a z occupancy column is built per xy cell to separate ground / obstacle / roof / unobserved.
  The ground is "the lowest voxel holding at least 8% of the densest voxel in the column" (removes reflection ghosts on wet pavement).
  Used for collision and planning. Obstacle cells are low stubs raised only up to 0.6 m above ground.
- **Structure (3D)**: points at least 0.25 m above ground are reduced to 5 cm voxels, PCA normals are flipped toward
  **the sensor that fired the point**, and a surface is built per 20 m tile with screened Poisson.
  Faces more than 12 cm away from points are deleted. Visual only, and exported double-sided because Isaac Gym does not draw back faces.

### 3.5 Texture (`texture.py`)

For each texel (ground 1 cm, structure 3 cm) the world position and normal are computed and the colour is decided in this order.

| Rank | Source | Method |
|---|---|---|
| 1 | **photo** | project every photo that sees the texel within 12 m. Photos occluded according to the LiDAR depth map are excluded. Weight = (cos incidence angle / distance² × image-edge falloff)³ |
| 2 | **las_rgb** | the colour PCMaster assigned to the points. Used as is only where coloured points are dense |
| 3 | **las_rgb low frequency × intensity** | where coloured points are sparse: mean colour over 25 cm × intensity shading |
| 4 | **material** | where there is no colour information at all: material table colour × intensity shading |
| — | no_data | unscanned area: grey |

**Intensity adjustment**

1. Per-laser gain equalization (match each laser's median to the overall median)
2. Stretch the 1–99.5% range, then gamma 0.5 → 0–1
3. This value is not used as brightness (uncorrelated with photo brightness). It is used in only two ways.
   - **Material separation**: for each bin of (4 surface types × 12 intensity bins), collect the mean colour of texels that have a photo to build the **material table**.
     The surface types are flat ground / sloped ground / vertical structure / other structure. All colours come from photos of this site.
   - **Shading detail**: multiply by `sqrt(I_fine / I_smooth)` clamped to 0.7–1.35 (I_smooth is a mean over about 12–15 cm).

**Material / rendering**: the Isaac Gym camera uses only the base colour of a single texture. The capture day was overcast and shadows in the photos are weak, so
the lighting of the photos is baked into the texture as is, and the sim shows it unlit. Isaac Gym's shading was measured to be
`tex × intensity × (ambient + max(0, n·l))`, so intensity is set to 0.04 and ambient to 25
(`sim.set_baked_lighting`). The sky is a dome mesh in the colour of an overcast day. The per-texel source is kept in `<tile>_source.png`.

### 3.6 Navigation (`nav.py`, `sim.py`, `scripts/run_nav.py`)

On the semantic grid, non-ground cells and slopes of 15° or more are blocked and inflated by the robot radius, then A* on a 0.5 m grid
(with extra cost near obstacles) connects the path between waypoints. Tracking is pure pursuit + skid-steer velocity control.
If the robot cannot move 0.2 m in 8 s it ends as `STUCK`, if it flips over as `FLIPPED`, and this is recorded in `result.json`.

## 4. Decisions made together

| Item | Decision | Reason |
|---|---|---|
| Mesh shape | 2.5D ground + 3D structure | keeps driving stability, while walls and trees in the ego view have their real shape |
| Colour of areas without photos | per-material colour × intensity shading | clearly an estimated colour, and predictable |
| VIO/VO | photo correction based on INS + independent SfM comparison | INS is cm-level. SfM is for cross-validation |
| D455 rendering | Isaac Gym camera + lighting-baked texture | physics, the three views and depth agree within one program |

## 5. Results

**Twin (`assets/twin/blue_wall/full`, 234 × 260 m)**

| Item | Value |
|---|---|
| Ground | 36 tiles, texel 1 cm (about 3900 × 4330 px per tile), collision mesh 1.94 M faces |
| Structure | 117 tiles of 20 m, at most 40 k faces per tile, texel 3 cm |
| Visual mesh total | 6.07 M faces (structures are double-sided, so about 2× when rendered), 1.5 GB |
| Build time | about 40 min in total (3 min for export only on a rerun after caching). Cache `data/blue_wall` 21 GB |

Texel colour source (by texel count):

| Source | Ground (inside the scanned area) | Structure |
|---|---|---|
| photo | 20.0% | 5.6% |
| las_rgb | 6.2% | 18.9% |
| las_rgb low frequency × intensity | 24.3% | — |
| material (material table × intensity) | 49.5% | 75.6% |

31.9% of the whole ground bbox is unscanned area (no_data). Photos are concentrated on the ground around the walking route, so
the plaza and lawn have photo colour, while trees and the upper parts of buildings are mostly material colour (greyish).

**Navigation example (`outputs/nav/run_000`)**

```bash
python scripts/run_nav.py --robot limo --waypoints 95 150  103 166  125 172  138 168 --out outputs/nav/run_000 --headless
```

| Item | Value |
|---|---|
| Robot | LIMO (4.5 kg), top speed 1.0 m/s |
| Result | all 3 waypoints reached (33.8 s / 95.3 s / 117.8 s) |
| Planned / driven distance | 85.7 m / 90.0 m |
| Final goal error | 0.40 m (arrival radius 0.4 m) |
| Recording | 3534 frames (30 fps). 57% valid D455 depth pixels (sky and beyond 20 m are 0) |

Fixed during development: the whole plaza being classified as obstacle because of ghost points below the ground caused by reflections on wet tiles
(the ground was changed to "the lowest voxel with at least 8% of the column's maximum density"), waypoints snapping right next to an obstacle so that
the LIMO climbed onto a 0.6 m stub and flipped (waypoints are moved to a cell with 1 m of margin), and the tracker re-acquiring an already
driven segment on a route that doubles back (per-segment tracking).

## 6. Open questions

When one is resolved, the item moves into the results of the sections above.

1. **Why the LAS is shifted by (−3.46, −4.82) m from the trajectory.** Needs checking whether it is a datum / base-station coordinate correction at PCMaster export
   or an alignment to other data (e.g. the EE2023 drone photogrammetry cloud). It does not affect registration inside the twin, but the absolute UTM coordinates differ.
2. **Measured camera intrinsics.** There is no calibration file, so only the focal was estimated. The meaning of `FOV=24.55` in `.pcpp` is also unknown.
   With a checkerboard calibration, distortion could be included too.
3. **Photo trigger delay.** With a software trigger the filename time and the actual exposure time may differ. This was absorbed by the per-photo correction,
   but checking whether hardware trigger / event records exist would make it more accurate.
4. **Areas without photos.** Whether additional capture (especially with the camera closer to horizontal) is planned. The current camera points 45° down, so
   upper walls and distant places have no photos.
5. **Trees, railings, glass.** Thin branches fragment in the Poisson mesh, and LiDAR passes through glass, leaving holes in walls.
   Whether to handle trees as billboards / omit them, and whether to fill glass surfaces with planes.
6. **Snow and transient objects.** It was captured in March, so snow is in the texture and terrain. Whether to remove it or match the season.
7. **Structure collision.** Currently only the 0.6 m stubs collide. A tall robot or a manipulator would need a 3D collision mesh.
8. **D455 mount position and angle on the real LIMO.** Currently assumed (0.10, 0, 0.13) m from base, pitch 0°.
9. **A more realistic ego view.** Isaac Gym has no PBR, shadows or reflections. For presentation, runs are now re-rendered from the
   point cloud with the logged poses (`render_replay.py`, [navigation.md](navigation.md)). Still open: whether the robots' own camera needs a better image
   (e.g. Gaussian splatting initialized with LiDAR depth, through the same pose → image replay) or a move to Isaac Sim.
10. **D455 sensor model.** Depth is ideal (no stereo noise, holes or IR pattern). Whether a noise model is needed.
11. **Remaining data.** The `03-04` sessions and the raw `.scan` were not used. Whether they are needed.

## 7. Known limitations

- Photo registration accuracy (about 1–2 cm) is similar to the ground texel (1 cm), so there is slight blur at the borders of overlapping photos.
- Per-photo exposure differences were not corrected (auto ISO). Brightness steps may be visible at photo borders.
- The ground mesh has 0.25 m spacing, so curb and stair edges are rounded.
- The robot is rendered unlit and looks flat.
- The collision stubs (0.6 m) are also in the visual mesh, so the lower part of walls and planters looks like a thick blob in places.
- Tiles with very many points use a lot of memory during bake (up to about 30 GB with 6 workers).
