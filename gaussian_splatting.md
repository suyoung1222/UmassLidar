# Gaussian Splatting Twins from the EE2023 Aerial Photos (3DGRUT)

Photoreal visuals for the simulator twins: 3D Gaussian splats trained with NVIDIA
[3DGRUT](https://github.com/nv-tlabs/3dgrut) on the EE2023 drone photos, exported as a NuRec USDZ and rendered in
Isaac Sim. Physics and collision stay on the twin's mesh / voxels (README, Quick guideline 1–2), so a splat twin is
always built **on top of** an existing LAS twin of the same site.

| site | area | photos | how | status |
|---|---|---|---|---|
| blue_wall | 6.1 ha | 188 (Region24) | one run, one chunk | done (2026-12-05/06) |
| north_village | 6 ha | 117 (RTK region) | one run, SfM with RTK priors | done (2026-12-05) |
| education | 18.5 ha | 821 (Region23 + 24) | one run, two chunks | done (2026-12-06) |
| campus | 69 ha | ~1,680 (Region24 + 25 + 26) | 2×2 tiles, merged | training (2026-12-07) |

```
 raw EE2023 data                                   built twin (README 1-2)
 ───────────────                                   ───────────────────────
 Aerial Images/RegionXX/*.JPG ──┐                  Airborne.las crop ─► data/<site>/cloud.npz ─┐ (alignment reference)
 Metashape chunk (doc.xml):     │                  ortho + LAS ground ─► assets/twin/<site>/ ──┤ (DEM, hybrid ground)
   poses, lens calibration  ────┤                                                              │
 Metashape depth maps (EXR) ────┤                                                              │
                                ▼                                                              ▼
       1. export_gs_aerial.py ── COLMAP dataset in the twin frame (FULL_OPENCV, no SfM) + init points + priors
                                ▼
       2. train_gs.py [--geo] ── 3DGRUT: 3DGUT renderer + MCMC, DEM hinge loss ── ckpt_last.pt, hold-out metrics
                                ▼
       3. gs_strip_ground.py ── crop to the site (+ strip the ground splats for the hybrid twin) ── NuRec USDZ
                                ▼
       4. isim/run_fleet.py, isim/replay_trajectories.py --gs <usdz> [--gs-twin ground]
          visuals = splats (+ twin ortho ground), physics / collision / depth = twin mesh
```

## 1. Input data

All inputs are from the EE2023 campus survey (files and layout: [dataset.md](dataset.md)).

- **Raw aerial photos: yes, the training images.** The DJI JPGs (`Aerial Images/RegionXX/`, 5472×3648, trained at
  1/4 resolution) are the only source of appearance.
- **Camera poses: from Metashape, no SfM.** The aligned cameras and adjusted lens of the processed chunks
  (`AlignedChunksViaPointClouds/`, GCP-referenced) are used as-is. Regions without a Metashape chunk have no poses
  and are left out, except the RTK region, which gets one SfM with its RTK positions as priors (`export_gs_rtk.py`).
- **Metashape depth maps: yes, for geometry only.** Back-projected into a cloud: initial Gaussians, the constant
  aerial → twin shift of each chunk, and (optionally) per-photo MVS depth priors.
- **Point cloud (`Airborne.las`): not trained on.** It enters only through the site's LAS twin: its cloud is the
  alignment reference, its bare-earth ground is the DEM of the ground loss, and its ortho-textured ground mesh is drawn
  under the splats in the hybrid twin. The LAS is a 10 cm resampling of the same photos, so it adds geometry, not
  appearance.
- **Handheld LiDAR**: only as the alignment reference of the original blue_wall twin.

## 2. Key techniques

### 2a. 3DGRUT: Gaussian splatting as the visual layer

A Gaussian splatting scene is millions of small coloured, semi-transparent ellipsoids fitted to the photos by
differentiable rendering. Unlike the mesh twin, whose colours are point colours or a top-down ortho texture, the splats
reproduce what the camera saw: roof and façade texture, trees and thin structures, and view-dependent colour (spherical
harmonics), at real-time frame rates. We use NVIDIA's 3DGRUT with its 3DGUT renderer: it traces the distorted lens
model directly (unscented transform), so the 20 MP photos need no undistortion, and it exports a NuRec USDZ that
Isaac Sim renders as a volume next to the twin. **Limit**: the splats are a fuzzy volume, not a surface. They give no
collision, no physics, and no depth in Isaac Sim (NuRec volumes do not write the depth annotator), so physics,
collision and robot depth stay on the twin mesh / voxels; the splats are only what the cameras see.

### 2b. Densification: how many Gaussians, and where

The initial Gaussians come from the depth-map cloud (voxel 0.5 m): right place, too coarse for 3 cm photo texture.
Densification adds Gaussians where the photos are not yet explained and removes the ones that contribute nothing.
3DGRUT's MCMC strategy does this under a **fixed cap** (`--max-gaussians`): dead (low-opacity) Gaussians are
relocated to busy places and new ones are added until the cap. The cap is what makes the GPU budget predictable:
10 M Gaussians train in ~20 GB on the RTX 4090. Where it mattered:

- **Per site**: blue_wall 3 M (6 ha); education 10 M (18.5 ha, the most one run holds); campus would need ~34 M at the
  same density, so it is split into 2×2 tiles of 10 M each and merged (section 3.5).
- **Metric scenes (education, 2026-12-06)**: MCMC also perturbs dead Gaussians with noise scaled for a normalised
  scene. In metres the default sent them kilometres away and the scene collapsed at ~3.8 k steps;
  `strategy.perturb.noise_lr=5000` (100× lower) fixed it and is used for every run since.
- **GPU memory peaks (campus t01, 2026-12-07)**: at 10 M a heavy view can still exceed 24 GB (t01 ran out of memory
  at 22 k steps). `gs_tiles.py run` retrains a failed tile with a 0.8× cap (10 → 8 → 6.4 M).

### 2c. Ground at UGV height: DEM loss and hybrid ground

Near-nadir photos barely constrain depth, so the ground trains as a thick semi-transparent layer sunk under the
terrain: fine from the air, fog from a 2 m UGV camera. The DEM hinge loss (`--geo`) pushes Gaussians out from below the
twin's bare earth (sunken share 42 % → 6 % on blue_wall at −0.1 dB), but the ground still blurs at grazing angles
because the aerial texture has no more detail. The hybrid twin therefore removes the ground splats and lets the twin's
3 cm ortho ground mesh draw the terrain; splats draw only what stands on it. Details: sections 6–7.

### 2d. Floaters and noise (future work)

Remaining artefacts: needle-shaped floaters at site edges and around some buildings (seen from UAV height), Gaussians
drifting far outside the site (areas seen only at the edges of a few photos), and fog at low views where the photos say
little. Today only the far drift is handled, by cropping to the site bbox and a height band after training
(`gs_strip_ground.py --crop`, which also avoids the float16 overflow of the NuRec export). Next: prune by visibility
(Gaussians seen by too few training views) and by shape (very elongated or large ones), regularise scale / anisotropy
during training, and add a depth-distortion or surfel term so each ray ends on one surface (section 9).

## 3. Build steps

### 3.0 Prerequisites

- The site's LAS twin (README, Quick guideline 1–2): `configs/<site>.json`, `assets/twin/<site>/` (ground height and
  semantic grid), `data/<site>/cloud.npz`.
- 3DGRUT, once: `bash scripts/setup_3dgrut.sh` (`third_party/3dgrut/.venv`, CUDA 11.8, ~10 min). Keep
  `nvidia-ncore==19.9.3` (20.x dropped `CameraModel.from_parameters`).
- Envs: export in `umasslidar` (the only env with OpenEXR for the depth maps); training from any env (`train_gs.py`
  calls the 3DGRUT venv); post-processing with the 3DGRUT venv python; Isaac Sim in `umasstwin-isim`.

### 3.1 Export: photos + poses → COLMAP dataset (`export_gs_aerial.py`)

```bash
conda activate umasslidar
python scripts/export_gs_aerial.py --config configs/<site>.json --out data/gs/<site>_aerial \
    --chunk Set2/16 Set2/15 --voxel 0.5 --priors
```

Per chunk (`--chunk`, several allowed; default `Set2/15` = Region24):

1. Back-project the Metashape depth maps around the site (+`--margin`) into a cloud (`cloud_raw_<chunk>.npz`).
2. Estimate the chunk's constant shift onto the twin cloud (height first, then a ±4 m search; reference
   `data/<site>/points_sub20.npz` or `data/<site>/cloud.npz`). Chunks with no depth points over the site are skipped.
3. Pick the photos that see the site: ≥ `--min-cover` 15 % of the image on the site.

Then for the site:

- writes `sparse/0` (one FULL_OPENCV camera per chunk sensor; Metashape p1/p2 swapped to OpenCV), `images/`,
  `images_2/`, `images_4/` (several chunks: `<Region>_<label>.JPG`, since DJI labels repeat across regions);
- initial points: the shifted depth-map clouds, voxel-reduced (`--voxel`);
- `--priors`: `dem.npz` (twin bare earth, `--dem-offset`) and `priors_<f>/` (MVS depth + multi-view confidence per
  photo, section 6);
- checks printed / drawn: shift and NN median per chunk, the median gap between two chunks' clouds where they overlap
  (< ~0.3 m, else a chunk is off), and `check_projection.jpg` (points drawn into photos: building outlines must
  coincide).

### 3.2 Train (`train_gs.py`)

```bash
python scripts/train_gs.py data/gs/<site>_aerial --name <run> --geo --iters 90000 --max-gaussians 10000000 \
    -- strategy.perturb.noise_lr=5000          # anything after -- is a 3DGRUT Hydra override
```

- 3DGUT + MCMC at 1/4 image resolution (1368×912), every 8th photo held out.
- `--geo` runs `scripts/gs_geo_train.py` (a `Trainer3DGRUT` subclass): DEM hinge on by default, MVS depth / opacity
  terms with `-- +geo.depth=1.0 +geo.opaque=0.05`.
- Iterations: about 110–160 visits per photo (blue_wall 30 k / 188 photos, education 90 k / 821).
- Output `data/gs/runs/<run>/<dataset>-<time>/`: `ckpt_last.pt`, `export_last_nurec.usdz`, `metrics.json`,
  `ours_<iters>/renders/`. Intermediate checkpoints (`ours_*/ckpt_*.pt`, ~7 GB each) can be deleted.

### 3.3 Post-process and export (`gs_strip_ground.py`, 3DGRUT venv)

```bash
PY=third_party/3dgrut/.venv/bin/python
# crop: Gaussians over the site bbox (+20 m) and in a height band; removes far drift and float16 overflow
$PY scripts/gs_strip_ground.py <run>/ckpt_last.pt --crop configs/<site>.json --out <run>/export_crop_nurec.usdz
# hybrid: also drop the splats on ground cells of the twin, below its ground + 0.5 m
$PY scripts/gs_strip_ground.py <run>/ckpt_last.pt --crop configs/<site>.json --twin <site> \
    --out <run>/export_hybrid_nurec.usdz
```

`--offset DX DY DZ` places splats trained in another twin's frame (blue_wall → blue_wall_ee, section 7).

### 3.4 Use in Isaac Sim

```bash
conda activate umasstwin-isim
python scripts/isim/replay_trajectories.py <mission> --variant lite --headless --record --record-chase --speed 30 \
    --gs <run>/export_hybrid_nurec.usdz --gs-twin ground
python scripts/isim/run_fleet.py --plan plans/<site>/<plan>/plan.json --headless --record-all \
    --gs <run>/export_crop_nurec.usdz
```

- `stage.add_gaussians` loads the USDZ as a NuRec volume, sets its transform to identity (section 8) and hides the
  twin's visual tiles; physics and collision stay on the twin.
- `--gs-twin ground` keeps the twin's ortho ground tiles visible (use with the hybrid USDZ).
- Robot depth images come from the twin mesh only: NuRec volumes do not write the depth annotator.

### 3.5 Large sites: tiles (`gs_tiles.py`)

```bash
conda activate umasslidar
python scripts/gs_tiles.py split --config configs/campus.json --grid 2 2 --overlap 50 \
    --chunk Set2/14 Set2/15 Set2/10 --out data/gs/campus_tiles
python scripts/gs_tiles.py run data/gs/campus_tiles                                   # export + train every tile
third_party/3dgrut/.venv/bin/python scripts/gs_tiles.py merge data/gs/campus_tiles    # -> data/gs/runs/campus_merged
```

1. **split**: the site polygon (a rotated rectangle) → grid of tiles. Tile = core (the part it keeps) + `--overlap`
   (trained, then dropped). The shift of every chunk is measured once on the whole site (`export_gs_aerial.py
   --align-only`, whole-site depth-map clouds cached in `<out>/align/`), so all tiles share one frame. Writes
   `<tile>.json` (a site config with the tile's rectangles and the fixed shifts), `tiles.json`, `tiles.png`.
2. **run**: per tile, `export_gs_aerial.py` with the cached clouds (`--cloud-cache`) and the given shifts; photos
   chosen by coverage of the tile **core**, so photos over a seam go to both neighbours; initial points in the
   training rectangle + 20 m. Then `train_gs.py --geo` with iterations = 110 × photos, clipped to 60–120 k. Tiles that
   already have a `ckpt_last.pt` are skipped, so `run` resumes after a failure.
3. **merge**: from each tile keep the Gaussians whose centre lies in its core and in the height band. Cores partition
   the site: no duplicates, and a Gaussian next to a core edge was trained with its neighbours present, so the cut
   leaves no hole. One checkpoint → crop and hybrid USDZ (`gs_strip_ground.py`).

Seam risks: exposure differences between tiles and large Gaussians that cross a seam (kept by centre). Checks: hold-out
PSNR per tile, stills along each seam from UAV and UGV height.

### 3.6 RTK region (`export_gs_rtk.py`)

Region08_09_10_15_16 (Mavic 3E, 1,386 nadir photos, RTK fixed ~1 cm) has no Metashape project. Its positions are
ground truth but the orientations are only nominal gimbal angles, so one SfM is run: pycolmap SIFT on CPU, spatial
matching, incremental mapping with the RTK positions as priors and the DJI factory lens fixed, then a global BA for
focal / principal point; the result is shifted into the site's LAS frame.

```bash
conda activate umasstwin
python scripts/select_region.py --name north_village --bbox 702660 4697340 702990 4697670     # LAS crop (+40 m)
python scripts/export_gs_rtk.py --name north_village --bbox 702700 4697380 702950 4697630 \
    --las data/sites/north_village.las --out data/gs/north_village_rtk
python scripts/train_gs.py data/gs/north_village_rtk --name nv_rtk_f4
```

Gotchas: COLMAP's image reader writes EXIF GPS pose priors (cleared before writing the RTK ones); refining the lens on
the 2-image init pair diverges (lens fixed during mapping); CPU SIFT holds one 20 MP photo per thread (`--threads 6`;
32 threads ran out of RAM).

## 4. Results per site

Sizing reference: blue_wall 6.1 ha, 188 photos, 3 M Gaussians at the cap ≈ 0.5 M per ha. One RTX 4090 (24 GB) trains
~10 M Gaussians (~20 GB). Each run takes 6–15 GB of disk (checkpoint, renders, USDZ).

### blue_wall (6.1 ha, Set2/15 Region24)

- Baseline `bw_aerial_f4` (2026-12-05, run folder deleted 2026-12-07): 188 photos at 1368×912, 3 M Gaussians, ~40 min;
  hold-out PSNR 23.9 / SSIM 0.80 / LPIPS 0.27. Aerial → LiDAR shift (−3.33, −4.767, −28.519) m, LiDAR NN median
  0.15 m. Sharp from the photo altitude (~150 m); at 40 m façades smear, at 2 m (UGV) the ground and walls melt.
- With the DEM hinge (`bw_geo_below`, kept): sunken ground 42 % → 6 % at −0.1 dB (section 6).
- In Isaac Sim (`plans/blue_wall/gs_demo`, UAV at 25 m AGL): both robots REACHED with PhysX; 84 s simulated in 546 s
  with 5 cameras (about 4× the mesh-only render time). The top view looks like the photos, the UGV views are blurred,
  robot depth is empty with splats only.
- Hybrid twin `blue_wall_ee` (section 7): clean ortho ground at UGV level, splat buildings.

### north_village (RTK region)

117/117 photos registered, 1.19 px reprojection; SfM camera centres vs RTK RMSE 14 cm horizontal / 9 cm vertical.
RTK → Airborne.las shift (−0.24, −0.19, +27.87) m: the XMP AbsoluteAltitude is ellipsoidal, the EE2023
photogrammetry heights are about orthometric (geoid −28.6 m here). Run `nv_rtk_f4` kept.

### education (18.5 ha, one run, two chunks)

```bash
conda activate umasslidar
python scripts/export_gs_aerial.py --config configs/education.json --out data/gs/education_aerial \
    --chunk Set2/16 Set2/15 --voxel 0.5 --priors
python scripts/train_gs.py data/gs/education_aerial --name edu_geo_n5k --geo --iters 90000 --max-gaussians 10000000 \
    -- strategy.perturb.noise_lr=5000
third_party/3dgrut/.venv/bin/python scripts/gs_strip_ground.py data/gs/runs/edu_geo_n5k/<run>/ckpt_last.pt \
    --crop configs/education.json --twin education --out data/gs/runs/edu_geo_n5k/<run>/export_hybrid_nurec.usdz
```

- Chunks: Region23 (701 photos) + Region24 (120). Shifts Region23 (−0.01, 0.01, 0.20), Region24 (−0.01, 0.21, 0.06),
  NN median 0.18–0.21 m; Region23 ~ Region24 gap 0.20 m over 12 ha.
- **Set1/41 left out**: shift (−0.72, −1.52, 0.16) and a 0.8–1.0 m gap to Region23 both ways (Set2 pairs: 0.26–0.28 m)
  — a different Metashape project, aligned to the same LAS only on the forest edge it shares. Its 65 photos (7 %,
  mostly the site's edge) would risk doubled surfaces.
- 821 photos, 7.4 M initial points at voxel 0.5 m (0.4 m gave 12.6 M, more than the cap).
- **MCMC noise has to be lowered for metric scenes.** 3DGRUT perturbs low-opacity Gaussians by
  `noise_lr (5e5) × position lr × scene extent × covariance`, which assumes a normalised scene. In metres (scene extent
  271; blue_wall 131) the dead Gaussians random-walk kilometres: the scene collapsed at ~3.8 k steps (no Gaussian left
  over the site at 7 k) with and without the DEM hinge. With `strategy.perturb.noise_lr=5000` (100× lower) at 7 k,
  93 % of the opaque Gaussians are over the site, 3 % below the DEM.
- Result `edu_geo_n5k` (90 k steps in 2 h 36 min, 10 M Gaussians): hold-out (103 photos) PSNR **18.9**, SSIM 0.46,
  LPIPS 0.54; train L1 0.03. Not a pose problem (photo edges line up with the renders on the worst frames too). Views
  ≥ 75 % over the site average 19.4 dB, mostly-outside views 16–17.5 dB; the worst are bare April forest, glare on
  the solar canopies and oblique views across the site edge; nadir views over buildings reach 21–25 dB.
- Export: crop keeps 8.81 M of 10 M (6,563 beyond float16), USDZ 1.18 → 1.04 GB; hybrid removes 2.89 M ground splats,
  keeps 5.93 M, 0.70 GB.
- Isaac Sim (`outputs/gs_edu_isim_stills.jpg`): from UAV height the splats look better than the mesh twin (roofs,
  trees), with needle-shaped floaters at the site edges; at UGV height fog and needles.
- Replay `education_15tasks_9601001` (1152 frames in ~5 min, `outputs/replay/education_gs_x30/`,
  `education_gs_hybrid_x30/`): the plain crop shows black, blocky near ground from 2–3 m and an arc where the sky dome
  (radius 400 m) hides the splats; the hybrid twin (`--gs-twin ground`) gives clean ortho ground under the UGVs and
  splat buildings / trees around them. **Use the hybrid USDZ for anything with UGV cameras.**

### campus (69 ha, 2×2 tiles) — in progress

- Chunks Set2/14 Region25, Set2/15 Region24, Set2/10 Region26. Whole-site shifts: Region25 (−0.044, −0.028, −0.04),
  Region24 (0.182, 0.03, −0.027), Region26 (0.001, 0.05, 0.073); NN median 0.17–0.20 m. Gaps Region25 ~ Region24
  0.21 m over 21.5 ha, Region25 ~ Region26 0.16 m over 24.1 ha.
- Tiles: core 426 × 407 m (17.3 ha), training 526 × 507 m (overlap 50 m), along the polygon's axes (~18°).
- Photos per tile core (≥ 15 % cover): t00 362 (Region25 270, Region26 92), t01 145 (Region25 74, Region24 71),
  t10 548, t11 604. No processed chunk covers the west tile t01 except the edges of Region24 / 25, so it is the
  weakest tile.
- t00: 60 k steps in 2.1 h, 10 M Gaussians, hold-out PSNR **21.5**, SSIM 0.71, LPIPS 0.30. Merge / export dry run on
  t00 alone: 7.61 M in the core; crop USDZ 0.90 GB; hybrid 3.03 M (4.57 M ground splats removed), 0.36 GB. Expected
  for all four: ~30 M (crop), ~12 M (hybrid).
- Isaac Sim: campus needs the `lite` twin; whether ~12 M splats fit next to it in 24 GB is checked at replay
  (fallback: one USDZ per tile, or a floater filter).

## 5. Disk and runs kept

Kept (2026-12-07): `bw_geo_below`, `nv_rtk_f4`, `edu_geo_n5k`, `campus_t*`. Deleted for disk: `bw_aerial_f4`,
`bw_geo_full`, `edu_geo`, `edu_nogeo_probe`, all intermediate `ours_7000` / `ours_30000` checkpoints.
`data/gs/campus_tiles/align/` holds the whole-campus depth-map clouds (6.5 GB) reused by every tile.

## 6. Design notes: fog at ground level and the geometric losses

### 6.1 The problem

Splats trained on the aerial photos look like the photos from the flight altitude, but a UGV camera (2 m) sees fog.
Measured on blue_wall (`bw_aerial_f4`, heights relative to the bare-earth DEM, optical depth `-log(1-α)` of the
Gaussians over ground cells):

| | share of the optical depth |
|---|---|
| below the ground (< −0.3 m) | **42 %** (median 2.3 m deep, down to −20 m) |
| at the surface (±0.3 m) | 54 % |
| 0.3–2 m above (where a UGV camera looks through) | 4 % |
| ground cells with no surface layer at all | 27 % |

So the fog is not floaters in the air: the ground is a thick, semi-transparent volume sunk under the terrain. Near-
nadir photos barely constrain depth along the rays, so spreading a surface over several depths reproduces the photos
as well as one opaque layer does (a null space of the photometric loss); seen from 2 m, the layers misalign.

Moving the sunken Gaussians onto the DEM after training (no re-optimization) made it worse from above (blotches): the
colours were fitted to the layered configuration. The constraint has to be in the optimization.

### 6.2 What the EE2023 point cloud can and cannot give

`Airborne.las` and the Metashape depth maps are multi-view stereo from the **same photos**, not an independent sensor.
What they add is MVS's **one opaque surface per ray** assumption, exactly the prior photometric splatting lacks. They
inherit the photos' blind spots (façades, under eaves and canopy), blob leafless branches, and carry ~10 cm noise.
Hence: weak, confidence-weighted priors that switch off where MVS is unreliable, plus one prior that does not depend
on MVS at all.

Priors written by `export_gs_aerial.py --priors` (`umass_lidar/gs_priors.py`):

- `priors_<f>/<photo>.npz`: the photo's own Metashape depth map (undistorted pinhole, 1/8 resolution) resampled onto
  the distorted training grid (Metashape lens inverted per pixel) as distance along the pixel ray, and a confidence =
  number of the 8 nearest cameras whose depth map agrees within 1 % (2 agreeing = fully confident). blue_wall: 83 % of
  the pixels have a depth, 67 % are confident; low on walls, roof edges and water.
- `dem.npz`: the bare-earth ground of the site twin (`assets/twin/<site>/ground`). blue_wall's twin ground is the 2026
  LiDAR, measured 0.11 m above the 2023 photogrammetry ground (snow), so `--dem-offset 0.11`.

### 6.3 Where the losses go in 3DGRUT

```
train.py (hydra) → Trainer3DGRUT                       threedgrut/trainer.py
  dataset       ColmapDataset: one full photo per step   threedgrut/datasets/dataset_colmap.py
  model         MixtureOfGaussians: positions, rotation, scale, density (opacity), SH features
  renderer      3DGUT tracer (unscented transform, distorted cameras) → pred_features (RGB), pred_opacity (Σ w),
                pred_dist (Σ w·t, differentiable)
  strategy      MCMC: relocate dead (low-opacity) Gaussians, add up to max_n_gaussians, positional noise
  run_train_iter → model forward → get_losses() → backward → strategy → optimizer
  get_losses    L1 + SSIM (+ opacity / scale regularisers)          ← our hook
```

We do not edit 3DGRUT. `scripts/gs_geo_train.py` subclasses `Trainer3DGRUT` and overrides `run_train_iter` (marks
training steps, records the step) and `get_losses` (adds the geometric terms to `total_loss`, logged as
`loss/geo_*/train` and printed as `GEO step ...` every 500 steps; the photo's depth prior is found from
`batch.frame_idx`).

| term | formula | where it acts | why |
|---|---|---|---|
| `below` | Σᵢ αᵢ · max(0, DEM(xᵢ, yᵢ) − zᵢ − τ) / N | Gaussian positions + opacity, no rendering | nothing exists below bare earth (no MVS needed); low opacity there lets MCMC relocate them. τ = 0.3 m |
| `depth` | Σₚ cₚ · huber(log(Dₚ/αₚ) − log(D_mvs,ₚ)) / Σ cₚ | rendered `pred_dist / pred_opacity` | puts the single surface at the MVS depth; α detached in the ratio, pixels with α < 0.05 skipped, weight decays 1 → 0.3 |
| `opaque` | Σₚ cₚ · (1 − αₚ) / Σ cₚ | rendered `pred_opacity` | where MVS saw a surface, the ray must end there |

Defaults: `+geo.below=0.1 +geo.tau=0.3`, depth and opaque off (`+geo.depth=1.0 +geo.depth_end=0.3 +geo.delta=0.003
+geo.opaque=0.05` was the full run; 0 switches a term off).

Not included: depth distortion (needs per-ray weight moments from the CUDA kernel), surfels / normal consistency
(normals not returned by 3DGRUT yet), free-space carving (needs independent rays such as LiDAR).

### 6.4 Experiments (blue_wall, 1368×912, 30 k iterations, 188 photos)

| run | PSNR | SSIM | LPIPS | below | surface | 0.3–2 m | no surface | > 1 km |
|---|---|---|---|---|---|---|---|---|
| `bw_aerial_f4` (photometric only) | 23.86 | 0.800 | 0.268 | 42 % | 54 % | 4 % | 27 % | 292,261 |
| `bw_geo_below` (DEM hinge only) | 23.77 | 0.790 | 0.288 | **6 %** | **89 %** | 6 % | 19 % | 444,829 |
| `bw_geo_full` (below + depth + opaque) | 23.28 | 0.772 | 0.307 | 9 % | 85 % | 6 % | 20 % | 337,054 |

- The DEM hinge alone does almost all of it, at −0.1 dB, with no rendering and no MVS.
- The MVS depth and opacity terms are slightly worse on both counts and smear the base of tall buildings (MVS is
  least reliable at walls and roof edges): kept as an option, off by default.
- Ground-level views improve only modestly: with the geometry fixed, what remains is the aerial texture itself (3–5 cm
  pixels at grazing angles) and the unseen façades — missing information, hence the hybrid ground.
- Far Gaussians (> 1 km) grow in the geo runs (nothing constrains them outside the DEM): removed by `--crop`.

## 7. Design notes: hybrid ground

The terrain from the twin's ortho-textured ground mesh, the splats only for what stands on it. The mesh has to come
from the same 2023 data. blue_wall's original twin is the 2026 handheld LiDAR, so it got a second twin from
Airborne.las + the EE2023 ortho (`blue_wall_ee`); education and campus are LAS twins already, so their splats are
trained in the twin's own frame and need no offset.

```bash
conda activate umasstwin
python scripts/select_region.py --name blue_wall_ee --bbox 703419.64 4696094.38 703663.64 4696364.38
python scripts/build_twin_site.py --las data/sites/blue_wall_ee.las && python scripts/build_collision.py --config configs/blue_wall_ee.json
# splats of bw_geo_below without the ground: ground cells of blue_wall_ee, below its ground + 0.5 m (689k of 3 M)
third_party/3dgrut/.venv/bin/python scripts/gs_strip_ground.py <run>/ckpt_last.pt --twin blue_wall_ee \
    --offset 8.385 9.736 12.596 --out <run>/export_hybrid_nurec.usdz
conda activate umasstwin-isim
python scripts/isim/run_fleet.py --plan plans/blue_wall_ee/gs_demo/plan.json --headless --record-all \
    --gs <run>/export_hybrid_nurec.usdz --gs-twin ground --gs-offset 8.385 9.736 12.596
```

- Offset (splats' blue_wall frame → blue_wall_ee frame) = origin difference − the aerial → LiDAR shift, refined by
  aligning the Metashape cloud to the Airborne.las crop (5 cm residual).
- Result: at 2 m the foreground is clean ortho ground with sharp kerbs and steps instead of smeared splats. The mesh
  twin's own buildings are poor (holes, blotchy façades), the splats' are much better: ground = mesh, everything above
  = splats. The ortho ground is still a top-down texture (blurred at grazing angles, no kerb relief), but not foggy.
- Physics and collision run on the mesh of the same twin, so what the robot sees and what it touches agree. Depth
  comes back where the mesh is drawn (UGV depth 52 % valid vs 0 % with splats only); splat buildings still have none.

## 8. Known issues

- **NuRec volume transform**: the export adds a "normalizing" transform that assumes the cameras' mean down vector is
  world down, wrong for the −65° oblique photos; `stage.add_gaussians` sets the Volume's `xformOp:transform` to
  identity, after which the splats sit exactly in the twin frame. (The NuRec path ignores the export script's
  `--no-transform`; the training override `export_usd.apply_normalizing_transform=false` controls it.)
- Positions are stored as float16 in NuRec: thousands of drifting Gaussians overflow without `--crop`.
- Robot depth images are empty where only splats are drawn (NuRec volumes do not write the depth annotator).
- Render time with splats is about 4× the mesh twin (5 cameras).
- The sky dome (radius 400 m around the site) can hide splats beyond it from low views (an arc in the education
  replay).
- Needle-shaped floaters at site edges and around some buildings, seen from UAV height.

## 9. Plan

1. **Campus**: finish the tiles, merge, check the seams, replay with the hybrid USDZ on the lite twin.
2. **Hybrid ground per semantic class**: strip by a height band per class instead of ground cells only.
   **Floaters** (2d): prune by visibility (seen by too few training views) and by shape (needles, very large
   Gaussians), scale / anisotropy regularisation during training.
3. **Surface representation**: surfel kernel + depth distortion / normal consistency (CUDA work), mesh extraction from
   the splats for collision that matches what is seen.
4. **Ground-level detail**: generative priors for views far from the flight altitude (ProDiG, DPGS, Difix3D+), and
   post-processing of the simulator video (Cosmos-Transfer) where photorealism matters more than consistency.
5. **Evaluation with real ground truth**: blue_wall has the RSS2027 handheld photos and LiDAR in the same frame;
   aerial-trained splats can be scored at ground level against them (static regions, 2023 vs 2026 caveat).
