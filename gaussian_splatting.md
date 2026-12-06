# Gaussian Splatting Twins from EE2023 Aerial Photos (plan and design)

Photoreal visuals for the simulator twins, trained with NVIDIA [3DGRUT](https://github.com/nv-tlabs/3dgrut) from the
EE2023 drone photos and rendered in Isaac Sim (NuRec USDZ). Physics / collision stay on the twin mesh or voxels.
How to run it: [README.md](README.md#4g-gaussian-splatting-from-the-ee2023-aerial-photos-3dgrut). This page explains
why the pipeline looks the way it does, where our geometric losses sit in 3DGRUT, and what is next.

```
EE2023 photos + GT poses ─┬─ Metashape regions (GCP-adjusted poses) ── export_gs_aerial.py ─┐
                          └─ RTK region (Mavic 3E, ~1 cm) ── SfM with RTK priors ── export_gs_rtk.py ─┤
                                                                                                       ▼
                         COLMAP dataset (FULL_OPENCV, twin frame) + priors_<f>/ (MVS depth, confidence) + dem.npz
                                                                                                       ▼
            train_gs.py ── 3DGRUT (3DGUT + MCMC) ── [--geo: scripts/gs_geo_train.py adds geometric losses]
                                                                                                       ▼
             export_last_nurec.usdz ── Isaac Sim: stage.add_gaussians() = visuals, twin mesh = physics
```

## 1. The problem: fog at ground level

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
colours were fitted to the layered configuration. Geometry and appearance are entangled, and the error is per Gaussian
(millions of degrees of freedom, no correspondences), unlike the global offsets that registration fixes (those are
already handled: aerial → twin shift, RTK → LAS shift). The constraint has to be in the optimization.

## 2. What the EE2023 point cloud can and cannot give

`Airborne.las` and the Metashape depth maps are multi-view stereo from the **same photos**, not an independent sensor
(unlike the RSS2027 handheld LiDAR). What they add is MVS's **one opaque surface per ray** assumption (winner-take-all
depth + smoothing + multi-view filtering), exactly the prior photometric splatting lacks. They inherit the photos'
blind spots (façades, under eaves and canopy), blob leafless branches, and carry ~10 cm noise. Hence: weak,
confidence-weighted priors that switch off where MVS is unreliable, plus one prior that does not depend on MVS at all.

Priors written by `export_gs_aerial.py --priors` (`umass_lidar/gs_priors.py`):

- `priors_<f>/<photo>.npz`: the photo's own Metashape depth map (undistorted pinhole, 1/8 resolution) resampled onto
  the distorted training grid (Metashape lens inverted per pixel) as distance along the pixel ray, and a confidence =
  number of the 8 nearest cameras whose depth map agrees within 1 % (2 agreeing = fully confident). blue_wall: 83 % of
  the pixels have a depth, 67 % are confident; low on walls, roof edges and water. The agreement where views overlap
  is ~0.05 % of the depth.
- `dem.npz`: the bare-earth ground of the site twin (`assets/twin/<site>/ground`). blue_wall's twin ground is the 2026
  LiDAR, measured 0.11 m above the 2023 photogrammetry ground (snow), so `--dem-offset 0.11`.

## 3. Where the losses go in 3DGRUT

3DGRUT training (`third_party/3dgrut`, pinned commit in `scripts/setup_3dgrut.sh`):

```
train.py (hydra) → Trainer3DGRUT                       threedgrut/trainer.py
  dataset       ColmapDataset: one full photo per step   threedgrut/datasets/dataset_colmap.py
  model         MixtureOfGaussians: positions, rotation, scale, density (opacity), SH features
  renderer      3DGUT tracer (unscented transform, distorted cameras) → pred_features (RGB), pred_opacity (Σ w),
                pred_dist (Σ w·t, differentiable: gaussianParticles.cuh accumulates hitT·weight)
  strategy      MCMC: relocate dead (low-opacity) Gaussians, add up to max_n_gaussians, positional noise
  run_train_iter → model forward → get_losses() → backward → strategy → optimizer
  get_losses    L1 + SSIM (+ opacity / scale regularisers)          ← our hook
```

We do not edit 3DGRUT. `scripts/gs_geo_train.py` subclasses `Trainer3DGRUT` (run by `train_gs.py --geo` in the 3DGRUT
venv) and overrides two methods:

- `run_train_iter`: marks the step as training (validation also calls `get_losses`) and records the step number.
- `get_losses`: calls the original, then adds the geometric terms to `total_loss` (logged as `loss/geo_*/train` in
  TensorBoard and printed as `GEO step ...` every 500 steps). The current photo comes from `batch.frame_idx` →
  `train_dataset.image_paths`, which selects its depth prior.

| term | formula | where it acts | why |
|---|---|---|---|
| `below` | Σᵢ αᵢ · max(0, DEM(xᵢ, yᵢ) − zᵢ − τ) / N | Gaussian positions + opacity, no rendering | Nothing exists below bare earth (no MVS needed). Directly targets the sunken ground; low opacity there lets MCMC relocate them. τ = 0.3 m |
| `depth` | Σₚ cₚ · huber(log(Dₚ/αₚ) − log(D_mvs,ₚ)) / Σ cₚ | rendered `pred_dist / pred_opacity` per pixel | Puts the single surface at the MVS depth. Log depth: relative error at 100–200 m. α detached in the ratio; pixels with α < 0.05 skipped; weight decays 1 → 0.3 so late training is photometric |
| `opaque` | Σₚ cₚ · (1 − αₚ) / Σ cₚ | rendered `pred_opacity` | Where MVS saw a surface, the ray must end there (single opaque surface) |

Defaults: `+geo.below=0.1 +geo.tau=0.3`, depth and opaque off (`+geo.depth=1.0 +geo.depth_end=0.3 +geo.delta=0.003
+geo.opaque=0.05` was the full run; Hydra overrides after `--`, 0 switches a term off). At step 0 on blue_wall they are 0.034 / 0.015 / 0.046 against a
photometric loss of 0.55; the photometric loss drops to ~0.05 late in training, where the geometric terms matter.

Not in the baseline (and why):

- **Depth distortion** (Σ wᵢwⱼ|tᵢ − tⱼ|, Mip-NeRF 360 / 2DGS): the strongest "one surface per ray" loss, but it needs
  per-ray weight moments from the CUDA kernel; `opaque` + `depth` approximate it from the two moments 3DGUT returns.
- **Surfels / normal consistency** (2DGS, PGSR): 3DGRUT has a surfel kernel flag; normals are not returned yet.
- **Free-space carving**: needs independent rays (LiDAR); for MVS it would repeat the depth term.

## 4. Experiments (blue_wall, 1368×912, 30k iterations, 188 photos, every 8th held out)

Fog metric = shares of the ground cells' optical depth below / at / above the surface, ground cells without a surface
layer, Gaussians farther than 1 km.

| run | PSNR | SSIM | LPIPS | below | surface | 0.3–2 m | no surface | > 1 km |
|---|---|---|---|---|---|---|---|---|
| `bw_aerial_f4` (photometric only) | 23.86 | 0.800 | 0.268 | 42 % | 54 % | 4 % | 27 % | 292,261 |
| `bw_geo_below` (DEM hinge only) | 23.77 | 0.790 | 0.288 | **6 %** | **89 %** | 6 % | 19 % | 444,829 |
| `bw_geo_full` (below + depth + opaque) | 23.28 | 0.772 | 0.307 | 9 % | 85 % | 6 % | 20 % | 337,054 |

Findings (2026-12-06):

- **The DEM hinge alone does almost all of it**: the sunken share drops 42 % → 6 % and the surface layer holds 89 % of
  the ground's optical depth, at −0.1 dB on the aerial hold-out. It needs no rendering and no MVS, only a bare-earth
  height grid.
- Adding the MVS depth and opacity terms is slightly worse on both counts (−0.6 dB, 9 % sunken) and, in the 40 m view,
  smears the base of the tall building: MVS depth is least reliable exactly at walls and roof edges, and the weights
  (depth 1.0 → 0.3) are untuned. Kept as an option, off by default for now is the safer choice.
- **Ground-level views improve only modestly** (Isaac Sim, 2 m): fewer streaks in the foreground, but the ground stays
  blurred. With the geometry fixed, what remains is the aerial texture itself (3–5 cm pixels seen at grazing angles)
  and the unseen façades, i.e. missing information rather than misplaced Gaussians: plan items 2 and 4.
- Gaussians farther than 1 km grow in both geo runs (outside the DEM, nothing constrains them); a far-field crop or
  the same hinge on a larger DEM is the next small fix.

### Hybrid ground (2026-12-06)

The terrain from the twin's ortho-textured ground mesh, the splats only for what stands on it. The mesh has to come
from the same 2023 data, so blue_wall got a second twin from Airborne.las + the EE2023 ortho (`blue_wall_ee`):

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
  aligning the Metashape cloud to the Airborne.las crop (5 cm residual, NN median 0.19 m): Airborne.las and the
  chunk the splats came from agree.
- Result (Isaac Sim, same views): at 2 m the foreground is clean ortho ground with sharp kerbs and steps instead of
  smeared splats; at 40 m lawn edges and paths are straight. The 2023 mesh twin's own buildings are poor (holes,
  blotchy façades), the splats' are much better, so the split is right: ground = mesh, everything above = splats.
  The ortho ground is still a top-down texture (blurred at grazing angles, no kerb relief), but no longer foggy, and
  its depth / collision are the twin's.
- Physics and collision run on the 2023 mesh of the same twin, so what the robot sees and what it touches agree.
  run_fleet demo (`plans/blue_wall_ee/gs_demo`, `outputs/isim_gs_hybrid_demo/`): both robots REACHED; the UGV drives
  on a crisp paved plaza (tile grid visible in the chase view) instead of fog, buildings come from the splats.
- Depth comes back where the mesh is drawn: UGV depth images 52 % valid (ground), 0 % with splats only. Splat parts
  (buildings) still have no depth (NuRec), and the UAV's ground at 25 m AGL is beyond the D455 range anyway.

## 5. Known issues

- NuRec export adds a "normalizing" Volume transform that assumes the cameras' mean down vector is world down (wrong
  for oblique aerial photos); `stage.add_gaussians` sets it to identity on the stage.
- Positions are stored as float16 in NuRec: Gaussians beyond 65 km overflow (thousands drift that far).
- In Isaac Sim the robot depth images are empty with `--gs` (NuRec volumes do not write the depth annotator).
- Render time with splats is about 4× the mesh twin (5 cameras).

## 6. Plan

1. **Geometric baseline** (this page, done on blue_wall): the DEM hinge is the keeper; tune or drop the MVS depth
   term. Then the RTK region (North Village), where the DEM comes from the Airborne.las crop.
2. **Hybrid ground** (done on blue_wall_ee): the twin's 3 cm ortho ground mesh for the terrain, splats only above it.
   Next: train the splats directly in the EE twin's frame (no offset) and strip by a height band per semantic class.
3. **Surface representation**: surfel kernel + depth distortion / normal consistency (CUDA work), mesh extraction from
   the splats for collision that matches what is seen.
4. **Ground-level detail**: generative priors for views far from the flight altitude (ProDiG, DPGS, Difix3D+), and
   post-processing of the simulator video (Cosmos-Transfer) where photorealism matters more than consistency.
5. **Evaluation with real ground truth**: blue_wall has the RSS2027 handheld photos and LiDAR in the same frame;
   aerial-trained splats can be scored at ground level against them (static regions, 2023 vs 2026 caveat). This, and
   simulator-oriented metrics (sensor depth error, visual/collision consistency), is where a research contribution
   could be; the losses above alone are good engineering on known ideas (ARSGaussian, LI-GS, DN-Splatter).
