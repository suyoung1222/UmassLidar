# UMass Campus Orthomosaic Dataset

Project page: [Mapping the UMass Amherst Campus Using UAS Aerial Imagery (2023)](https://websites.umass.edu/trimble-tech-lab/projects/mapping-the-umass-amherst-campus-using-uas-aerial-imagery-2023/), UMass Trimble Technology Lab.

The campus was surveyed in April 2023 with DJI Mavic 2 Pro drones, plus a Mavic 3 Enterprise RTK for one subregion. They flew about 122 m (400 ft) above ground, and the area was split into subregions of roughly 600 × 600 m, each flown with about 75 % side overlap. Ground control points were surveyed with Trimble R10 RTK GNSS on manhole covers and temporary targets. The images were processed in Agisoft Metashape one subregion (chunk) at a time:
- Structure-from-Motion matched features between overlapping images. A bundle adjustment then estimated every camera pose together with one self-calibrated lens model (f, cx, cy, k1–k3, p1, p2).
- The model was georeferenced with the ground control points, not with the onboard GPS.
- Multi-view stereo depth maps (1/8 image resolution, depth filtering off) were fused into a coloured dense point cloud, sampled every 0.1 m.

The subregion chunks were aligned to each other in their overlaps and merged, and the whole-campus cloud was exported to LAS (UTM 18N). The DEM and the 3 cm orthomosaic are products derived from this reconstruction, not inputs to it. The cloud is therefore photogrammetric, not LiDAR. It has no points where no image saw the surface (façades, eaves, under canopy) and about 10 cm of surface noise.

- `All_Campus_Aerial_Survey_Spring2023.qgz`: QGIS project of the flight planning (subregions with 40 m buffers, launch locations, GCP layers). The layer files it references are not included.
- `AlignedChunksViaPointClouds/transects.shp`: two ~70 m profile lines, most likely used to check the alignment (registration offset) between the processed chunks.

## Download and files (`Airborne.las`, EE2023)
All-campus UAS (drone) aerial survey, Spring 2023. Sensors: DJI drone cameras only (Mavic 2 Pro, Mavic 3 Enterprise),
processed with Agisoft Metashape. **This is photogrammetry, not LiDAR**: `Airborne.las` is the dense point cloud
Metashape computed from the photos (RGB + normals, no intensity, no classification).

Two folders on Google Drive, both under `~/mydata/worldmodel/rss2027/EE2023/` on this machine, plus `~/Desktop/Airborne.las`.

**(a) Final products** — `AllCampus_Spring2023_Edits_v3/` (https://drive.google.com/drive/folders/1doCya4EbVbIss1Bv_Kyq4bfK6yQioaXi)

```bash
Point Cloud/AllCampusUAS_PointCloud_Spring2023.las   20.5 GB, 707.5 M points, Metashape export (2023-12)
    LAS 1.2 point format 2, UTM 18N metres, RGB + normals; extent 4.9 × 5.0 km, z −252 ... 404 m (outliers included)
~/Desktop/Airborne.las                               20.5 GB, 705.9 M points, 4.0 × 3.8 km, about 92 pts/m²
    the same cloud re-exported from QT Modeler (2025-07) with the outliers removed (z −3 ... 206 m). This is the
    default input of select_region.py / las_overview.py and the source of every "site" twin (pond, library, ...)
Ortho Tiles/*.tif                                    36 GB, 23 tiles (a16 ... e20), about 945 × 640 m each
    3-band orthomosaic, 0.1008 ft (≈ 3 cm) per pixel, EPSG:2249 (NAD83 Massachusetts Mainland, US survey feet)
    build_twin_site.py colours the ground from these automatically when the folder exists (umass_lidar/ortho.py)
Orthomosaic/AllCampusUASOrtho_Spring2023.tif         105 GB, the same orthomosaic as one file (not used)
Orthomosaic/Ortho with Pyramids/                     3 identical 51.7 GB copies of a lower-level export (not used)
DEM/, DEM Tiles/                                     elevation raster, 0.403 ft (≈ 12 cm) per pixel, EPSG:2249 (not used)
Tiling Footprint Masks/mask_<tile>.gpkg              tile outlines (tiles are buffered 50 ft beyond them)
READ_ME.txt                                          product list and the two Drive links
```

**(b) Raw survey and Metashape projects** — `Aerial Images/`, `AlignedChunksViaPointClouds/`
(https://drive.google.com/drive/folders/1kBTbf2Wi2AtV4I8o0_BCfMtxHIy65xED)

```bash
Aerial Images/RegionXX/DJI_*.JPG   25 regions, 12,514 photos
    mostly Mavic 2 Pro (5472×3648, no RTK, altitude about 122 m), vertical (nadir) capture
    Region17/18/19/23/24/25/26/WEB are oblique captures (gimbal −65°)
    only Region08_09_10_15_16 is Mavic 3E + PPK files (.nav/.obs/Timestamp)
AlignedChunksViaPointClouds/
    *_SubregionSet_1.psx/.files   chunk 17(R29), 18(R22), 38(R36_37_38_44), 40/41 merged
    *_SubregionSet_2_*.psx/.files chunk 10(R26), 14(R25), 15(R24), 16(R23), 37–39 merged
      each chunk: chunk.zip/doc.xml (aligned camera poses, calibration, chunk→ECEF transform)
                0/depth_maps (EXR, 1/8 of the original resolution), dense_cloud (proprietary .oc3)
                point_cloud (tie points), merged chunks also have elevation (DEM)
    transects.shp, Set2_Chunks*.png (screenshots before/after GCP alignment)
```

Which twin pipeline uses what:

| Pipeline | Input | Result |
|---|---|---|
| `select_region.py` → `build_twin_site.py` (Quick guideline) | `Airborne.las` + (a) ortho tiles | any campus area up to 25 ha; ground from the 3 cm ortho, structures from point colours |
| `build_twin_aerial.py` | (b) photos + Metashape poses of one chunk | photos projected on the mesh, including walls where oblique photos exist; only the processed regions (22–26, 29, 36_37_38_44) |

# Handheld LiDAR Dataset

Session used by the handheld twin pipeline ([handheld_twin.md](handheld_twin.md)).

## Download and files (2026-03-07 snowy blue wall)
Sensors: Inertial Labs RESEPI + Hesai 32ch LiDAR + Sony a5100
Data (https://drive.google.com/drive/u/1/folders/1MhfiWRgno-qihtz96PdWmms9i4fMCdGZ):
2026-03-07-18-07-32 (24 GB)	33 min run, 796 photos	PPK post-processing finished. Main session
2026-03-04-23-35-52 (1.5 GB)	20 s, 11 photos, lidar.scan 94 MB	raw only (no ppk.txt). A test capture.

```bash
camera/<serial>_<t0>_<t1>.jpg   796 photos, 6000×4000, Sony ILCE-5100
                                t is in µs, t/1e6 − 1e9 = LAS gps_time. EXIF orientation=3 (rotated 180°)
ins/ppk.txt                     PPK trajectory 125 Hz: Week GPSTime UTCTime Lon Lat H-Ell Heading Pitch Roll
ins/trajectories/ppk/*.txt      5 copies of the same trajectory differing only in geoid (WGS84 ellipsoid, GEOID18 etc.)
ins/SBET.OUT                    the same trajectory (SBET binary)
ins/*-imu.imr, *-gnss.gps etc.  raw IMU/GNSS and Waypoint Inertial Explorer intermediate files
data/hamp0660.*, igu*.sp3       PPK base station data (CORS 'hamp', RINEX obs/nav, precise ephemeris)
data/RESEPI-*.data (57 files, 15 GB) raw device logs
processed_ppk.pcmp              LiDAR lever arm, boresight, mount angle (pitch −45°), per-laser corrections
processed_ppk.pcpp              camera lever arm (0, −0.08, −0.048), boresight, mount −45°, photo list
log.txt                         collection summary: GNSS satellite count (21–25 for 70%), IMU statistics, range filter 8–200 m
```

## Dataset structure (`~/mydata/worldmodel/rss2027`)

Data collected while walking with an Inertial Labs **RESEPI** (A84717) mobile mapping payload.

| Sensor | Content |
|---|---|
| LiDAR | Hesai PandarXT32 (32 lasers, 10 Hz). Spin axis is 45° forward-down in the body frame |
| Camera | Sony a5100, 16 mm, 6000×4000. 45° forward-down. gphoto **software trigger**, about 2.5 s interval |
| INS | NovAtel OEM7720 GNSS + IMU 200 Hz. PPK (tightly coupled) with the HAMP CORS base station |

| Path | Content | Used |
|---|---|---|
| `RESEPI-…-03-07-18-07-32/` | **Main session**. 33 min, 2.1 km walk (mean 1.06 m/s), 110 × 147 m | ✔ |
| `  ins/ppk.txt` | post-processed trajectory 125 Hz: GPSTime, lon, lat, ellipsoidal height, heading, pitch, roll | ✔ |
| `  ins/SBET.OUT`, `*-imu.imr` | 200 Hz binary of the same trajectory, raw IMU | — |
| `  camera/<serial>_<t0>_<t1>.jpg` | 796 photos. `t/1e6 − 1e9` = LAS `gps_time` (exposure start / end, µs) | ✔ |
| `  processed_ppk.pcmp / .pcpp` | LiDAR / camera lever arm, boresight, lens `FOV=24.55`, CRS | ✔ (initial values) |
| `  data/` | 57 raw logs, base station RINEX | — |
| `lidar-003.scan` (8 GB) | raw scan of the main session (PCMaster-only format) | — |
| `RESEPI-…-03-04-*` (2) | short test recordings, no post-processed trajectory | — |
| `../bluewall/blue_wall.las` (16 GB) | **The main session georeferenced with PCMasterProGL**. 443 M pts, UTM 18N + ellipsoidal height. `gps_time`, `point_source_id` (= laser number 0–31), intensity, RGB (only 37% coloured) | ✔ |

Facts confirmed:

- The LAS `gps_time` and the trajectory time share the same axis, so **the sensor position that fired each point** can be recovered.
- The LAS is **shifted by a constant (−3.456, −4.822, −0.088) m** relative to the trajectory (cause not confirmed, open question).
  With this value the LiDAR ring residual goes from 3.3° → 0.008° ([handheld_twin.md](handheld_twin.md), 3.1).
- Intensity is concentrated at 1 / 13 / 63 (1% / median / 99%) out of 0–255, and the per-laser median is nearly uniform at 11–15.
- **The correlation coefficient between 905 nm intensity and photo brightness is −0.07.** Colour or brightness cannot be made directly from intensity.
- Most of the ground is **regular paving tiles**. Feature matching between photos produces false correspondences shifted by one tile.
