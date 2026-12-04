# sfm

This repository contains the **sfm** project.

## Features, Matching and Tracks

`features.py` turns one ETH3D scene into the handoff for the seed and incremental stages:

```bash
python3 features.py ../data/eth3d/pipes --out ../data/features_output
```

It loads and resizes the images, scales K to match, runs SIFT, matches every image pair (Lowe's ratio test, mutual check, then RANSAC on the essential matrix), and links the matches into multiview tracks with union-find. It also grades the matches against the ETH3D ground-truth poses and saves figures for the report.

It writes three things to `--out`:

| File | Contents | Who uses it |
|---|---|---|
| `<scene>_scale<scale>.pkl` | `K`, `keypoints`, `matches`, `tracks`, `image_names`, `scale` | Seed and incremental stages |
| `<scene>_scale<scale>_gt_EVAL_ONLY.pkl` | ground-truth poses | evaluation only, never as input to the seed or incremental stages |
| `figures/<scene>/` | images, keypoints, matches, match graph, tracks, ground-truth error | the report |

Format of the handoff:

```python
K[image_id]                # (3, 3) intrinsics, scaled to the resized image
keypoints[image_id]        # (N, 2) float32 (x, y) pixels; row number = keypoint ID
matches[(i, j)]            # (M, 2) int64, i < j, rows (keypoint_id_in_i, keypoint_id_in_j)
tracks[track_id]           # {image_id: keypoint_id}, at most one keypoint per image
image_names[image_id]      # filename; image IDs 0..n-1 follow the sorted filenames
```

Keypoints are OpenCV's SIFT positions with no pixel-centre offset, and K is scaled by exactly `scale`. Measured against the ground truth, this pairing gives the smallest epipolar error, so use the keypoints as given and don't add an offset. `validate_handoff` checks the format and can be reused by B and C.

To use the module from Python instead:

```python
from features import run_feature_stage

handoff, summary = run_feature_stage("../data/eth3d/pipes", scale=0.25, out_dir="../data/features_output")
```

Settings (`N_FEATURES`, `RATIO`, `RANSAC_THRESH_PX`, `MIN_INLIERS`) are at the top of the file. Pipes takes about 30 s, courtyard about 6 minutes.

## Two-View Initialization

`initialize_seed` in `two_view_init.py` takes the feature stage's output and returns the seed reconstruction for the incremental stage:

```python
from two_view_init import format_report, initialize_seed

camera_poses, points3d, seed_pair, diagnostics = initialize_seed(K, keypoints, matches, tracks)
print(format_report(diagnostics))
```

It raises `SeedInitializationError` if no image pair gives a valid seed. Thresholds are set through `InitConfig`.

For the poor-seed experiment, force a pair and relax the parallax checks:

```python
from two_view_init import POOR_SEED_CONFIG

initialize_seed(K, keypoints, matches, tracks, POOR_SEED_CONFIG, seed_pair=(3, 4))
```

Each candidate is checked against other images: its rotation must agree with the rotations through third images, and points that other views contradict are removed.

`eth3d_check.py` runs all of this on a real ETH3D scene. Its matching is a temporary stand-in for the feature module.

`seed_evaluation.py` compares a seed against ground truth: rotation and translation error, point error caused by the pose alone, and distance to a laser scan.

```bash
python3 -m unittest -v                 # run the tests
python3 demo_two_view_init.py out.png  # run on a synthetic scene and save a figure
```

Requires `numpy`, `scipy`, `opencv-python`, and `matplotlib` (demo only).

## Running the Feature and Seed Stages Together

`run_front_end.py` runs the feature module and then `initialize_seed` on one scene, without changing either module:

```bash
python3 run_front_end.py ../data/eth3d/courtyard --out ../data/features_output
python3 run_front_end.py ../data/eth3d/courtyard --out ../data/features_output --reuse   # reuse the saved feature handoff
python3 run_front_end.py ../data/eth3d/pipes --out ../data/features_output --scan-dir ../data/eth3d/pipes/dslr_scan_eval
```

It prints the feature stage's summary and the seed stage's report, then grades the seed against the ground truth: rotation and translation error, a third camera registered with PnP, and, with `--scan-dir`, the distance to the laser scan. It saves the seed stage's output for the incremental stage as `<scene>_scale<scale>_seed.pkl`, holding `seed_pair`, `camera_poses` and `points3d`, and the seed figure as `figures/<scene>/seed.png`.

Results with the default settings:

| Scene | Verified pairs | Tracks | Seed pair | Seed points | Rotation error | Translation error |
|---|---|---|---|---|---|---|
| pipes | 27 / 91 | 1,819 | (0, 1) | 346 | 0.076° | 0.258° |
| courtyard | 355 / 703 | 28,329 | (26, 27) | 2,181 | 0.012° | 0.034° |

## Incremental Reconstruction

`incremental_sfm` in `incremental_sfm.py` takes the feature stage's `K`, `keypoints` and `tracks` and the seed, and registers the remaining images one at a time:

```python
from incremental_sfm import format_log, incremental_sfm

camera_poses, points3d, logs = incremental_sfm(K, keypoints, tracks, seed_poses, seed_points)
print(format_log(logs, image_names))
```

Each round does the following:

1. It picks the unregistered image that sees the most reconstructed tracks.
2. It builds the 2D-3D correspondences from the track IDs.
3. It estimates the pose with PnP. P3P (Grunert) runs inside RANSAC with a 2 px threshold, and Levenberg-Marquardt then refines the pose on the inliers.
4. It adds the camera's inlier observations. Points that gain a view are triangulated again.
5. It triangulates the tracks that are now seen by 2 or more registered cameras (multiview DLT).
6. It keeps a point only if it is in front of every camera, reprojects within 2 px in every view, and has a ray angle of at least 2°.

A failed image is retried after the map grows, at most 3 times. The loop stops when no image passes. PnP and triangulation are written from scratch with NumPy; SciPy is used only for the refinement. Without bundle adjustment the seed poses and scale are never changed; `points3d` stays keyed by track ID. Thresholds are in `IncrementalConfig`.

`logs` holds the registration order, the PnP correspondences, inliers and reprojection error of each step, the new and rejected points, and the reason each unregistered image failed.

## Bundle Adjustment

`bundle_adjust` in `bundle_adjustment.py` refines all camera poses and all 3D points together, minimising the pixel reprojection error of every observation with a Huber loss (SciPy `least_squares`, sparse Jacobian). The first seed camera is held fixed and one translation coordinate of the second seed camera is held fixed, which fixes the world frame and the scale (the 7 gauge degrees of freedom).

`incremental_sfm` runs it when asked:

```python
from incremental_sfm import IncrementalConfig

IncrementalConfig(ba_at_end=True)   # once, after the last image
IncrementalConfig(ba_every=5)       # every 5 registered images, and once at the end
IncrementalConfig(ba_every=1)       # after every registered image
```

After each run, observations that reproject more than 2 px away or fall behind the camera are dropped, and points left with fewer than 2 views or a ray angle under 2° are deleted. Their tracks stay, so a later image can triangulate them again. Each run is logged in `logs["bundle_adjustments"]`. It is off by default.

`run_ba_ablation.py` compares the schedules on one scene from the saved handoff and seed, several runs each:

```bash
python3 run_ba_ablation.py --out ../data/features_output --scene courtyard \
    --scan-dir ../data/eth3d/courtyard/dslr_scan_eval --runs 5
```

`run_ba_ablation.py --seed-pair I J [--poor-seed]` runs the same comparison from a forced seed pair instead of the saved seed. `run_seed_ba_ablation.py` builds a seed from each of the top 10 seed candidates and runs each without and with bundle adjustment at the end:

```bash
python3 run_seed_ba_ablation.py --out ../data/features_output --scene courtyard \
    --scan-dir ../data/eth3d/courtyard/dslr_scan_eval --top 10 --runs 3
```

`python3 -m unittest test_bundle_adjustment -v` runs the bundle adjustment tests.

### Running your experiment with bundle adjustment

Every experiment is reported twice: without bundle adjustment and with one bundle adjustment at the end (`ba_at_end=True`, the setting used in the results tables). Nothing else changes, so the two runs differ only in bundle adjustment.

**From the command line** (full pipeline): add `--ba-at-end`. The results go to their own folder (`results/<scene>_ba_end/`), so they do not overwrite the run without it.

```bash
# without bundle adjustment
python3 run_pipeline.py ../data/eth3d/courtyard --out ../data/features_output \
    --scan-dir ../data/eth3d/courtyard/dslr_scan_eval --reuse
# with bundle adjustment at the end
python3 run_pipeline.py ../data/eth3d/courtyard --out ../data/features_output \
    --scan-dir ../data/eth3d/courtyard/dslr_scan_eval --reuse --ba-at-end
```

**From your own script** (e.g. image order or intrinsics experiments that call `incremental_sfm` directly): run it once with each config.

```python
from incremental_sfm import IncrementalConfig, incremental_sfm

for name, config in [("no BA", IncrementalConfig(random_seed=run)),
                     ("BA at end", IncrementalConfig(random_seed=run, ba_at_end=True))]:
    poses, points3d, logs = incremental_sfm(K, keypoints, tracks, seed_poses, seed_points, config)
    # evaluate poses / points3d as usual
```

- Use the same `random_seed` values for both settings (PnP RANSAC is random), and several runs each; the tables use the median over 5 runs (`random_seed=0..4`).
- `K` can be one shared matrix or a dict of per-image matrices; bundle adjustment uses whatever `K` you pass and keeps it fixed, so the intrinsics experiment works unchanged.
- To check that BA ran and converged: `logs["bundle_adjustments"]` has one entry per run, with the mean reprojection error before and after, `converged`, and the observations and points removed after it. `format_log(logs)` prints them as a table.
- With BA a run on courtyard takes about 3–4× as long (roughly 40 s instead of 11 s).
- Other schedules: `ba_every=5` (every 5 images and at the end) or `ba_every=1` (after every image); see the results in `results/courtyard_ba_ablation.json`.

## Running the Full Pipeline

`run_pipeline.py` runs the complete incremental SfM pipeline end-to-end on an ETH3D scene (feature matching and tracks → two-view initialization → the incremental stage incremental reconstruction), saves all outputs, and evaluates camera and point accuracy against ETH3D ground truth and aligned laser scans:

```bash
# Full pipeline on courtyard (main scene, 38 images)
python3 run_pipeline.py ../data/eth3d/courtyard \
    --out ../data/features_output \
    --scan-dir ../data/eth3d/courtyard/dslr_scan_eval

# Full pipeline on pipes (small scene, 14 images)
python3 run_pipeline.py ../data/eth3d/pipes \
    --out ../data/features_output \
    --scan-dir ../data/eth3d/pipes/dslr_scan_eval

# Fast re-runs reusing the saved feature handoff and seed
python3 run_pipeline.py ../data/eth3d/courtyard \
    --out ../data/features_output \
    --scan-dir ../data/eth3d/courtyard/dslr_scan_eval \
    --reuse

# With bundle adjustment every 5 images (or --ba-at-end for one at the end)
python3 run_pipeline.py ../data/eth3d/courtyard \
    --out ../data/features_output \
    --scan-dir ../data/eth3d/courtyard/dslr_scan_eval \
    --reuse --ba-every 5

# Poor-seed experiment (forces a narrow pair)
python3 run_pipeline.py ../data/eth3d/pipes \
    --out ../data/features_output \
    --seed-pair 3 4 \
    --poor-seed
```

### Viewing the reconstruction in 3D

Add `--view` to any run. At the end, the pipeline writes `results/<scene>/viewer.html` and opens it in your browser: the coloured 3D points and the cameras (seed pair in blue). Drag to orbit, scroll to zoom, right-drag to pan.

```bash
python3 run_pipeline.py ../data/eth3d/courtyard \
    --out ../data/features_output \
    --reuse \
    --view
```

If no browser can be opened (for example over SSH), the script prints the path of `viewer.html`; copy the file to your machine and open it in any browser. The page loads three.js from a CDN, so it needs an internet connection. Coordinates are in the reconstruction's own units (seed baseline = 1). For a desktop viewer, open `results/<scene>/points.ply` in MeshLab or CloudCompare.

Outputs written by `run_pipeline.py`:
- In `--out`:
  - `<scene>_scale<scale>.pkl`: The feature handoff (K, keypoints, matches, tracks)
  - `<scene>_scale<scale>_seed.pkl`: The seed reconstruction
  - `<scene>_scale<scale>_recon.pkl`: The incremental stage's final reconstruction (camera poses, 3D points, observations)
- In `results/<scene>/`:
  - `reconstruction.png`: 3D and top view of reconstructed cameras and point cloud with GT overlay
  - `growth.png`: number of registered cameras and points after each step
  - `pnp_stats.png`: 2D-3D correspondences, inliers, and inlier ratio per registered image
  - `camera_errors.png`: per-camera position (m) and rotation (deg) errors against ground truth
  - `reprojection_hist.png`: distribution of final reprojection errors
  - `scan_distances.png`: histogram of point distances to the ground-truth laser scan
  - `points.ply`: colorized 3D point cloud (open with MeshLab or Open3D)
  - `cameras.json`: camera poses, intrinsics, and (evaluation only) the reference camera centres and the alignment to the reference; read by `view_open3d.py`
  - `viewer.html` (only with `--view`): interactive 3D view of the points and cameras, opened in a browser
  - `log.txt`: full per-step registration table and reasons for unregistered images
  - `metrics.json`: machine-readable reconstruction and evaluation statistics

`reconstruction_evaluation.py` aligns the reconstruction to the ground truth with Umeyama's Sim(3) on the camera centres. It then reports:

- camera position error,
- camera rotation error,
- relative rotation error of all registered pairs,
- distance of the points to the laser scan.

`python3 -m unittest test_incremental_sfm -v` runs the incremental tests on synthetic scenes.

Results with the default settings (scale 0.25, no bundle adjustment):

| Scene | Registered | Points | Reprojection (mean) | Camera position error (median / max) | Camera rotation error (median / max) | Points within 5 cm of the scan |
|---|---|---|---|---|---|---|
| courtyard | 38 / 38 | 26,268 | 0.18 px | 1.8 cm / 9.4 cm | 0.10° / 0.46° | 77% |
| pipes | 8 / 14 | 1,366 | 0.21 px | 0.18 cm / 0.53 cm | 0.04° / 0.18° | 82% |

The 6 pipes images that are not registered have at most 6 correspondences to the map. Their verified matches link them only to each other or to a single registered image (e.g. 5-6-7 only through 6-8), so none of their tracks can be triangulated.

### Viewing in Open3D

`view_open3d.py` shows one results folder in an Open3D window: the coloured points, a frustum per camera (seed pair blue, others orange), the reference camera centres (green) with a red line from each camera to its reference, and optionally a second run (grey) and the laser scan.

```bash
pip install open3d

python3 view_open3d.py results/courtyard                                   # one run
python3 view_open3d.py results/courtyard_ba_end --compare results/courtyard  # with vs without BA
python3 view_open3d.py results/courtyard --scan-dir ../data/eth3d/courtyard/dslr_scan_eval
```

Mouse drag rotates, scroll zooms, shift+drag pans, `+`/`-` change the point size, `H` lists the keys. Options: `--no-reference`, `--frustum 0.05` (bigger frustums), `--point-size 3`, `--scan-voxel 0.02` (denser scan).

It needs a display, so run it on your own machine (copy the results folder over). On a server without one, `--export DIR` writes the same scene as PLY files (`points.ply`, `cameras.ply` with the frustums, `cloud_*.ply` for the overlays) to open in MeshLab or CloudCompare. If Open3D fails to import with `libEGL.so.1` or `GLIBCXX_3.4.30` errors, install the OpenGL libraries (`sudo apt install libegl1 libgl1`) or, in conda, `conda install -c conda-forge libegl libgl libstdcxx`.

## Final Experiments

All scripts reuse saved feature handoffs, run each condition several times (PnP random seeds 0-4), and use reference poses and scans only for grading, and write a JSON file plus a median table. Grading (`experiment_common.py`) reports camera position and rotation error after Sim(3) alignment, the median distance of the points to the scan, and the Chamfer distance (`chamfer_distance` in `reconstruction_evaluation.py`): the mean of accuracy (point to nearest scan point) and completeness (scan point to nearest reconstructed point), with the full evaluation scan voxel-downsampled once to 5 cm. Both directions use the identical fixed reference set; there is no reconstruction-dependent crop. One-way scan medians remain distances to the original full-resolution scan.

**Image order** (`run_order_experiment.py`): re-indexes the images in the original order or a random shuffle and reruns the seed and incremental stages, with exhaustive matching (all pairs) and with sequential matching (each image matched only to the next `--window` images in the given order).

```bash
python3 run_order_experiment.py --out ../data/features_output --scene courtyard \
    --scan-dir ../data/eth3d/courtyard/dslr_scan_eval --window 3
```

**Intrinsics and COLMAP** (`run_intrinsics_experiment.py`, needs `pip install pycolmap`): runs COLMAP on the same downscaled images, self-calibrated and with the ground-truth intrinsics fixed (the COLMAP reference rows), then runs our pipeline with the ground-truth K and with COLMAP's estimated K, without and with BA.

```bash
python3 run_intrinsics_experiment.py ../data/eth3d/courtyard --out ../data/features_output \
    --scan-dir ../data/eth3d/courtyard/dslr_scan_eval --work ../data/colmap_work
```

**Tanks and Temples** (`colmap_to_eth3d.py`): converts a binary COLMAP model (images plus `sparse/0/`) to the ETH3D layout, rescaling K if the images are smaller than the COLMAP camera, so `run_pipeline.py` runs on it unchanged. The COLMAP poses become the reference (COLMAP units, not metres; there is no scan). We used Truck from the Gaussian Splatting copy of Tanks and Temples (251 undistorted frames at 979x546).

```bash
python3 colmap_to_eth3d.py ../data/tnt/truck ../data/tnt/truck_every3 --every 3
python3 run_pipeline.py ../data/tnt/truck_every3 --scale 1.0 --out ../data/tnt_output
python3 run_pipeline.py ../data/tnt/truck_every3 --scale 1.0 --out ../data/tnt_output --reuse --ba-at-end
```

## Code Resources

- [rohana96/SfM](https://github.com/rohana96/SfM)

## Conceptual Resources

- [Foundations of Computer Vision](https://visionbook.mit.edu/) — Antonio Torralba, Phillip Isola, William T. Freeman (MIT Press, 2024)

## Validated fixed-reference final evaluation

The final report uses the full aligned courtyard evaluation scan, voxelised once
at 0.05 m, for both unsquared Chamfer directions. All 70 unique courtyard
conditions and both cached COLMAP models use the same 690,625 reference points.
See report/evidence/fixed_reference_manifest.json for the reference hash,
validated source snapshot, versions and run identity.

To repeat the evaluation from cached feature handoffs and COLMAP models:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python rescore_final_experiments.py --data-root /path/to/eth3d --output /path/to/fixed_reference --workers 4

The runner saves all individual reconstructions alongside the output JSON, so
future metrics can be recomputed without rerunning geometry. It does not refit
COLMAP or re-extract features. It needs NumPy, SciPy, OpenCV and pycolmap; the
validated versions and Python version are in the manifest.

Truck reference poses are COLMAP estimates in arbitrary model units.
Position percentages divide by the full 84-view reference camera extent for
every condition; they never divide by the surviving subset's extent.
Console distance columns use raw reference units (metres for courtyard,
arbitrary model units for Truck), not a universal centimetre label. Runs
with fewer than three registered reference cameras have no camera-error
metric. Report both registration coverage and valid metric counts.

Verification:

    python -m unittest discover

This includes analytic zero-distance, symmetry, missing-region, empty-cloud
and fixed-reference-normalisation checks.

Build the report:

    ./report/build_report.sh

The author line currently identifies Team SMS. Confirm team author details
before submission. No experiment or figure needs agent instruction files.
