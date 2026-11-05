# sfm

This repository contains the **sfm** project.

## Features, Matching and Tracks (Person A)

`person_a.py` turns one ETH3D scene into the handoff for Persons B and C:

```bash
python3 person_a.py ../data/eth3d/pipes --out ../data/person_A_output
```

It loads and resizes the images, scales K to match, runs SIFT, matches every image pair (Lowe's ratio test, mutual check, then RANSAC on the essential matrix), and links the matches into multiview tracks with union-find. It also grades the matches against the ETH3D ground-truth poses and saves figures for the report.

It writes three things to `--out`:

| File | Contents | Who uses it |
|---|---|---|
| `<scene>_scale<scale>.pkl` | `K`, `keypoints`, `matches`, `tracks`, `image_names`, `scale` | Persons B and C |
| `<scene>_scale<scale>_gt_EVAL_ONLY.pkl` | ground-truth poses | evaluation only, never as input to B or C |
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
from person_a import run_person_a

handoff, summary = run_person_a("../data/eth3d/pipes", scale=0.25, out_dir="../data/person_A_output")
```

Settings (`N_FEATURES`, `RATIO`, `RANSAC_THRESH_PX`, `MIN_INLIERS`) are at the top of the file. Pipes takes about 30 s, courtyard about 6 minutes.

## Two-View Initialization (Person B)

`initialize_seed` in `two_view_init.py` takes Person A's output and returns the seed reconstruction for Person C:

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

`eth3d_check.py` runs all of this on a real ETH3D scene. Its matching is a temporary stand-in for Person A's module.

`seed_evaluation.py` compares a seed against ground truth: rotation and translation error, point error caused by the pose alone, and distance to a laser scan.

```bash
python3 -m unittest -v                 # run the tests
python3 demo_two_view_init.py out.png  # run on a synthetic scene and save a figure
```

Requires `numpy`, `scipy`, `opencv-python`, and `matplotlib` (demo only).

## Running Persons A and B Together

`run_a_b.py` runs Person A's module and then Person B's `initialize_seed` on one scene, without changing either module:

```bash
python3 run_a_b.py ../data/eth3d/courtyard --out ../data/person_A_output
python3 run_a_b.py ../data/eth3d/courtyard --out ../data/person_A_output --reuse   # reuse A's saved handoff
python3 run_a_b.py ../data/eth3d/pipes --out ../data/person_A_output --scan-dir ../data/eth3d/pipes/dslr_scan_eval
```

It prints Person A's summary and Person B's report, then grades the seed against the ground truth: rotation and translation error, a third camera registered with PnP, and, with `--scan-dir`, the distance to the laser scan. It saves Person B's output for Person C as `<scene>_scale<scale>_seed.pkl`, holding `seed_pair`, `camera_poses` and `points3d`, and the seed figure as `figures/<scene>/seed.png`.

Results with the default settings:

| Scene | Verified pairs | Tracks | Seed pair | Seed points | Rotation error | Translation error |
|---|---|---|---|---|---|---|
| pipes | 27 / 91 | 1,819 | (0, 1) | 346 | 0.076° | 0.258° |
| courtyard | 355 / 703 | 28,329 | (26, 27) | 2,181 | 0.012° | 0.034° |

## Incremental Reconstruction (Person C)

`incremental_sfm` in `incremental_sfm.py` takes Person A's `K`, `keypoints` and `tracks` and Person B's seed, and registers the remaining images one at a time:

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

A failed image is retried after the map grows, at most 3 times. The loop stops when no image passes. PnP and triangulation are written from scratch with NumPy; SciPy is used only for the refinement. The seed poses and scale are never changed, and `points3d` stays keyed by track ID. Thresholds are in `IncrementalConfig`. Bundle adjustment is not part of the mid-evaluation scope, so there is none.

`logs` holds the registration order, the PnP correspondences, inliers and reprojection error of each step, the new and rejected points, and the reason each unregistered image failed.

## Running the Full Pipeline (Persons A + B + C)

`run_pipeline.py` runs the complete incremental SfM pipeline end-to-end on an ETH3D scene (Person A features & tracks → Person B two-view initialization → Person C incremental reconstruction), saves all outputs, and evaluates camera and point accuracy against ETH3D ground truth and aligned laser scans:

```bash
# Full pipeline on courtyard (main scene, 38 images)
python3 run_pipeline.py ../data/eth3d/courtyard \
    --out ../data/person_A_output \
    --scan-dir ../data/eth3d/courtyard/dslr_scan_eval

# Full pipeline on pipes (small scene, 14 images)
python3 run_pipeline.py ../data/eth3d/pipes \
    --out ../data/person_A_output \
    --scan-dir ../data/eth3d/pipes/dslr_scan_eval

# Fast re-runs reusing saved Person A handoff and Person B seed
python3 run_pipeline.py ../data/eth3d/courtyard \
    --out ../data/person_A_output \
    --scan-dir ../data/eth3d/courtyard/dslr_scan_eval \
    --reuse

# Poor-seed experiment (forces a narrow pair)
python3 run_pipeline.py ../data/eth3d/pipes \
    --out ../data/person_A_output \
    --seed-pair 3 4 \
    --poor-seed
```

Outputs written by `run_pipeline.py`:
- In `--out`:
  - `<scene>_scale<scale>.pkl`: Person A's handoff (K, keypoints, matches, tracks)
  - `<scene>_scale<scale>_seed.pkl`: Person B's seed reconstruction
  - `<scene>_scale<scale>_recon.pkl`: Person C's final reconstruction (camera poses, 3D points, observations)
- In `results/<scene>/`:
  - `reconstruction.png`: 3D and top view of reconstructed cameras and point cloud with GT overlay
  - `growth.png`: number of registered cameras and points after each step
  - `pnp_stats.png`: 2D-3D correspondences, inliers, and inlier ratio per registered image
  - `camera_errors.png`: per-camera position (m) and rotation (deg) errors against ground truth
  - `reprojection_hist.png`: distribution of final reprojection errors
  - `scan_distances.png`: histogram of point distances to the ground-truth laser scan
  - `points.ply`: colorized 3D point cloud (open with MeshLab or Open3D)
  - `log.txt`: full per-step registration table and reasons for unregistered images
  - `metrics.json`: machine-readable reconstruction and evaluation statistics

`reconstruction_evaluation.py` aligns the reconstruction to the ground truth with Umeyama's Sim(3) on the camera centres. It then reports:

- camera position error,
- camera rotation error,
- relative rotation error of all registered pairs,
- distance of the points to the laser scan.

`python3 -m unittest test_incremental_sfm -v` runs C's tests on synthetic scenes.

Results with the default settings (scale 0.25, no bundle adjustment):

| Scene | Registered | Points | Reprojection (mean) | Camera position error (median / max) | Camera rotation error (median / max) | Points within 5 cm of the scan |
|---|---|---|---|---|---|---|
| courtyard | 38 / 38 | 26,268 | 0.18 px | 1.8 cm / 9.4 cm | 0.10° / 0.46° | 77% |
| pipes | 8 / 14 | 1,366 | 0.21 px | 0.18 cm / 0.53 cm | 0.04° / 0.18° | 82% |

The 6 pipes images that are not registered have at most 6 correspondences to the map. Their verified matches link them only to each other or to a single registered image (e.g. 5-6-7 only through 6-8), so none of their tracks can be triangulated.

## Code Resources

- [rohana96/SfM](https://github.com/rohana96/SfM)

## Conceptual Resources

- [Foundations of Computer Vision](https://visionbook.mit.edu/) — Antonio Torralba, Phillip Isola, William T. Freeman (MIT Press, 2024)
