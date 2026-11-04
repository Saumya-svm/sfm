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

## Code Resources

- [rohana96/SfM](https://github.com/rohana96/SfM)

## Conceptual Resources

- [Foundations of Computer Vision](https://visionbook.mit.edu/) — Antonio Torralba, Phillip Isola, William T. Freeman (MIT Press, 2024)
