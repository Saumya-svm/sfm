# sfm

This repository contains the **sfm** project.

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

## Code Resources

- [rohana96/SfM](https://github.com/rohana96/SfM)

## Conceptual Resources

- [Foundations of Computer Vision](https://visionbook.mit.edu/) — Antonio Torralba, Phillip Isola, William T. Freeman (MIT Press, 2024)
