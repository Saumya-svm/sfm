"""Run the feature stage and then the seed stage on one ETH3D scene.

The feature stage (features.py) turns the images into K, keypoints, verified matches and
tracks. The seed stage (two_view_init.py) turns those into the seed reconstruction:
two camera poses and 3D points keyed by track ID. Neither module is changed;
this script only calls them in order and saves the result for the incremental stage.

Usage:
    python run_front_end.py SCENE_DIR [--scale 0.25] [--out DIR] [--reuse]
        [--scan-dir DIR] [--no-figures]

    --reuse     load the feature stage's saved handoff from DIR instead of recomputing it
                (matching takes about 6 minutes on courtyard)
    --scan-dir  laser scan folder (e.g. SCENE_DIR/dslr_scan_eval) to measure how far
                the seed points are from the real surface

Writes, in DIR:
    <scene>_scale<scale>.pkl              Feature handoff (for the later stages)
    <scene>_scale<scale>_gt_EVAL_ONLY.pkl ground truth, for evaluation only
    <scene>_scale<scale>_seed.pkl         Seed output (for the incremental stage)
    figures/<scene>/                      Feature figures and seed.png
"""

import argparse
import os
import pickle

import numpy as np

from demo_two_view_init import plot_initial_reconstruction
from eth3d_check import read_aligned_scans, register_third_camera
from features import run_feature_stage, validate_handoff
from seed_evaluation import distances_to_scan, evaluate_seed, points_in_true_world, relative_pose
from two_view_init import SeedInitializationError, format_report, initialize_seed


def load_or_run_features(scene_dir, scale, out_dir, reuse, figures):
    """Return the feature handoff and the ground-truth poses."""
    scene = os.path.basename(os.path.normpath(scene_dir))
    handoff_path = os.path.join(out_dir, f"{scene}_scale{scale}.pkl")
    gt_path = os.path.join(out_dir, f"{scene}_scale{scale}_gt_EVAL_ONLY.pkl")

    if reuse and os.path.exists(handoff_path) and os.path.exists(gt_path):
        with open(handoff_path, "rb") as f:
            handoff = pickle.load(f)
        validate_handoff(handoff)
        print(f"Loaded the feature handoff from {handoff_path}")
    else:
        handoff, _ = run_feature_stage(scene_dir, scale, out_dir, figures=figures)

    with open(gt_path, "rb") as f:
        gt_poses = pickle.load(f)["gt_poses"]
    return handoff, gt_poses


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene_dir")
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--out", default="features_output")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--scan-dir")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    # ---------------- Feature stage ----------------
    print("=" * 60, "\nFEATURE STAGE: features, matches, tracks\n" + "=" * 60)
    A, gt_poses = load_or_run_features(args.scene_dir, args.scale, args.out, args.reuse,
                                       figures=not args.no_figures)
    K, keypoints, matches, tracks = A["K"], A["keypoints"], A["matches"], A["tracks"]
    names = A["image_names"]

    # ---------------- Seed stage ----------------
    print("\n" + "=" * 60, "\nSEED STAGE: two-view initialization\n" + "=" * 60)
    try:
        camera_poses, points3d, seed_pair, diagnostics = initialize_seed(K, keypoints, matches, tracks)
    except SeedInitializationError as error:
        print(f"No seed: {error}")
        for attempt in error.diagnostics["attempts"]:
            print(f"  {attempt['pair']}: {attempt['failure']}")
        raise SystemExit(1)
    print(format_report(diagnostics))
    print(f"Seed images: {names[seed_pair[0]]}, {names[seed_pair[1]]}")

    seed_path = os.path.join(args.out, f"{A['scene']}_scale{A['scale']}_seed.pkl")
    with open(seed_path, "wb") as f:
        pickle.dump({"seed_pair": seed_pair, "camera_poses": camera_poses, "points3d": points3d,
                     "convention": "world-to-camera X_cam = R X_world + t; first seed camera is the "
                                   "world origin; seed translation has unit length; points3d keyed by track ID"},
                    f)
    print(f"\nSaved seed output for the incremental stage: {seed_path}")

    # ---------------- Grading against the ground truth (report only) ----------------
    print("\n" + "=" * 60, "\nAGAINST GROUND TRUTH (evaluation only)\n" + "=" * 60)
    print(f"True baseline of the seed pair: {relative_pose(gt_poses, *seed_pair)[2]:.3f} m")
    evaluation = evaluate_seed(K, keypoints, tracks, camera_poses, points3d, seed_pair, gt_poses)
    print(f"Rotation error:    {evaluation['rotation_error_deg']:.3f} deg")
    print(f"Translation error: {evaluation['translation_error_deg']:.3f} deg")
    print(f"Point error from pose alone (baselines): {evaluation['pose_induced_point_error']}")

    third = register_third_camera(K, keypoints, tracks, points3d, seed_pair, gt_poses)
    print(f"Third camera (PnP, a preview of incremental registration): {third}")

    if args.scan_dir:
        scan = read_aligned_scans(args.scan_dir)
        world = points_in_true_world(points3d, seed_pair, gt_poses)
        distances = distances_to_scan(world, scan)
        print(f"Laser scan: {len(scan)} points. Distance from seed points (m): "
              f"median {np.median(distances):.4f}, p95 {np.percentile(distances, 95):.4f}, "
              f"max {np.max(distances):.4f}")

    if not args.no_figures:
        fig_dir = os.path.join(args.out, "figures", A["scene"])
        os.makedirs(fig_dir, exist_ok=True)
        figure = os.path.join(fig_dir, "seed.png")
        plot_initial_reconstruction(camera_poses, points3d, diagnostics, figure)
        print(f"\nSaved {figure}")


if __name__ == "__main__":
    main()
