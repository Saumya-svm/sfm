"""Run Persons A, B and C on one ETH3D scene and grade the result.

Person A (person_a.py) turns the images into K, keypoints, verified matches and
tracks. Person B (two_view_init.py) turns those into the seed reconstruction.
Person C (incremental_sfm.py) registers the remaining images with PnP and
triangulates new points. Neither A's nor B's module is changed; this script
only calls them in order. The ground truth is read only after the
reconstruction is finished, to grade it.

Usage:
    python run_pipeline.py SCENE_DIR [--scale 0.25] [--out DIR] [--results DIR] [--reuse]
        [--scan-dir DIR] [--seed-pair I J] [--poor-seed]

    --reuse      load Person A's handoff and Person B's seed from --out if they exist
    --scan-dir   laser scan folder (e.g. SCENE_DIR/dslr_scan_eval) to measure how far
                 the points are from the real surface
    --seed-pair  force Person B's seed pair (for the poor-seed experiment)
    --poor-seed  with --seed-pair, use Person B's POOR_SEED_CONFIG

Writes:
    OUT/<scene>_scale<scale>_recon.pkl            Person C's output
    RESULTS/<scene>[_seed_I_J]/                   figures, PLY, log and metrics
"""

import argparse
import json
import os
import pickle

import cv2
import numpy as np

from eth3d_check import read_aligned_scans
from incremental_sfm import IncrementalConfig, camera_center, format_log, incremental_sfm
from person_a import validate_handoff
from plot_reconstruction import (
    plot_camera_errors,
    plot_growth,
    plot_pnp_stats,
    plot_reconstruction,
    plot_reprojection_hist,
    plot_scan_distances,
    save_ply,
)
from reconstruction_evaluation import (
    evaluate_reconstruction,
    format_evaluation,
    points_to_gt_world,
    scan_distance_stats,
)
from run_a_b import load_or_run_person_a
from seed_evaluation import distances_to_scan
from two_view_init import (
    POOR_SEED_CONFIG,
    SeedInitializationError,
    format_report,
    initialize_seed,
)


def load_or_run_person_b(A, out_dir, reuse, seed_pair, poor_seed):
    """Return Person B's camera_poses, points3d and seed_pair."""
    seed_path = os.path.join(out_dir, f"{A['scene']}_scale{A['scale']}_seed.pkl")
    if reuse and seed_pair is None and os.path.exists(seed_path):
        with open(seed_path, "rb") as f:
            seed = pickle.load(f)
        print(f"Loaded Person B's seed from {seed_path}")
        return seed["camera_poses"], seed["points3d"], tuple(seed["seed_pair"])

    config = POOR_SEED_CONFIG if poor_seed else None
    try:
        camera_poses, points3d, pair, diagnostics = initialize_seed(
            A["K"], A["keypoints"], A["matches"], A["tracks"], config, seed_pair
        )
    except SeedInitializationError as error:
        print(f"No seed: {error}")
        for attempt in error.diagnostics["attempts"]:
            print(f"  {attempt['pair']}: {attempt['failure']}")
        raise SystemExit(1)
    print(format_report(diagnostics))
    if seed_pair is None:  # only the default seed is the handoff file for C
        with open(seed_path, "wb") as f:
            pickle.dump({"seed_pair": pair, "camera_poses": camera_poses, "points3d": points3d,
                         "convention": "world-to-camera X_cam = R X_world + t; first seed camera "
                                       "is the world origin; seed translation has unit length; "
                                       "points3d keyed by track ID"}, f)
        print(f"Saved Person B's seed: {seed_path}")
    return camera_poses, points3d, pair


def point_colors(scene_dir, A, points3d, observations):
    """RGB of each point, read from the first image that observes it."""
    by_image = {}
    for tid in points3d:
        image_id = observations[tid][0]
        by_image.setdefault(image_id, []).append(tid)
    colors = {}
    for image_id, track_ids in by_image.items():
        image = cv2.imread(os.path.join(scene_dir, "images", A["image_names"][image_id]))
        if image is None:
            continue
        height, width = image.shape[:2]
        for tid in track_ids:
            x, y = A["keypoints"][image_id][A["tracks"][tid][image_id]] / A["scale"]
            column = int(np.clip(round(x), 0, width - 1))
            row = int(np.clip(round(y), 0, height - 1))
            b, g, r = image[row, column]
            colors[tid] = (r, g, b)
    return colors


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene_dir")
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--out", default="person_a_output")
    parser.add_argument("--results", default="results")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--scan-dir")
    parser.add_argument("--seed-pair", type=int, nargs=2)
    parser.add_argument("--poor-seed", action="store_true")
    args = parser.parse_args()
    seed_pair = tuple(args.seed_pair) if args.seed_pair else None

    # ---------------- Person A ----------------
    print("=" * 60, "\nPERSON A: features, matches, tracks\n" + "=" * 60)
    A, gt_poses = load_or_run_person_a(args.scene_dir, args.scale, args.out, args.reuse, figures=False)
    validate_handoff(A)
    K, keypoints, tracks, names = A["K"], A["keypoints"], A["tracks"], A["image_names"]

    # ---------------- Person B ----------------
    print("\n" + "=" * 60, "\nPERSON B: two-view initialization\n" + "=" * 60)
    seed_poses, seed_points, pair = load_or_run_person_b(A, args.out, args.reuse, seed_pair,
                                                         args.poor_seed)
    print(f"Seed pair {pair}: {names[pair[0]]}, {names[pair[1]]}; {len(seed_points)} points")

    # ---------------- Person C ----------------
    print("\n" + "=" * 60, "\nPERSON C: incremental reconstruction\n" + "=" * 60)
    config = IncrementalConfig()
    camera_poses, points3d, logs = incremental_sfm(K, keypoints, tracks, seed_poses, seed_points,
                                                   config)
    log_text = format_log(logs, names)
    print(log_text)

    recon_path = os.path.join(args.out, f"{A['scene']}_scale{A['scale']}_recon.pkl")
    if seed_pair is None:
        with open(recon_path, "wb") as f:
            pickle.dump({"seed_pair": pair, "camera_poses": camera_poses, "points3d": points3d,
                         "observations": logs["observations"],
                         "convention": "world-to-camera X_cam = R X_world + t; world frame and "
                                       "scale of Person B's seed; points3d keyed by track ID"}, f)
        print(f"\nSaved Person C's output: {recon_path}")

    run_name = A["scene"] if seed_pair is None else f"{A['scene']}_seed_{pair[0]}_{pair[1]}"
    results_dir = os.path.join(args.results, run_name)
    os.makedirs(results_dir, exist_ok=True)

    # ---------------- Grading against the ground truth (report only) ----------------
    print("\n" + "=" * 60, "\nAGAINST GROUND TRUTH (evaluation only)\n" + "=" * 60)
    metrics = {"scene": A["scene"], "scale": A["scale"], "seed_pair": pair,
               "config": vars(config) if hasattr(config, "__dict__") else str(config),
               "reconstruction": {k: logs[k] for k in ("n_images", "n_registered", "n_points",
                                                       "n_observations", "reprojection_error_px",
                                                       "observations_per_point",
                                                       "registration_order",
                                                       "unregistered_reasons", "runtime_s")}}
    evaluation = None
    if len(camera_poses) >= 3:
        evaluation = evaluate_reconstruction(camera_poses, gt_poses, n_images=len(keypoints))
        print(format_evaluation(evaluation))
        metrics["evaluation"] = {k: v for k, v in evaluation.items() if k != "sim3"}

        if args.scan_dir:
            scan = read_aligned_scans(args.scan_dir)
            world = points_to_gt_world(points3d, evaluation["sim3"])
            distances = distances_to_scan(world, scan)
            stats = scan_distance_stats(distances)
            print(f"Laser scan: {len(scan)} points. Distance of {len(distances)} points (m): "
                  f"median {stats['median']:.4f}, p95 {stats['p95']:.4f}; within 2 / 5 / 10 cm: "
                  f"{100 * stats['within_0.02']:.0f}% / {100 * stats['within_0.05']:.0f}% / "
                  f"{100 * stats['within_0.1']:.0f}%")
            metrics["scan_distance_m"] = stats
            plot_scan_distances(distances, os.path.join(results_dir, "scan_distances.png"))
    else:
        print("Fewer than 3 cameras: nothing to align.")

    # ---------------- Figures and files for the report ----------------
    gt_in_recon = None
    if evaluation is not None:
        s, R_a, t_a = evaluation["sim3"]
        gt_in_recon = {i: R_a.T @ (camera_center(*gt_poses[i]) - t_a) / s for i in camera_poses}
        plot_camera_errors(evaluation, os.path.join(results_dir, "camera_errors.png"))
    plot_reconstruction(camera_poses, points3d, os.path.join(results_dir, "reconstruction.png"),
                        gt_centers=gt_in_recon, seed_pair=pair, title=run_name)
    plot_growth(logs, os.path.join(results_dir, "growth.png"))
    plot_pnp_stats(logs, os.path.join(results_dir, "pnp_stats.png"))
    plot_reprojection_hist(logs["reprojection_errors_px"],
                           os.path.join(results_dir, "reprojection_hist.png"),
                           threshold=config.max_reprojection_error_px)
    colors = point_colors(args.scene_dir, A, points3d, logs["observations"])
    save_ply(points3d, os.path.join(results_dir, "points.ply"), colors)
    with open(os.path.join(results_dir, "log.txt"), "w") as f:
        f.write(log_text + "\n")
        if evaluation is not None:
            f.write("\n" + format_evaluation(evaluation) + "\n")
    with open(os.path.join(results_dir, "metrics.json"), "w") as f:
        json.dump(to_jsonable(metrics), f, indent=2)
    print(f"\nSaved figures, points.ply, log.txt and metrics.json in {results_dir}")


if __name__ == "__main__":
    main()
