"""Run the feature, seed and incremental stages on one ETH3D scene and grade the result.

The feature stage (features.py) turns the images into K, keypoints, verified matches and
tracks. The seed stage (two_view_init.py) turns those into the seed reconstruction.
The incremental stage (incremental_sfm.py) registers the remaining images with PnP and
triangulates new points. Neither the feature nor the seed module is changed; this script
only calls them in order. The ground truth is read only after the
reconstruction is finished, to grade it.

Usage:
    python run_pipeline.py SCENE_DIR [--scale 0.25] [--out DIR] [--results DIR] [--reuse]
        [--scan-dir DIR] [--seed-pair I J] [--poor-seed] [--ba-every N] [--ba-at-end] [--view]

    --reuse      load the feature handoff and the seed from --out if they exist
    --scan-dir   laser scan folder (e.g. SCENE_DIR/dslr_scan_eval) to measure how far
                 the points are from the real surface
    --seed-pair  force the seed pair (for the poor-seed experiment)
    --poor-seed  with --seed-pair, use POOR_SEED_CONFIG
    --ba-every   bundle adjustment every N registered images, and once at the end
    --ba-at-end  one bundle adjustment after the last image
    --view       also write RESULTS/<run>/viewer.html (interactive 3D points and cameras)
                 and open it in a browser

Writes:
    OUT/<scene>_scale<scale>_recon.pkl            the incremental stage's output
    RESULTS/<scene>[_seed_I_J]/                   figures, PLY, log and metrics
"""

import argparse
import json
import os
import pickle
import webbrowser

import cv2
import numpy as np

from eth3d_check import read_aligned_scans
from incremental_sfm import IncrementalConfig, camera_center, format_log, incremental_sfm
from features import validate_handoff
from plot_reconstruction import (
    plot_camera_errors,
    plot_growth,
    plot_pnp_stats,
    plot_reconstruction,
    plot_reprojection_hist,
    plot_scan_distances,
    save_3d_viewer,
    save_ply,
)
from reconstruction_evaluation import (
    evaluate_reconstruction,
    format_evaluation,
    points_to_gt_world,
    scan_distance_stats,
)
from run_front_end import load_or_run_features
from seed_evaluation import distances_to_scan
from two_view_init import (
    POOR_SEED_CONFIG,
    SeedInitializationError,
    format_report,
    initialize_seed,
)


def load_or_run_seed(A, out_dir, reuse, seed_pair, poor_seed):
    """Return the seed stage's camera_poses, points3d and seed_pair."""
    seed_path = os.path.join(out_dir, f"{A['scene']}_scale{A['scale']}_seed.pkl")
    if reuse and seed_pair is None and os.path.exists(seed_path):
        with open(seed_path, "rb") as f:
            seed = pickle.load(f)
        print(f"Loaded the seed from {seed_path}")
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
    if seed_pair is None:  # only the default seed is the handoff file for the incremental stage
        with open(seed_path, "wb") as f:
            pickle.dump({"seed_pair": pair, "camera_poses": camera_poses, "points3d": points3d,
                         "convention": "world-to-camera X_cam = R X_world + t; first seed camera "
                                       "is the world origin; seed translation has unit length; "
                                       "points3d keyed by track ID"}, f)
        print(f"Saved the seed: {seed_path}")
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
    parser.add_argument("--out", default="features_output")
    parser.add_argument("--results", default="results")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--scan-dir")
    parser.add_argument("--seed-pair", type=int, nargs=2)
    parser.add_argument("--poor-seed", action="store_true")
    parser.add_argument("--ba-every", type=int, default=0,
                        help="bundle adjustment every N registered images (and at the end)")
    parser.add_argument("--ba-at-end", action="store_true",
                        help="one bundle adjustment after the last image")
    parser.add_argument("--view", action="store_true",
                        help="write viewer.html (interactive 3D points and cameras) and open it in a browser")
    args = parser.parse_args()
    seed_pair = tuple(args.seed_pair) if args.seed_pair else None

    # ---------------- Feature stage ----------------
    print("=" * 60, "\nFEATURE STAGE: features, matches, tracks\n" + "=" * 60)
    A, gt_poses = load_or_run_features(args.scene_dir, args.scale, args.out, args.reuse, figures=False)
    validate_handoff(A)
    K, keypoints, tracks, names = A["K"], A["keypoints"], A["tracks"], A["image_names"]

    # ---------------- Seed stage ----------------
    print("\n" + "=" * 60, "\nSEED STAGE: two-view initialization\n" + "=" * 60)
    seed_poses, seed_points, pair = load_or_run_seed(A, args.out, args.reuse, seed_pair,
                                                         args.poor_seed)
    print(f"Seed pair {pair}: {names[pair[0]]}, {names[pair[1]]}; {len(seed_points)} points")

    # ---------------- Incremental stage ----------------
    print("\n" + "=" * 60, "\nINCREMENTAL STAGE: incremental reconstruction\n" + "=" * 60)
    config = IncrementalConfig(ba_every=args.ba_every, ba_at_end=args.ba_at_end)
    use_ba = args.ba_every > 0 or args.ba_at_end
    camera_poses, points3d, logs = incremental_sfm(K, keypoints, tracks, seed_poses, seed_points,
                                                   config)
    log_text = format_log(logs, names)
    print(log_text)

    recon_path = os.path.join(args.out, f"{A['scene']}_scale{A['scale']}_recon.pkl")
    if seed_pair is None and not use_ba:  # the default (no-BA) run is the incremental stage's handoff
        with open(recon_path, "wb") as f:
            pickle.dump({"seed_pair": pair, "camera_poses": camera_poses, "points3d": points3d,
                         "observations": logs["observations"],
                         "convention": "world-to-camera X_cam = R X_world + t; world frame and "
                                       "scale of the seed; points3d keyed by track ID"}, f)
        print(f"\nSaved the incremental stage's output: {recon_path}")

    run_name = A["scene"] if seed_pair is None else f"{A['scene']}_seed_{pair[0]}_{pair[1]}"
    if use_ba:
        run_name += f"_ba_every{args.ba_every}" if args.ba_every > 0 else "_ba_end"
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
                                                       "unregistered_reasons", "runtime_s",
                                                       "bundle_adjustments")}}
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
    # Cameras for view_open3d.py: poses, intrinsics, and (evaluation only) the reference
    # camera centres and the similarity that maps this reconstruction onto the reference.
    cameras = {
        "image_names": {i: names[i] for i in camera_poses},
        "K": {i: K[i] if isinstance(K, dict) else K for i in camera_poses},
        "poses": {i: {"R": R, "t": t} for i, (R, t) in camera_poses.items()},
        "seed_pair": pair,
        "reference_centers": gt_in_recon,
        "sim3_to_reference": None if evaluation is None else
            dict(zip(("s", "R", "t"), evaluation["sim3"])),
    }
    with open(os.path.join(results_dir, "cameras.json"), "w") as f:
        json.dump(to_jsonable(cameras), f)
    with open(os.path.join(results_dir, "log.txt"), "w") as f:
        f.write(log_text + "\n")
        if evaluation is not None:
            f.write("\n" + format_evaluation(evaluation) + "\n")
    with open(os.path.join(results_dir, "metrics.json"), "w") as f:
        json.dump(to_jsonable(metrics), f, indent=2)
    print(f"\nSaved figures, points.ply, log.txt and metrics.json in {results_dir}")

    if args.view:
        viewer_path = os.path.abspath(os.path.join(results_dir, "viewer.html"))
        save_3d_viewer(camera_poses, points3d, viewer_path, colors=colors, seed_pair=pair,
                       title=run_name)
        print(f"3D viewer: {viewer_path}")
        if not webbrowser.open("file://" + viewer_path):
            print("Could not open a browser here; open the file above in any browser.")


if __name__ == "__main__":
    main()
