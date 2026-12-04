"""Image order experiment: does the order the images are given in change the result?

The saved feature handoff is re-indexed so that image IDs follow a given order (the
original capture order, or a random shuffle), and the seed and incremental stages run
from scratch on it. Two matching settings:

    exhaustive   every pair is matched (the default pipeline). Order can only matter
                 through tie-breaks, which use image IDs.
    sequential   only pairs within --window positions of each other in the given
                 order are kept, as when matching video frames to their neighbours.
                 Tracks are rebuilt from the kept matches.

Each (matching, order, BA) condition runs --runs times. For "shuffled", run k uses
shuffle k (and PnP random seed k); for "original", run k uses PnP random seed k.
The ground truth and the scan are used only to grade the result.

Usage:
    python run_order_experiment.py --out ../data/features_output --scene courtyard \
        --scan-dir ../data/eth3d/courtyard/dslr_scan_eval [--runs 5] [--window 3]

Writes results/<scene>_order_experiment_window<N>.json and prints a table (medians over runs).
"""

import argparse
import json
import multiprocessing as mp
import os
import pickle

import numpy as np

from eth3d_check import read_aligned_scans
from experiment_common import format_table, grade, prepare_scan_metrics
from features import build_tracks
from incremental_sfm import IncrementalConfig, incremental_sfm
from two_view_init import SeedInitializationError, initialize_seed

_DATA = {}


def reorder(handoff, gt_poses, order):
    """Handoff and ground truth with image `order[k]` renamed to image k."""
    new_id = {old: new for new, old in enumerate(order)}
    keypoints = {new_id[i]: kp for i, kp in handoff["keypoints"].items()}
    K = handoff["K"]
    K = {new_id[i]: k for i, k in K.items()} if isinstance(K, dict) else K
    matches = {}
    for (i, j), m in handoff["matches"].items():
        a, b = new_id[i], new_id[j]
        m = np.asarray(m)
        matches[(a, b) if a < b else (b, a)] = m if a < b else m[:, ::-1]
    gt = {new_id[i]: pose for i, pose in gt_poses.items()}
    return keypoints, K, matches, gt


def _run(job):
    matching, order_name, schedule, run, window = job
    handoff, gt_poses, scan, scan_tree = _DATA["data"]
    n = len(handoff["keypoints"])
    order = list(range(n))
    if order_name == "shuffled":
        order = list(np.random.default_rng(run).permutation(n))
    keypoints, K, matches, gt = reorder(handoff, gt_poses, order)
    if matching == "sequential":
        matches = {(i, j): m for (i, j), m in matches.items() if j - i <= window}
    tracks, _ = build_tracks(matches)

    result = {"matching": matching, "order": order_name, "schedule": schedule, "run": run,
              "n_pairs": len(matches), "n_tracks": len(tracks)}
    try:
        seed_poses, seed_points, pair, _ = initialize_seed(K, keypoints, matches, tracks)
        config = IncrementalConfig(random_seed=run, ba_at_end=(schedule == "end"))
        poses, points, logs = incremental_sfm(K, keypoints, tracks, seed_poses, seed_points,
                                              config)
        result["seed_pair_original_ids"] = [int(order[pair[0]]), int(order[pair[1]])]
        result.update(grade(poses, points, logs, gt, n, scan, scan_tree))
    except SeedInitializationError as error:
        result["error"] = f"no seed: {error}"
    print(f"done {matching} {order_name} {schedule} run {run}: "
          f"{result.get('n_registered', 0)}/{n} registered", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="features_output", help="folder with the saved handoff")
    parser.add_argument("--scene", default="courtyard")
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--scan-dir")
    parser.add_argument("--results", default="results")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--window", type=int, default=3,
                        help="sequential matching: match each image with the next N")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    prefix = os.path.join(args.out, f"{args.scene}_scale{args.scale}")
    with open(prefix + ".pkl", "rb") as f:
        handoff = pickle.load(f)
    with open(prefix + "_gt_EVAL_ONLY.pkl", "rb") as f:
        gt_poses = pickle.load(f)["gt_poses"]
    scan = scan_tree = None
    if args.scan_dir:
        from scipy.spatial import cKDTree
        scan = read_aligned_scans(args.scan_dir)
        scan_tree = cKDTree(scan)
        prepare_scan_metrics(scan)
    _DATA["data"] = (handoff, gt_poses, scan, scan_tree)

    jobs = [(matching, order, schedule, run, args.window)
            for matching in ("exhaustive", "sequential") for order in ("original", "shuffled")
            for schedule in ("none", "end") for run in range(args.runs)]
    with mp.get_context("fork").Pool(args.workers) as pool:
        results = list(pool.imap_unordered(_run, jobs))
    results.sort(key=lambda r: (r["matching"], r["order"] != "original", r["schedule"] != "none",
                                r["run"]))

    os.makedirs(args.results, exist_ok=True)
    path = os.path.join(args.results, f"{args.scene}_order_experiment_window{args.window}.json")
    with open(path, "w") as f:
        json.dump({"window": args.window, "runs": results}, f, indent=2)
    print(f"\nMedian over {args.runs} runs ({args.scene}, sequential window {args.window}):")
    print(format_table(results, ("matching", "order", "schedule")))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
