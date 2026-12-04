"""Bundle adjustment ablation: the same scene and seed with different BA schedules.

Loads the saved feature handoff and seed (run run_pipeline.py once first) and runs
the incremental stage with each schedule, several times with different random
seeds (RANSAC in PnP is random). The ground truth and the laser scan are used only
to grade the result.

Schedules:
    none     no bundle adjustment (the midterm baseline)
    end      one bundle adjustment after the last image
    every5   every 5 registered images, and once at the end
    every1   after every registered image

Usage:
    python run_ba_ablation.py --out ../data/features_output --scene courtyard \
        --scan-dir ../data/eth3d/courtyard/dslr_scan_eval [--runs 5] [--workers 4]
        [--seed-pair I J [--poor-seed]]

--seed-pair recomputes the seed from a forced pair instead of loading the saved
one (for the good vs bad seed comparison); --poor-seed relaxes the parallax checks
as in run_pipeline.py.

Writes results/<scene>_ba_ablation.json (or <scene>_seed_I_J_ba_ablation.json)
and prints a table (medians over runs).
"""

import argparse
import json
import multiprocessing as mp
import os
import pickle

import numpy as np

from eth3d_check import read_aligned_scans
from incremental_sfm import IncrementalConfig, incremental_sfm
from two_view_init import POOR_SEED_CONFIG, initialize_seed
from reconstruction_evaluation import (
    evaluate_reconstruction,
    points_to_gt_world,
    scan_distance_stats,
)
from seed_evaluation import distances_to_scan

SCHEDULES = {
    "none": dict(),
    "end": dict(ba_at_end=True),
    "every5": dict(ba_every=5),
    "every1": dict(ba_every=1),
}

_DATA = {}


def _load(out_dir, scene, scale, scan_dir, seed_pair=None, poor_seed=False):
    prefix = os.path.join(out_dir, f"{scene}_scale{scale}")
    with open(prefix + ".pkl", "rb") as f:
        handoff = pickle.load(f)
    if seed_pair is None:
        with open(prefix + "_seed.pkl", "rb") as f:
            seed = pickle.load(f)
    else:
        poses, points, pair, _ = initialize_seed(
            handoff["K"], handoff["keypoints"], handoff["matches"], handoff["tracks"],
            POOR_SEED_CONFIG if poor_seed else None, tuple(seed_pair))
        seed = {"seed_pair": pair, "camera_poses": poses, "points3d": points}
    print(f"Seed pair {tuple(seed['seed_pair'])}: {len(seed['points3d'])} points", flush=True)
    with open(prefix + "_gt_EVAL_ONLY.pkl", "rb") as f:
        gt_poses = pickle.load(f)["gt_poses"]
    scan = read_aligned_scans(scan_dir) if scan_dir else None
    return handoff, seed, gt_poses, scan


def _run(job):
    schedule, run = job
    handoff, seed, gt_poses, scan = _DATA["data"]
    config = IncrementalConfig(random_seed=run, **SCHEDULES[schedule])
    poses, points, logs = incremental_sfm(handoff["K"], handoff["keypoints"], handoff["tracks"],
                                          seed["camera_poses"], seed["points3d"], config)
    evaluation = evaluate_reconstruction(poses, gt_poses, n_images=len(handoff["keypoints"]))
    result = {
        "schedule": schedule,
        "run": run,
        "n_registered": logs["n_registered"],
        "n_points": logs["n_points"],
        "reprojection_mean_px": logs["reprojection_error_px"]["mean"],
        "position_median_cm": 100 * evaluation["position_error"]["median"],
        "position_max_cm": 100 * evaluation["position_error"]["max"],
        "rotation_median_deg": evaluation["rotation_error_deg"]["median"],
        "runtime_s": logs["runtime_s"],
        "ba_runs": len(logs["bundle_adjustments"]),
        "ba_time_s": sum(b.get("runtime_s", 0.0) for b in logs["bundle_adjustments"]),
    }
    if scan is not None:
        stats = scan_distance_stats(
            distances_to_scan(points_to_gt_world(points, evaluation["sim3"]), scan))
        result["scan_median_cm"] = 100 * stats["median"]
        result["scan_mean_cm"] = 100 * stats["mean"]
        result["within_2cm"] = stats["within_0.02"]
        result["within_5cm"] = stats["within_0.05"]
        result["within_10cm"] = stats["within_0.1"]
    print(f"done {schedule} run {run}: {result['position_median_cm']:.2f} cm, "
          f"{result['runtime_s']:.0f} s", flush=True)
    return result


COLUMNS = [
    ("n_registered", "registered", "{:.0f}"),
    ("n_points", "points", "{:.0f}"),
    ("reprojection_mean_px", "reproj px", "{:.3f}"),
    ("position_median_cm", "pos med cm", "{:.2f}"),
    ("position_max_cm", "pos max cm", "{:.2f}"),
    ("rotation_median_deg", "rot med deg", "{:.3f}"),
    ("scan_median_cm", "scan med cm", "{:.2f}"),
    ("within_5cm", "within 5 cm", "{:.2f}"),
    ("runtime_s", "runtime s", "{:.0f}"),
]


def format_table(results):
    header = f"{'schedule':<9}" + "".join(f"{label:>13}" for _, label, _ in COLUMNS)
    lines = [header]
    for schedule in SCHEDULES:
        rows = [r for r in results if r["schedule"] == schedule]
        if not rows:
            continue
        cells = []
        for key, _, fmt in COLUMNS:
            values = [r[key] for r in rows if key in r]
            cells.append(fmt.format(np.median(values)) if values else "-")
        lines.append(f"{schedule:<9}" + "".join(f"{c:>13}" for c in cells))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="features_output", help="folder with the saved handoff")
    parser.add_argument("--scene", default="courtyard")
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--scan-dir")
    parser.add_argument("--results", default="results")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed-pair", type=int, nargs=2)
    parser.add_argument("--poor-seed", action="store_true")
    parser.add_argument("--schedules", nargs="+", default=list(SCHEDULES), choices=list(SCHEDULES))
    args = parser.parse_args()

    _DATA["data"] = _load(args.out, args.scene, args.scale, args.scan_dir, args.seed_pair,
                          args.poor_seed)
    jobs = [(schedule, run) for schedule in args.schedules for run in range(args.runs)]
    with mp.get_context("fork").Pool(args.workers) as pool:
        results = list(pool.imap_unordered(_run, jobs))
    results.sort(key=lambda r: (list(SCHEDULES).index(r["schedule"]), r["run"]))

    os.makedirs(args.results, exist_ok=True)
    name = args.scene if args.seed_pair is None else "{}_seed_{}_{}".format(args.scene, *args.seed_pair)
    path = os.path.join(args.results, f"{name}_ba_ablation.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nMedian over {args.runs} runs ({args.scene}):")
    print(format_table(results))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
