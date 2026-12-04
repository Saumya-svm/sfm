"""Bundle adjustment on chosen seed candidates.

Ranks the seed candidates as the seed stage does and builds a seed from each of
the top N pairs (or the bottom N with --bottom, or the pairs given with --pairs).
A pair that fails the normal checks is forced through with POOR_SEED_CONFIG and
marked; a pair that cannot be built even then is skipped. Each seed is then run
through the incremental stage with each schedule in --schedules (default: no
bundle adjustment, and one at the end). The ground truth and the laser scan are
used only to grade the result.

Usage:
    python run_seed_ba_ablation.py --out ../data/features_output --scene courtyard \
        --scan-dir ../data/eth3d/courtyard/dslr_scan_eval [--top 10] [--bottom] \
        [--pairs I J ...] [--schedules none end every1] [--runs 3] [--workers 4]

Writes results/<scene>_<top N|bottom N|--name>_seeds_ba[_schedules].json and prints
a none -> end table (medians over runs), sorted by camera position error with
bundle adjustment.
"""

import argparse
import json
import multiprocessing as mp
import os
import pickle

import numpy as np

from eth3d_check import read_aligned_scans
from incremental_sfm import IncrementalConfig, incremental_sfm
from reconstruction_evaluation import (
    evaluate_reconstruction,
    points_to_gt_world,
    scan_distance_stats,
)
from seed_evaluation import distances_to_scan
from two_view_init import (
    POOR_SEED_CONFIG,
    InitConfig,
    SeedInitializationError,
    _rank_seed_candidates,
    initialize_seed,
)

SCHEDULES = {"none": dict(), "end": dict(ba_at_end=True), "every1": dict(ba_every=1)}
DEFAULT_SCHEDULES = ["none", "end"]
_DATA = {}


def _seeds(handoff, top, bottom=False, pairs=None):
    """Seed of each of the top (or bottom, or listed) candidate pairs, by rank."""
    K, keypoints, matches, tracks = (handoff[k] for k in ("K", "keypoints", "matches", "tracks"))
    seeds = {}
    ranked = list(enumerate(_rank_seed_candidates(K, keypoints, matches, tracks, InitConfig()), 1))
    if pairs:
        wanted = {tuple(sorted(p)) for p in pairs}
        chosen = [(rank, c) for rank, c in ranked if tuple(sorted(c["pair"])) in wanted]
    else:
        chosen = ranked[-top:] if bottom else ranked[:top]
    for rank, candidate in chosen:
        pair = candidate["pair"]
        try:
            poses, points, _, _ = initialize_seed(K, keypoints, matches, tracks, None, pair)
            failure = None
        except SeedInitializationError as error:
            failure = "; ".join(str(a["failure"]) for a in error.diagnostics["attempts"])
            try:
                poses, points, _, _ = initialize_seed(K, keypoints, matches, tracks,
                                                      POOR_SEED_CONFIG, pair)
            except SeedInitializationError as forced_error:
                reason = forced_error.diagnostics["attempts"][0]["failure"]
                print(f"{rank:>2} {pair}: cannot start even with relaxed checks: {reason}",
                      flush=True)
                continue
        seeds[pair] = {"rank": rank, "poses": poses, "points": points, "failure": failure}
        print(f"{rank:>2} {pair}: {len(points)} points, "
              f"{'passed' if failure is None else 'FAILED: ' + failure}", flush=True)
    return seeds


def _run(job):
    pair, schedule, run = job
    handoff, seeds, gt_poses, scan = _DATA["data"]
    seed = seeds[pair]
    config = IncrementalConfig(random_seed=run, **SCHEDULES[schedule])
    result = {"pair": list(pair), "rank": seed["rank"], "passed": seed["failure"] is None,
              "schedule": schedule, "run": run}
    try:
        poses, points, logs = incremental_sfm(handoff["K"], handoff["keypoints"], handoff["tracks"],
                                              seed["poses"], seed["points"], config)
        evaluation = evaluate_reconstruction(poses, gt_poses, n_images=len(handoff["keypoints"]))
        result.update(
            n_registered=logs["n_registered"],
            position_median_cm=100 * evaluation["position_error"]["median"],
            position_max_cm=100 * evaluation["position_error"]["max"],
            rotation_median_deg=evaluation["rotation_error_deg"]["median"],
        )
        if scan is not None:
            stats = scan_distance_stats(
                distances_to_scan(points_to_gt_world(points, evaluation["sim3"]), scan))
            result["scan_median_cm"] = 100 * stats["median"]
            result["scan_mean_cm"] = 100 * stats["mean"]
            result.update(within_2cm=stats["within_0.02"], within_5cm=stats["within_0.05"],
                          within_10cm=stats["within_0.1"])
    except Exception as error:  # a failed reconstruction is a result, not a crash
        result["error"] = repr(error)
    print(f"done {pair} {schedule} run {run}", flush=True)
    return result


def format_table(results):
    def median(pair, schedule, key):
        values = [r[key] for r in results
                  if tuple(r["pair"]) == pair and r["schedule"] == schedule and key in r]
        return float(np.median(values)) if values else float("nan")

    pairs = {tuple(r["pair"]): r for r in results}
    lines = [f"{'pair':<10}{'rank':>5}{'checks':>8}{'registered':>12}"
             f"{'pos med cm':>18}{'pos max cm':>18}{'scan med cm':>18}{'BA gain':>9}",
             f"{'':<35}{'none -> end':>18}{'none -> end':>18}{'none -> end':>18}"]
    order = sorted(pairs, key=lambda p: median(p, "end", "position_median_cm"))
    for pair in order:
        r = pairs[pair]
        cells = [f"{median(pair, 'none', k):6.2f} -> {median(pair, 'end', k):5.2f}"
                 for k in ("position_median_cm", "position_max_cm", "scan_median_cm")]
        gain = median(pair, "none", "position_median_cm") / median(pair, "end", "position_median_cm")
        lines.append(f"{str(pair):<10}{r['rank']:>5}{'pass' if r['passed'] else 'FAIL':>8}"
                     f"{median(pair, 'end', 'n_registered'):>12.0f}"
                     + "".join(f"{c:>18}" for c in cells) + f"{gain:>8.1f}x")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="features_output", help="folder with the saved handoff")
    parser.add_argument("--scene", default="courtyard")
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--scan-dir")
    parser.add_argument("--results", default="results")
    parser.add_argument("--top", type=int, default=10, help="number of candidates")
    parser.add_argument("--bottom", action="store_true",
                        help="take the last --top candidates (fewest matches) instead")
    parser.add_argument("--pairs", type=int, nargs=2, action="append", metavar=("I", "J"),
                        help="run these candidate pairs instead (repeatable)")
    parser.add_argument("--name", help="output name in place of top<N>/bottom<N>")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--schedules", nargs="+", default=DEFAULT_SCHEDULES, choices=list(SCHEDULES))
    args = parser.parse_args()

    prefix = os.path.join(args.out, f"{args.scene}_scale{args.scale}")
    with open(prefix + ".pkl", "rb") as f:
        handoff = pickle.load(f)
    with open(prefix + "_gt_EVAL_ONLY.pkl", "rb") as f:
        gt_poses = pickle.load(f)["gt_poses"]
    scan = read_aligned_scans(args.scan_dir) if args.scan_dir else None
    seeds = _seeds(handoff, args.top, args.bottom, args.pairs)
    _DATA["data"] = (handoff, seeds, gt_poses, scan)

    jobs = [(pair, schedule, run) for pair in seeds for schedule in args.schedules
            for run in range(args.runs)]
    with mp.get_context("fork").Pool(args.workers) as pool:
        results = list(pool.imap_unordered(_run, jobs))
    results.sort(key=lambda r: (r["rank"], list(SCHEDULES).index(r["schedule"]), r["run"]))

    os.makedirs(args.results, exist_ok=True)
    suffix = "" if args.schedules == DEFAULT_SCHEDULES else "_" + "_".join(args.schedules)
    which = args.name or f"{'bottom' if args.bottom else 'top'}{args.top}"
    path = os.path.join(args.results, f"{args.scene}_{which}_seeds_ba{suffix}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nMedian over {args.runs} runs ({args.scene}):")
    print(format_table(results))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
