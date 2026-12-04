"""Two-view geometry on every ranked seed candidate, graded against the ground truth.

The seed stage only reconstructs the top --max_seed_candidates pairs. This runs the
same two-view reconstruction and checks on every candidate pair, to see how many
would pass, how the checks relate to the ground-truth error, and whether the
match-count rank predicts quality.

For each pair it records
    checks    pass, or the first check that fails (as in initialize_seed)
    quality   points x min(median angle / 16 deg, 1), for pairs that pass
    geometry  points, median triangulation angle, reprojection error, from a
              reconstruction with the parallax checks relaxed (POOR_SEED_CONFIG), so
              that failing pairs are measured too
    ground truth (evaluation only): relative rotation error, translation-direction
              error, baseline, and the median distance of the points to the scan

Usage:
    python run_seed_survey.py --out ../data/features_output --scene courtyard \
        --scan-dir ../data/eth3d/courtyard/dslr_scan_eval

Writes results/<scene>_seed_survey.json and prints a summary.
"""

import argparse
import json
import os
import pickle

import numpy as np

from eth3d_check import read_aligned_scans
from scipy.spatial import cKDTree

from seed_evaluation import (
    points_in_true_world,
    relative_pose,
    rotation_error_deg,
    translation_error_deg,
)
from two_view_init import (
    POOR_SEED_CONFIG,
    InitConfig,
    _rank_seed_candidates,
    _reconstruct_pair,
)


def survey(handoff, gt_poses, scan_tree=None):
    K, keypoints, matches, tracks = (handoff[k] for k in ("K", "keypoints", "matches", "tracks"))
    config = InitConfig()
    candidates = _rank_seed_candidates(K, keypoints, matches, tracks, config)
    rows = []
    for rank, candidate in enumerate(candidates, 1):
        pair = candidate["pair"]
        result = _reconstruct_pair(candidate, K, config)
        row = {"rank": rank, "pair": list(pair), "score": candidate["score"],
               "passed": result["failure"] is None, "failure": result["failure"],
               "quality": result["stats"]["quality"] if result["failure"] is None else None}

        relaxed = _reconstruct_pair(candidate, K, POOR_SEED_CONFIG)
        if relaxed["failure"] is None:
            stats = relaxed["stats"]
            R_true, t_true, baseline = relative_pose(gt_poses, *pair)
            row.update(
                n_points=stats["n_points"],
                median_angle_deg=stats["triangulation_angle_deg"]["median"],
                reprojection_median_px=stats["reprojection_error_px"]["median"],
                rotation_error_deg=rotation_error_deg(relaxed["R"], R_true),
                translation_error_deg=translation_error_deg(relaxed["t"], t_true),
                baseline=baseline,
            )
            if scan_tree is not None and relaxed["points3d"]:
                world = points_in_true_world(relaxed["points3d"], pair, gt_poses)
                distances, _ = scan_tree.query(np.array(list(world.values())))
                row["scan_median"] = float(np.median(distances))
        else:
            row["relaxed_failure"] = relaxed["failure"]
        rows.append(row)
    return rows


def summary(rows):
    def med(subset, key):
        values = [r[key] for r in subset if r.get(key) is not None]
        return f"{np.median(values):.3f}" if values else "-"

    passed = [r for r in rows if r["passed"]]
    failed = [r for r in rows if not r["passed"]]
    lines = [f"{len(rows)} ranked pairs: {len(passed)} pass, {len(failed)} fail"]
    reasons = {}
    for r in failed:
        reason = r["failure"].split(" ")[0:3]
        reasons[" ".join(reason)] = reasons.get(" ".join(reason), 0) + 1
    lines += [f"  fail: {n:3d} x {reason}..." for reason, n in sorted(reasons.items(), key=lambda x: -x[1])]
    lines.append(f"{'':12}{'pairs':>6}{'angle med':>11}{'rot err':>9}{'t err':>9}{'reproj px':>11}{'scan m':>9}")
    for name, subset in (("pass", passed), ("fail", failed)):
        lines.append(f"{name:12}{len(subset):>6}" + "".join(
            f"{med(subset, k):>{w}}" for k, w in (("median_angle_deg", 11), ("rotation_error_deg", 9),
                                                  ("translation_error_deg", 9),
                                                  ("reprojection_median_px", 11), ("scan_median", 9))))
    for lo, hi in ((1, 10), (11, 50), (51, 150), (151, len(rows))):
        subset = [r for r in rows if lo <= r["rank"] <= hi]
        if subset:
            lines.append(f"rank {lo}-{hi:<5}{len(subset):>6}" + "".join(
                f"{med(subset, k):>{w}}" for k, w in (("median_angle_deg", 11), ("rotation_error_deg", 9),
                                                      ("translation_error_deg", 9),
                                                      ("reprojection_median_px", 11), ("scan_median", 9)))
                         + f"   pass {sum(r['passed'] for r in subset)}/{len(subset)}")
    best = sorted(passed, key=lambda r: -r["quality"])[:10]
    lines.append("Top 10 by quality (pass): " + ", ".join(
        f"{tuple(r['pair'])} r{r['rank']} t{r['translation_error_deg']:.2f}" for r in best))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="features_output", help="folder with the saved handoff")
    parser.add_argument("--scene", default="courtyard")
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--scan-dir")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()

    prefix = os.path.join(args.out, f"{args.scene}_scale{args.scale}")
    with open(prefix + ".pkl", "rb") as f:
        handoff = pickle.load(f)
    with open(prefix + "_gt_EVAL_ONLY.pkl", "rb") as f:
        gt_poses = pickle.load(f)["gt_poses"]
    scan_tree = cKDTree(read_aligned_scans(args.scan_dir)) if args.scan_dir else None

    rows = survey(handoff, gt_poses, scan_tree)
    os.makedirs(args.results, exist_ok=True)
    path = os.path.join(args.results, f"{args.scene}_seed_survey.json")
    with open(path, "w") as f:
        json.dump(rows, f, indent=1)
    print(summary(rows))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
