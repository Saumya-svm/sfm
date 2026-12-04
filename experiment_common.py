"""Grading and tables shared by the final experiments (order, intrinsics, Tanks and Temples).

The ground truth and the scan are used only here, after a reconstruction is finished.
"""

import numpy as np

from reconstruction_evaluation import (
    apply_sim3,
    chamfer_distance,
    prepare_chamfer_reference,
    evaluate_reconstruction,
)


_SCAN_REFERENCES = {}

def prepare_scan_metrics(scan):
    """Cache a reconstruction-independent reference once per loaded scan."""
    key = id(scan)
    if key not in _SCAN_REFERENCES:
        _SCAN_REFERENCES[key] = (scan, prepare_chamfer_reference(scan))
    return _SCAN_REFERENCES[key][1]


def grade(poses, points, logs, gt_poses, n_images, scan=None, scan_tree=None,
          chamfer_reference=None):
    """Camera, point and (with a scan) Chamfer metrics of one reconstruction."""
    result = {
        "n_registered": len(poses),
        "n_points": len(points),
        "reprojection_mean_px": logs["reprojection_error_px"]["mean"] if logs else None,
        "ba_runs": len(logs.get("bundle_adjustments", [])) if logs else 0,
    }
    centres = np.array([-R.T @ t for R, t in gt_poses.values()])
    reference_extent = float(np.linalg.norm(np.ptp(centres, axis=0)))
    result["reference_camera_extent"] = reference_extent
    common = [i for i in poses if i in gt_poses]
    if len(common) < 3:
        return result
    evaluation = evaluate_reconstruction(poses, gt_poses, n_images=n_images)
    result.update(
        position_median=evaluation["position_error"]["median"],
        position_max=evaluation["position_error"]["max"],
        rotation_median_deg=evaluation["rotation_error_deg"]["median"],
        camera_extent=evaluation.get("camera_extent"),
        position_median_percent=100 * evaluation["position_error"]["median"] / reference_extent,
        position_max_percent=100 * evaluation["position_error"]["max"] / reference_extent,
    )
    if scan is not None and points:
        world = apply_sim3(evaluation["sim3"], np.array(list(points.values())))
        reference = chamfer_reference if chamfer_reference is not None else prepare_scan_metrics(scan)
        chamfer = chamfer_distance(world, reference=reference)
        if scan_tree is None:
            from scipy.spatial import cKDTree
            scan_tree = cKDTree(scan)
        full_scan_distances, _ = scan_tree.query(world)
        result.update(
            # one-sided Chamfer distance: our points -> nearest point of the full scan
            scan_median=float(np.median(full_scan_distances)),
            scan_mean=float(np.mean(full_scan_distances)),
            # ETH3D-style accuracy: share of points within a distance of the scan
            accuracy_2cm=float(np.mean(full_scan_distances <= 0.02)),
            accuracy_5cm=float(np.mean(full_scan_distances <= 0.05)),
            accuracy_10cm=float(np.mean(full_scan_distances <= 0.10)),
            chamfer_n_reference=chamfer["n_scan_points"],
            chamfer=chamfer["chamfer"],
            accuracy_mean=chamfer["accuracy_mean"],
            completeness_mean=chamfer["completeness_mean"],
            completeness_median=chamfer["completeness_median"],
        )
    return result


COLUMNS = [
    ("n_registered", "registered", "{:.0f}", 1),
    ("n_points", "points", "{:.0f}", 1),
    ("position_median", "pos med ref", "{:.5f}", 1),
    ("position_max", "pos max ref", "{:.5f}", 1),
    ("rotation_median_deg", "rot med deg", "{:.3f}", 1),
    ("scan_median", "scan med ref", "{:.5f}", 1),
    ("chamfer", "chamfer ref", "{:.5f}", 1),
    ("accuracy_mean", "acc mean ref", "{:.5f}", 1),
    ("completeness_mean", "comp mean ref", "{:.5f}", 1),
]


def format_table(results, keys, columns=COLUMNS):
    """Median over runs of each column, one row per distinct value of `keys`."""
    groups = {}
    for r in results:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    width = max(len(" ".join(map(str, g))) for g in groups) + 2
    lines = [f"{'condition':<{width}}{'ok runs':>8}" + "".join(f"{c[1]:>13}" for c in columns)]
    for group, rows in groups.items():
        ok = [r for r in rows if "error" not in r]
        cells = []
        for key, _, fmt, scale in columns:
            values = [r[key] * scale for r in ok if r.get(key) is not None]
            cells.append(fmt.format(np.median(values)) if values else "-")
        lines.append(f"{' '.join(map(str, group)):<{width}}{len(ok):>4}/{len(rows):<3}"
                     + "".join(f"{c:>13}" for c in cells))
    return "\n".join(lines)
