"""Grade a full reconstruction against ground truth (evaluation only).

The ground-truth poses are never an input to the incremental stage. They are used here, after
the reconstruction is finished, to measure it. Monocular SfM recovers the scene
only up to a similarity (rotation, translation, scale), so the estimate is first
aligned to the ground truth with Umeyama's method on the camera centres.

`gt_poses` maps image ID -> (R, t), world-to-camera, in the ground truth's own
world frame and scale (metres for ETH3D).
"""

import itertools

import numpy as np

from incremental_sfm import camera_center
from seed_evaluation import rotation_error_deg


def umeyama_sim3(source, target):
    """Similarity (s, R, t) minimizing sum |target - (s R source + t)|^2.

    Umeyama, "Least-squares estimation of transformation parameters between two
    point patterns" (PAMI 1991). source and target are (n, 3), n >= 3.
    """
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    mu_s, mu_t = source.mean(axis=0), target.mean(axis=0)
    src, tgt = source - mu_s, target - mu_t
    covariance = tgt.T @ src / len(source)
    U, D, Vt = np.linalg.svd(covariance)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    variance = np.mean(np.sum(src**2, axis=1))
    s = float(np.trace(np.diag(D) @ S) / variance)
    t = mu_t - s * R @ mu_s
    return s, R, t


def apply_sim3(sim3, points):
    s, R, t = sim3
    return s * np.asarray(points, dtype=float) @ R.T + t


def align_to_gt(camera_poses, gt_poses):
    """Sim(3) taking the estimated world frame to the ground-truth world frame."""
    ids = sorted(set(camera_poses) & set(gt_poses))
    if len(ids) < 3:
        raise ValueError("need at least 3 registered cameras with ground truth to align")
    estimated = np.array([camera_center(*camera_poses[i]) for i in ids])
    true = np.array([camera_center(*gt_poses[i]) for i in ids])
    return umeyama_sim3(estimated, true)


def evaluate_reconstruction(camera_poses, gt_poses, n_images=None):
    """Return camera errors after Sim(3) alignment, and the alignment itself.

    * position error: |C_gt - (s R_a C_est + t_a)| per camera (ATE), in GT units,
    * rotation error: angle between R_est R_frame^T and R_gt per camera, where
      R_frame is the best single rotation between the two frames' orientations,
    * relative rotation error over every registered pair; needs no alignment,
      so it cross-checks the other two.
    """
    sim3 = align_to_gt(camera_poses, gt_poses)
    s = sim3[0]
    ids = sorted(set(camera_poses) & set(gt_poses))
    estimated = apply_sim3(sim3, [camera_center(*camera_poses[i]) for i in ids])
    true = np.array([camera_center(*gt_poses[i]) for i in ids])
    position_errors = np.linalg.norm(estimated - true, axis=1)
    # The Sim(3) rotation is poorly fixed when the camera centres lie near a line
    # (rotation about that line), so the rotation errors use the frame rotation
    # that best aligns the camera orientations themselves (chordal L2 mean).
    R_frame = _project_to_rotation(
        sum(gt_poses[i][0].T @ camera_poses[i][0] for i in ids)
    )
    rotation_errors = np.array(
        [rotation_error_deg(camera_poses[i][0] @ R_frame.T, gt_poses[i][0]) for i in ids]
    )
    relative_errors = np.array(
        [
            rotation_error_deg(
                camera_poses[j][0] @ camera_poses[i][0].T, gt_poses[j][0] @ gt_poses[i][0].T
            )
            for i, j in itertools.combinations(ids, 2)
        ]
    )
    extent = float(np.linalg.norm(true.max(axis=0) - true.min(axis=0)))
    n_images = len(gt_poses) if n_images is None else n_images
    return {
        "n_registered": len(ids),
        "n_images": n_images,
        "registration_rate": len(ids) / n_images,
        "sim3_scale": s,
        "camera_extent": extent,
        "position_error": _stats(position_errors),
        "position_error_rmse": float(np.sqrt(np.mean(position_errors**2))),
        "position_error_relative": float(np.sqrt(np.mean(position_errors**2)) / extent)
        if extent > 0 else float("nan"),
        "rotation_error_deg": _stats(rotation_errors),
        "relative_rotation_error_deg": _stats(relative_errors),
        "per_camera": {
            i: {"position_error": float(p), "rotation_error_deg": float(r)}
            for i, p, r in zip(ids, position_errors, rotation_errors)
        },
        "sim3": sim3,
    }


def points_to_gt_world(points3d, sim3):
    """Map reconstructed points into the ground-truth world frame and scale."""
    track_ids = list(points3d)
    if not track_ids:
        return {}
    moved = apply_sim3(sim3, np.array([points3d[tid] for tid in track_ids]))
    return dict(zip(track_ids, moved))


def scan_distance_stats(distances, thresholds=(0.02, 0.05, 0.10)):
    distances = np.asarray(distances, dtype=float)
    stats = _stats(distances)
    for threshold in thresholds:
        stats[f"within_{threshold:g}"] = float(np.mean(distances <= threshold))
    return stats


def format_evaluation(evaluation, units="m"):
    position = evaluation["position_error"]
    rotation = evaluation["rotation_error_deg"]
    relative = evaluation["relative_rotation_error_deg"]
    return "\n".join(
        [
            f"Registered:               {evaluation['n_registered']} / {evaluation['n_images']} "
            f"({100 * evaluation['registration_rate']:.0f}%)",
            f"Sim(3) scale:             {evaluation['sim3_scale']:.4f} {units} per seed baseline",
            f"Camera position error:    median {position['median']:.4f}, "
            f"RMSE {evaluation['position_error_rmse']:.4f}, max {position['max']:.4f} {units} "
            f"({100 * evaluation['position_error_relative']:.2f}% of the "
            f"{evaluation['camera_extent']:.2f} {units} camera extent)",
            f"Camera rotation error:    median {rotation['median']:.3f}, "
            f"mean {rotation['mean']:.3f}, max {rotation['max']:.3f} deg",
            f"Relative rotation error:  median {relative['median']:.3f}, "
            f"max {relative['max']:.3f} deg (all registered pairs, no alignment)",
        ]
    )


def _project_to_rotation(M):
    """Closest rotation matrix to M in the Frobenius norm."""
    U, _, Vt = np.linalg.svd(M)
    return U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def _stats(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "p95": float("nan"),
                "max": float("nan")}
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }
