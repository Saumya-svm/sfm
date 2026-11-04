"""Evaluate a seed reconstruction against ground truth, as in the evaluation plan.

`true_poses` maps image ID -> (R, t), world-to-camera, in the ground truth's
own world frame and scale.
"""

import numpy as np
from scipy.spatial import cKDTree

from two_view_init import _intrinsics, _normalize, _summary, _triangulate


def rotation_error_deg(R_est, R_ref):
    """e_R = arccos((tr(R_ref^T R_est) - 1) / 2), in degrees.

    Computed with arctan2, which gives the same angle but stays accurate near
    zero, where arccos loses precision and can clip to exactly 0.
    """
    difference = R_ref.T @ R_est
    cosine = (np.trace(difference) - 1.0) / 2.0
    axis = np.array(
        [
            difference[2, 1] - difference[1, 2],
            difference[0, 2] - difference[2, 0],
            difference[1, 0] - difference[0, 1],
        ]
    )
    return float(np.degrees(np.arctan2(np.linalg.norm(axis) / 2.0, cosine)))


def translation_error_deg(t_est, t_ref):
    """Angle in degrees between two translation directions."""
    cosine = t_est @ t_ref / (np.linalg.norm(t_est) * np.linalg.norm(t_ref))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def relative_pose(poses, image_i, image_j):
    """Return (R, t, baseline) of image_j in the frame of image_i."""
    R_i, t_i = poses[image_i]
    R_j, t_j = poses[image_j]
    R = R_j @ R_i.T
    t = t_j - R @ t_i
    return R, t, float(np.linalg.norm(t))


def evaluate_seed(K, keypoints, tracks, camera_poses, points3d, seed_pair, true_poses):
    """Return pose errors, and the point error attributable to the pose alone.

    The same tracks are triangulated again with the true relative pose. The
    distance to the estimated points, in units of the seed baseline, shows how
    much point error comes from the pose rather than from the observations.
    """
    image_i, image_j = seed_pair
    R_est, t_est = camera_poses[image_j]
    R_true, t_true, baseline = relative_pose(true_poses, image_i, image_j)

    track_ids = list(points3d)
    keypoint_ids = np.array([(tracks[tid][image_i], tracks[tid][image_j]) for tid in track_ids])
    norm_i = _normalize(keypoints[image_i][keypoint_ids[:, 0]], _intrinsics(K, image_i))
    norm_j = _normalize(keypoints[image_j][keypoint_ids[:, 1]], _intrinsics(K, image_j))
    reference = _triangulate(norm_i, norm_j, R_true, t_true / baseline)
    estimated = np.array([points3d[tid] for tid in track_ids])

    return {
        "rotation_error_deg": rotation_error_deg(R_est, R_true),
        "translation_error_deg": translation_error_deg(t_est, t_true),
        "pose_induced_point_error": _summary(np.linalg.norm(estimated - reference, axis=1)),
    }


def points_in_true_world(points3d, seed_pair, true_poses):
    """Map seed points into the ground-truth world frame, using its scale."""
    image_i, image_j = seed_pair
    R_i, t_i = true_poses[image_i]
    _, _, baseline = relative_pose(true_poses, image_i, image_j)
    return {tid: R_i.T @ (point * baseline - t_i) for tid, point in points3d.items()}


def distances_to_scan(world_points, scan_points):
    """Distance from each point to its nearest laser scan point, in scan units."""
    points = np.array(list(world_points.values()))
    distances, _ = cKDTree(scan_points).query(points)
    return distances
