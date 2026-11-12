"""Synthetic scenes in the feature handoff format, for testing without real data.

Each scene also returns its ground truth, which real feature output would not have.
"""

from dataclasses import dataclass

import numpy as np

IMAGE_SIZE = (1280, 960)


@dataclass
class SyntheticScene:
    K: np.ndarray
    keypoints: dict
    matches: dict
    tracks: dict
    true_poses: dict  # image ID -> (R, t), world-to-camera
    true_points: dict  # track ID -> (3,) world point


def default_intrinsics():
    return np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 480.0], [0.0, 0.0, 1.0]])


def look_at_pose(center, target=(0.0, 0.0, 0.0)):
    """Return the world-to-camera (R, t) of a camera at `center` facing `target`."""
    center = np.asarray(center, dtype=float)
    forward = np.asarray(target, dtype=float) - center
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.vstack([right, down, forward])
    return R, -R @ center


def orbit_poses(n_images, radius=6.0, step_deg=10.0):
    """Cameras on an arc around the origin, `step_deg` apart."""
    angles = np.radians(step_deg) * (np.arange(n_images) - (n_images - 1) / 2)
    centers = np.column_stack(
        [radius * np.sin(angles), np.zeros(n_images), -radius * np.cos(angles)]
    )
    return {i: look_at_pose(center) for i, center in enumerate(centers)}


def random_points(n_points, rng, half_extent=1.5):
    return rng.uniform(-half_extent, half_extent, size=(n_points, 3))


def make_scene(
    poses=None,
    points=None,
    K=None,
    noise_px=0.3,
    outlier_fraction=0.0,
    n_distractors=50,
    seed=0,
):
    """Project a scene and package it the way the feature stage does.

    Keypoints are shuffled per image, so keypoint IDs differ across images and
    from track IDs, as with real data. Track IDs are offset from zero so that
    code confusing them with array indices fails. Each image also gets
    `n_distractors` keypoints that belong to no track.

    `outlier_fraction` appends wrong correspondences to every pair's matches.
    They are in no track, like mismatches that escaped the feature stage's filtering.
    """
    rng = np.random.default_rng(seed)
    K = default_intrinsics() if K is None else K
    poses = orbit_poses(6) if poses is None else poses
    points = random_points(200, rng) if points is None else points
    width, height = IMAGE_SIZE

    observed = {}  # image ID -> list of (point index, pixel)
    for image_id, (R, t) in poses.items():
        camera = points @ R.T + t
        projected = camera @ K.T
        pixels = projected[:, :2] / projected[:, 2:]
        pixels = pixels + rng.normal(0.0, noise_px, pixels.shape)
        visible = (
            (camera[:, 2] > 0)
            & (pixels[:, 0] >= 0)
            & (pixels[:, 0] < width)
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < height)
        )
        observed[image_id] = [(i, pixels[i]) for i in np.flatnonzero(visible)]

    keypoints = {}
    keypoint_of_point = {}  # (image ID, point index) -> keypoint ID
    for image_id, observations in observed.items():
        distractors = rng.uniform((0, 0), (width, height), size=(n_distractors, 2))
        all_pixels = np.vstack([p for _, p in observations] + [distractors])
        order = rng.permutation(len(all_pixels))
        keypoints[image_id] = all_pixels[order]
        position = np.argsort(order)  # row in all_pixels -> shuffled keypoint ID
        for row, (point_index, _) in enumerate(observations):
            keypoint_of_point[(image_id, point_index)] = int(position[row])

    track_offset = 1000
    tracks = {}
    true_points = {}
    for point_index, point in enumerate(points):
        track = {
            image_id: keypoint_of_point[(image_id, point_index)]
            for image_id in poses
            if (image_id, point_index) in keypoint_of_point
        }
        if len(track) >= 2:
            track_id = track_offset + point_index
            tracks[track_id] = track
            true_points[track_id] = point

    image_ids = sorted(poses)
    matches = {}
    for a, image_i in enumerate(image_ids):
        for image_j in image_ids[a + 1 :]:
            pairs = [
                (track[image_i], track[image_j])
                for track in tracks.values()
                if image_i in track and image_j in track
            ]
            if not pairs:
                continue
            n_outliers = int(round(outlier_fraction * len(pairs)))
            bad = np.column_stack(
                [
                    rng.integers(0, len(keypoints[image_i]), n_outliers),
                    rng.integers(0, len(keypoints[image_j]), n_outliers),
                ]
            )
            pair_matches = np.vstack([np.array(pairs), bad]).astype(np.int64)
            matches[(image_i, image_j)] = pair_matches[rng.permutation(len(pair_matches))]

    return SyntheticScene(K, keypoints, matches, tracks, poses, true_points)
