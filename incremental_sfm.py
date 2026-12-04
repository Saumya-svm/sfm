"""Incremental stage: incremental multiview reconstruction of the SfM pipeline.

Consumes the feature stage's K, keypoints and tracks and the seed reconstruction,
and grows it one image at a time, using the conventions in
incremental_sfm_team_responsibilities.md:

    * Poses are world-to-camera: X_cam = R @ X_world + t.
    * The world frame and scale are the ones the seed set up. Without bundle
      adjustment the seed poses are never changed; with it, the first seed
      camera and the seed scale stay fixed and everything else is refined.
    * points3d is keyed by the feature stage's track IDs.

Each new image is registered against the existing map with 2D-3D PnP (a P3P
minimal solver inside RANSAC, then Levenberg-Marquardt refinement), never by
chaining pairwise essential matrices, so every pose stays in one world frame.
PnP and multiview triangulation are written from scratch with NumPy; SciPy is
used only for the least-squares refinement.

Bundle adjustment (bundle_adjustment.py) is optional: config.ba_every runs it
every N registered images, config.ba_at_end once at the end. After each run,
observations that reproject badly are dropped, and points left with fewer than
2 views or too small a ray angle are deleted (their tracks stay, so a later
image can triangulate them again). Both are off by default.
"""

from dataclasses import dataclass
import time

import numpy as np
from scipy.optimize import least_squares

from bundle_adjustment import bundle_adjust


@dataclass(frozen=True)
class IncrementalConfig:
    """Thresholds for image registration and point triangulation."""

    min_correspondences: int = 20  # 2D-3D matches an image needs before PnP is tried
    pnp_reprojection_px: float = 2.0  # RANSAC inlier threshold for PnP
    pnp_confidence: float = 0.999
    pnp_min_iterations: int = 50
    pnp_max_iterations: int = 2000
    min_pnp_inliers: int = 15  # a registration needs at least this many inliers
    min_inlier_ratio: float = 0.3  # and at least this fraction of its correspondences
    max_reprojection_error_px: float = 2.0  # per observation, for points (same as the seed stage)
    min_triangulation_angle_deg: float = 2.0  # largest angle between rays of a point (as the seed stage)
    max_attempts_per_image: int = 3  # a failed image is retried after the map grows
    random_seed: int = 0
    ba_every: int = 0  # bundle adjustment every N registered images (0 = never during growth)
    ba_at_end: bool = False  # one bundle adjustment at the end (always done if ba_every > 0)
    ba_huber_px: float = 2.0  # Huber loss threshold, pixels (1 px stalls the solver on courtyard)
    ba_max_iterations: int = 200  # cap on solver function evaluations per run


class _Map:
    """Mutable state of the reconstruction while it grows."""

    def __init__(self, K, keypoints, tracks, camera_poses, points3d):
        self.K = K
        self.keypoints = keypoints
        self.tracks = tracks
        self.poses = {int(i): (np.array(R, dtype=float), np.array(t, dtype=float).ravel())
                      for i, (R, t) in camera_poses.items()}
        self.points = {int(tid): np.array(X, dtype=float).ravel() for tid, X in points3d.items()}
        # Images whose keypoint was used to estimate / is consistent with each point.
        self.observations = {
            tid: {i for i in tracks[tid] if i in self.poses} for tid in self.points
        }
        # (track ID, image ID) pairs found inconsistent; never used again.
        self.rejected = set()
        # image ID -> list of (track ID, keypoint ID), built once.
        self.tracks_of_image = {}
        for tid, observations in tracks.items():
            for image_id, keypoint_id in observations.items():
                self.tracks_of_image.setdefault(image_id, []).append((tid, keypoint_id))

    def intrinsics(self, image_id):
        return self.K[image_id] if isinstance(self.K, dict) else self.K

    def pixel(self, tid, image_id):
        return self.keypoints[image_id][self.tracks[tid][image_id]]


def incremental_sfm(K, keypoints, tracks, camera_poses, points3d, config=None):
    """Return updated camera_poses, points3d, and diagnostic logs.

    Args:
        K: a shared (3, 3) matrix, or a dict of them keyed by image ID.
        keypoints: dict of image ID -> (N, 2) undistorted pixel coordinates.
        tracks: dict of track ID -> {image ID: keypoint ID}.
        camera_poses: dict of image ID -> (R, t), the seed cameras.
        points3d: dict of track ID -> (3,) point, the seed points.
        config: optional IncrementalConfig.

    The inputs are not modified.
    """
    config = config or IncrementalConfig()
    rng = np.random.default_rng(config.random_seed)
    start = time.time()
    state = _Map(K, keypoints, tracks, camera_poses, points3d)
    fixed_camera, scale_camera = _gauge_cameras(state.poses)
    ba_runs = []
    since_ba = 0  # images registered since the last bundle adjustment

    all_images = set(keypoints)
    attempts = {}  # image ID -> number of failed attempts
    count_at_last_failure = {}  # image ID -> correspondences when it last failed
    failures = {}  # image ID -> list of failure reasons
    steps = [
        {
            "step": 0,
            "image": None,
            "event": "seed",
            "n_registered": len(state.poses),
            "n_points": len(state.points),
        }
    ]

    while True:
        registered_one = False
        for image_id, n_corr in _rank_candidates(state, all_images, config):
            if attempts.get(image_id, 0) >= config.max_attempts_per_image:
                continue
            # Retry a failed image only once the map gives it more to work with.
            if n_corr <= count_at_last_failure.get(image_id, -1):
                continue

            result = _register_image(state, image_id, config, rng)
            if result["failure"] is not None:
                attempts[image_id] = attempts.get(image_id, 0) + 1
                count_at_last_failure[image_id] = n_corr
                failures.setdefault(image_id, []).append(result["failure"])
                continue

            state.poses[image_id] = (result["R"], result["t"])
            n_new_obs, n_rejected_obs, n_retriangulated = _add_observations(
                state, image_id, config
            )
            n_new_points, n_failed_points = _triangulate_new_tracks(state, image_id, config)
            steps.append(
                {
                    "step": len(steps),
                    "image": image_id,
                    "event": "registered",
                    "attempt": attempts.get(image_id, 0) + 1,
                    "n_correspondences": result["n_correspondences"],
                    "n_inliers": result["n_inliers"],
                    "inlier_ratio": result["n_inliers"] / result["n_correspondences"],
                    "ransac_iterations": result["iterations"],
                    "pnp_reprojection_px": result["reprojection_px"],
                    "n_new_observations": n_new_obs,
                    "n_rejected_observations": n_rejected_obs,
                    "n_retriangulated": n_retriangulated,
                    "n_new_points": n_new_points,
                    "n_rejected_new_points": n_failed_points,
                    "n_registered": len(state.poses),
                    "n_points": len(state.points),
                }
            )
            registered_one = True
            since_ba += 1
            if config.ba_every > 0 and since_ba >= config.ba_every:
                ba_runs.append(_run_bundle_adjustment(state, config, fixed_camera, scale_camera))
                since_ba = 0
            break  # re-rank: the map has changed
        if not registered_one:
            break

    if (config.ba_at_end or config.ba_every > 0) and (since_ba > 0 or not ba_runs):
        ba_runs.append(_run_bundle_adjustment(state, config, fixed_camera, scale_camera))

    unregistered = sorted(all_images - set(state.poses))
    errors = _all_reprojection_errors(state)
    track_lengths = np.array([len(obs) for obs in state.observations.values()], dtype=int)
    logs = {
        "registration_order": [s["image"] for s in steps[1:]],
        "steps": steps,
        "failures": failures,
        "unregistered_images": unregistered,
        "unregistered_reasons": {
            i: (failures[i][-1] if i in failures else "too few 2D-3D correspondences")
            for i in unregistered
        },
        "n_images": len(all_images),
        "n_registered": len(state.poses),
        "n_points": len(state.points),
        "n_observations": int(track_lengths.sum()),
        "reprojection_error_px": _summary(errors),
        "reprojection_errors_px": errors,
        "observations_per_point": _summary(track_lengths),
        "track_length_histogram": {
            int(n): int(c) for n, c in zip(*np.unique(track_lengths, return_counts=True))
        },
        "observations": {tid: sorted(obs) for tid, obs in state.observations.items()},
        "bundle_adjustments": ba_runs,
        "runtime_s": time.time() - start,
    }
    return dict(state.poses), dict(state.points), logs


# --------------------------------------------------------------------------------------
# Choosing the next image (task 1) and its 2D-3D correspondences (task 2)
# --------------------------------------------------------------------------------------
def _rank_candidates(state, all_images, config):
    """Unregistered images with enough 2D-3D matches, most matches first."""
    ranked = []
    for image_id in all_images - set(state.poses):
        n = sum(
            1
            for tid, _ in state.tracks_of_image.get(image_id, [])
            if tid in state.points and (tid, image_id) not in state.rejected
        )
        if n >= config.min_correspondences:
            ranked.append((image_id, n))
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked


def correspondences_2d3d(state, image_id):
    """Return track IDs, (n, 3) world points and (n, 2) pixels seen by `image_id`."""
    track_ids, object_points, image_points = [], [], []
    for tid, keypoint_id in state.tracks_of_image.get(image_id, []):
        if tid in state.points and (tid, image_id) not in state.rejected:
            track_ids.append(tid)
            object_points.append(state.points[tid])
            image_points.append(state.keypoints[image_id][keypoint_id])
    return (
        np.array(track_ids, dtype=np.int64),
        np.array(object_points, dtype=float).reshape(-1, 3),
        np.array(image_points, dtype=float).reshape(-1, 2),
    )


# --------------------------------------------------------------------------------------
# Registration with PnP (task 3)
# --------------------------------------------------------------------------------------
def _register_image(state, image_id, config, rng):
    track_ids, X, x = correspondences_2d3d(state, image_id)
    n = len(track_ids)
    result = {"failure": None, "n_correspondences": n}
    if n < max(config.min_correspondences, 4):
        result["failure"] = f"only {n} 2D-3D correspondences"
        return result

    K = state.intrinsics(image_id)
    pnp = pnp_ransac(X, x, K, config, rng)
    if pnp is None:
        result["failure"] = f"PnP RANSAC found no pose from {n} correspondences"
        return result
    R, t, inliers, iterations = pnp
    n_inliers = int(np.count_nonzero(inliers))
    errors = reprojection_errors(X[inliers], R, t, K, x[inliers])
    result.update(R=R, t=t, n_inliers=n_inliers, iterations=iterations,
                  reprojection_px=_summary(errors))
    if n_inliers < config.min_pnp_inliers:
        result["failure"] = f"only {n_inliers} PnP inliers of {n}"
    elif n_inliers / n < config.min_inlier_ratio:
        result["failure"] = f"PnP inlier ratio {n_inliers / n:.2f} is too low ({n_inliers}/{n})"
    elif np.median(errors) > config.pnp_reprojection_px:
        result["failure"] = f"median PnP reprojection {np.median(errors):.2f} px is too high"
    return result


def pnp_ransac(X, x, K, config=None, rng=None):
    """Estimate a world-to-camera pose from 2D-3D matches.

    P3P on random 3-point samples inside RANSAC, scored by reprojection error in
    pixels (inliers must also be in front of the camera). The best model is
    refined on its inliers with Levenberg-Marquardt, the inliers are reselected
    with the refined pose, and the pose is refined once more.

    Returns (R, t, inlier_mask, iterations), or None if no sample gave a pose.
    """
    config = config or IncrementalConfig()
    rng = np.random.default_rng(0) if rng is None else rng
    X = np.asarray(X, dtype=float)
    x = np.asarray(x, dtype=float)
    n = len(X)
    if n < 4:
        return None
    bearings = pixels_to_bearings(x, K)
    threshold = config.pnp_reprojection_px

    best = None  # (n_inliers, error_sum, R, t, mask)
    needed = config.pnp_max_iterations
    iteration = 0
    while iteration < min(needed, config.pnp_max_iterations):
        iteration += 1
        sample = rng.choice(n, 3, replace=False)
        P = X[sample]
        # Nearly collinear world points give no unique pose.
        if np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0])) < 1e-12:
            continue
        for R, t in p3p(bearings[sample], P):
            errors, in_front = _errors_and_depth(X, R, t, K, x)
            mask = in_front & (errors <= threshold)
            n_inliers = int(np.count_nonzero(mask))
            score = (n_inliers, -float(np.sum(errors[mask])))
            if best is None or score > best[0]:
                best = (score, R, t, mask)
                ratio = n_inliers / n
                if ratio > 0:
                    needed = max(
                        config.pnp_min_iterations,
                        _ransac_iterations(ratio, 3, config.pnp_confidence),
                    )
        if iteration >= config.pnp_max_iterations:
            break

    if best is None or np.count_nonzero(best[3]) < 4:
        return None
    _, R, t, mask = best
    for _ in range(2):
        R, t = refine_pose(R, t, X[mask], x[mask], K)
        errors, in_front = _errors_and_depth(X, R, t, K, x)
        new_mask = in_front & (errors <= threshold)
        if np.count_nonzero(new_mask) < 4:
            break
        mask = new_mask
    return R, t, mask, iteration


def _ransac_iterations(inlier_ratio, sample_size, confidence):
    probability = inlier_ratio**sample_size
    if probability >= 1.0:
        return 1
    if probability <= 0.0:
        return np.iinfo(np.int32).max
    return int(np.ceil(np.log(1.0 - confidence) / np.log(1.0 - probability)))


def p3p(bearings, world_points):
    """Grunert's P3P solution: up to four poses from three 2D-3D matches.

    Args:
        bearings: (3, 3) unit viewing rays of the three pixels in the camera frame.
        world_points: (3, 3) matching world points.

    Returns a list of (R, t), world-to-camera. Follows Haralick et al., "Review
    and analysis of solutions of the three point perspective pose estimation
    problem" (IJCV 1994): solve a quartic for the ratio of distances along the
    rays, then align the three camera-frame points with the world points.
    """
    f1, f2, f3 = bearings
    P1, P2, P3 = world_points
    a2 = float(np.sum((P2 - P3) ** 2))
    b2 = float(np.sum((P1 - P3) ** 2))
    c2 = float(np.sum((P1 - P2) ** 2))
    if min(a2, b2, c2) < 1e-18:
        return []
    cos_alpha = float(f2 @ f3)
    cos_beta = float(f1 @ f3)
    cos_gamma = float(f1 @ f2)

    amc = (a2 - c2) / b2
    apc = (a2 + c2) / b2
    bmc = (b2 - c2) / b2
    bma = (b2 - a2) / b2
    A4 = (amc - 1) ** 2 - 4 * c2 / b2 * cos_alpha**2
    A3 = 4 * (
        amc * (1 - amc) * cos_beta
        - (1 - apc) * cos_alpha * cos_gamma
        + 2 * c2 / b2 * cos_alpha**2 * cos_beta
    )
    A2 = 2 * (
        amc**2
        - 1
        + 2 * amc**2 * cos_beta**2
        + 2 * bmc * cos_alpha**2
        - 4 * apc * cos_alpha * cos_beta * cos_gamma
        + 2 * bma * cos_gamma**2
    )
    A1 = 4 * (
        -amc * (1 + amc) * cos_beta
        + 2 * a2 / b2 * cos_gamma**2 * cos_beta
        - (1 - apc) * cos_alpha * cos_gamma
    )
    A0 = (1 + amc) ** 2 - 4 * a2 / b2 * cos_gamma**2

    coefficients = np.array([A4, A3, A2, A1, A0])
    if not np.all(np.isfinite(coefficients)) or np.all(np.abs(coefficients) < 1e-15):
        return []
    roots = np.roots(coefficients)

    solutions = []
    for v in roots:
        if abs(v.imag) > 1e-6 * max(1.0, abs(v.real)):
            continue
        v = v.real
        if v <= 0:
            continue
        denominator = 2 * (cos_gamma - v * cos_alpha)
        if abs(denominator) < 1e-12:
            continue
        u = ((-1 + amc) * v**2 - 2 * amc * cos_beta * v + 1 + amc) / denominator
        if u <= 0:
            continue
        s1_squared = c2 / (1 + u**2 - 2 * u * cos_gamma)
        if s1_squared <= 0:
            continue
        s1 = np.sqrt(s1_squared)
        camera_points = np.array([s1 * f1, u * s1 * f2, v * s1 * f3])
        R, t = kabsch(world_points, camera_points)
        solutions.append((R, t))
    return solutions


def kabsch(world_points, camera_points):
    """Rigid (R, t) with camera_points ~= world_points @ R.T + t (least squares)."""
    world_mean = world_points.mean(axis=0)
    camera_mean = camera_points.mean(axis=0)
    H = (world_points - world_mean).T @ (camera_points - camera_mean)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, camera_mean - R @ world_mean


def refine_pose(R, t, X, x, K):
    """Minimize the pixel reprojection error of (R, t) with Levenberg-Marquardt."""
    if len(X) < 4:
        return R, t

    def residuals(params):
        rotation = rodrigues(params[:3]) @ R
        camera = X @ rotation.T + params[3:]
        projected = camera @ K.T
        return (projected[:, :2] / projected[:, 2:] - x).ravel()

    initial = np.concatenate([np.zeros(3), t])
    method = "lm" if 2 * len(X) >= 6 else "trf"
    solution = least_squares(residuals, initial, method=method)
    return rodrigues(solution.x[:3]) @ R, solution.x[3:]


def rodrigues(rotation_vector):
    """Rotation matrix of an axis-angle vector."""
    theta = np.linalg.norm(rotation_vector)
    if theta < 1e-12:
        kx, ky, kz = rotation_vector
        return np.eye(3) + np.array([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]])
    k = rotation_vector / theta
    K_cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * K_cross + (1 - np.cos(theta)) * K_cross @ K_cross


# --------------------------------------------------------------------------------------
# Adding the camera's observations (task 4)
# --------------------------------------------------------------------------------------
def _add_observations(state, image_id, config):
    """Attach the new image's keypoints to existing points that agree with them.

    A keypoint that disagrees is marked rejected; the point keeps its other
    views. Each point that gained a view is triangulated again from all its
    views, and the new estimate replaces the old one if it fits every view.
    Returns (n_added, n_rejected, n_retriangulated).
    """
    R, t = state.poses[image_id]
    K = state.intrinsics(image_id)
    track_ids, X, x = correspondences_2d3d(state, image_id)
    if len(track_ids) == 0:
        return 0, 0, 0
    errors, in_front = _errors_and_depth(X, R, t, K, x)
    good = in_front & (errors <= config.max_reprojection_error_px)

    n_retriangulated = 0
    for tid, ok in zip(track_ids.tolist(), good):
        if not ok:
            state.rejected.add((tid, image_id))
            continue
        state.observations[tid].add(image_id)
        views = sorted(state.observations[tid])
        point = triangulate_multiview(
            [state.pixel(tid, i) for i in views],
            [state.poses[i] for i in views],
            [state.intrinsics(i) for i in views],
        )
        if point is not None and _fits_all_views(state, point, tid, views, config):
            state.points[tid] = point
            n_retriangulated += 1
    return int(np.count_nonzero(good)), int(np.count_nonzero(~good)), n_retriangulated


def _fits_all_views(state, point, tid, views, config):
    for image_id in views:
        R, t = state.poses[image_id]
        error, in_front = _errors_and_depth(
            point[None], R, t, state.intrinsics(image_id), state.pixel(tid, image_id)[None]
        )
        if not in_front[0] or error[0] > config.max_reprojection_error_px:
            return False
    return True


# --------------------------------------------------------------------------------------
# New points (tasks 5 and 6)
# --------------------------------------------------------------------------------------
def _triangulate_new_tracks(state, image_id, config):
    """Triangulate tracks that the new image makes visible in >= 2 registered views.

    Only tracks through the new image can have changed since the last step.
    Returns (n_added, n_rejected).
    """
    n_added = n_rejected = 0
    for tid, _ in state.tracks_of_image.get(image_id, []):
        if tid in state.points:
            continue
        views = [
            i for i in state.tracks[tid]
            if i in state.poses and (tid, i) not in state.rejected
        ]
        if len(views) < 2:
            continue
        point, kept = triangulate_and_filter(
            [state.pixel(tid, i) for i in views],
            [state.poses[i] for i in views],
            [state.intrinsics(i) for i in views],
            config,
        )
        if point is None:
            n_rejected += 1
            continue
        state.points[tid] = point
        state.observations[tid] = {views[k] for k in kept}
        for k, image in enumerate(views):
            if k not in kept:
                state.rejected.add((tid, image))
        n_added += 1
    return n_added, n_rejected


def triangulate_multiview(pixels, poses, intrinsics):
    """Linear (DLT) triangulation of one point from two or more views.

    Each view adds the rows x * P3 - P1 and y * P3 - P2 of its camera matrix in
    normalized coordinates; the point is the null vector of the stacked rows.
    Returns None for a point at infinity.
    """
    rows = []
    for pixel, (R, t), K in zip(pixels, poses, intrinsics):
        normalized = np.linalg.solve(K, np.array([pixel[0], pixel[1], 1.0]))
        normalized = normalized[:2] / normalized[2]
        P = np.hstack([R, np.reshape(t, (3, 1))])
        rows.append(normalized[0] * P[2] - P[0])
        rows.append(normalized[1] * P[2] - P[1])
    A = np.array(rows)
    _, _, Vt = np.linalg.svd(A)
    homogeneous = Vt[-1]
    if abs(homogeneous[3]) < 1e-12:
        return None
    return homogeneous[:3] / homogeneous[3]


def triangulate_and_filter(pixels, poses, intrinsics, config):
    """Triangulate one track and check it.

    A view where the point is behind the camera or reprojects more than the
    threshold away is dropped, and the point is solved again from the rest. The
    point must keep >= 2 views and a ray angle >= the minimum.
    Returns (point, kept view indices) or (None, []).
    """
    kept = list(range(len(pixels)))
    while len(kept) >= 2:
        point = triangulate_multiview(
            [pixels[k] for k in kept], [poses[k] for k in kept], [intrinsics[k] for k in kept]
        )
        if point is None or not np.all(np.isfinite(point)):
            return None, []
        errors = []
        for k in kept:
            R, t = poses[k]
            error, in_front = _errors_and_depth(point[None], R, t, intrinsics[k], np.asarray(pixels[k])[None])
            errors.append(error[0] if in_front[0] else np.inf)
        errors = np.array(errors)
        if np.all(errors <= config.max_reprojection_error_px):
            if max_ray_angle_deg(point, [poses[k] for k in kept]) < config.min_triangulation_angle_deg:
                return None, []
            return point, kept
        del kept[int(np.argmax(errors))]  # drop the worst view and try again
    return None, []


def camera_center(R, t):
    """C_w = -R^T t."""
    return -R.T @ np.ravel(t)


def max_ray_angle_deg(point, poses):
    """Largest angle between the viewing rays of a point, in degrees."""
    rays = np.array([point - camera_center(R, t) for R, t in poses])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    cosines = np.clip(rays @ rays.T, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosines.min())))


# --------------------------------------------------------------------------------------
# Bundle adjustment
# --------------------------------------------------------------------------------------
def _gauge_cameras(poses):
    """The seed camera at the world origin (held fixed) and the other seed camera (sets scale)."""
    if not poses:
        return None, None
    ids = sorted(poses)
    fixed = next((i for i in ids
                  if np.allclose(poses[i][0], np.eye(3)) and np.allclose(poses[i][1], 0)), ids[0])
    others = [i for i in ids if i != fixed]
    return fixed, (others[0] if others else None)


def _run_bundle_adjustment(state, config, fixed_camera, scale_camera):
    """Refine all poses and points of the map, then drop what no longer fits."""
    record = {}
    if fixed_camera is None or len(state.poses) < 2 or not state.points:
        record["skipped"] = True
        return record
    observations = [(image_id, tid, state.pixel(tid, image_id))
                    for tid, views in state.observations.items() for image_id in views]
    poses, points, stats = bundle_adjust(
        state.K, observations, state.poses, state.points, fixed_camera, scale_camera,
        huber_px=config.ba_huber_px, max_iterations=config.ba_max_iterations,
    )
    state.poses.update(poses)
    state.points.update(points)
    record.update(stats)
    record.update(_filter_after_bundle_adjustment(state, config))
    return record


def _filter_after_bundle_adjustment(state, config):
    """Drop observations over the reprojection threshold or behind the camera; delete points
    left with fewer than 2 views or a ray angle under the minimum."""
    n_removed_obs = 0
    deleted = []
    for tid in list(state.points):
        point = state.points[tid]
        for image_id in sorted(state.observations[tid]):
            R, t = state.poses[image_id]
            error, in_front = _errors_and_depth(point[None], R, t, state.intrinsics(image_id),
                                                state.pixel(tid, image_id)[None])
            if not in_front[0] or error[0] > config.max_reprojection_error_px:
                state.observations[tid].discard(image_id)
                state.rejected.add((tid, image_id))
                n_removed_obs += 1
        views = sorted(state.observations[tid])
        if len(views) < 2 or max_ray_angle_deg(
                point, [state.poses[i] for i in views]) < config.min_triangulation_angle_deg:
            deleted.append(tid)
    for tid in deleted:
        del state.points[tid]
        del state.observations[tid]
    return {"n_removed_observations": n_removed_obs, "n_deleted_points": len(deleted)}


# --------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------
def pixels_to_bearings(pixels, K):
    """Unit viewing rays, in the camera frame, of (n, 2) pixels."""
    homogeneous = np.column_stack([pixels, np.ones(len(pixels))])
    rays = homogeneous @ np.linalg.inv(K).T
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def _errors_and_depth(X, R, t, K, x):
    camera = X @ R.T + t
    depth = camera[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        projected = camera @ K.T
        errors = np.linalg.norm(projected[:, :2] / projected[:, 2:] - x, axis=1)
    errors = np.where(np.isfinite(errors), errors, np.inf)
    return errors, depth > 0


def reprojection_errors(X, R, t, K, x):
    """Pixel distance between projected points and their keypoints."""
    return _errors_and_depth(np.asarray(X, float), R, t, K, np.asarray(x, float))[0]


def _all_reprojection_errors(state):
    errors = []
    for tid, views in state.observations.items():
        for image_id in views:
            R, t = state.poses[image_id]
            errors.append(
                reprojection_errors(
                    state.points[tid][None], R, t, state.intrinsics(image_id),
                    state.pixel(tid, image_id)[None],
                )[0]
            )
    return np.array(errors)


def _summary(values):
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


def format_log(logs, image_names=None):
    """Return a plain-text report of an incremental reconstruction."""

    def name(image_id):
        return f"{image_id} ({image_names[image_id]})" if image_names else str(image_id)

    error = logs["reprojection_error_px"]
    lines = [
        f"Registered images:     {logs['n_registered']} / {logs['n_images']}",
        f"3D points:             {logs['n_points']}",
        f"Observations:          {logs['n_observations']} "
        f"(mean {logs['observations_per_point']['mean']:.2f} per point)",
        "Reprojection error px: "
        f"mean {error['mean']:.3f}, median {error['median']:.3f}, "
        f"p95 {error['p95']:.3f}, max {error['max']:.3f}",
        f"Runtime:               {logs['runtime_s']:.1f} s",
        "",
        f"{'step':>4} {'image':>6} {'corr':>6} {'inl':>6} {'ratio':>6} {'pnp px':>7} "
        f"{'+obs':>6} {'-obs':>5} {'+pts':>6} {'points':>7}",
    ]
    for s in logs["steps"][1:]:
        lines.append(
            f"{s['step']:>4} {s['image']:>6} {s['n_correspondences']:>6} {s['n_inliers']:>6} "
            f"{s['inlier_ratio']:>6.2f} {s['pnp_reprojection_px']['median']:>7.3f} "
            f"{s['n_new_observations']:>6} {s['n_rejected_observations']:>5} "
            f"{s['n_new_points']:>6} {s['n_points']:>7}"
        )
    if logs.get("bundle_adjustments"):
        lines.append("")
        lines.append("Bundle adjustment runs:")
        lines.append(f"{'cams':>5} {'points':>7} {'obs':>7} {'px before':>10} "
                     f"{'px after':>9} {'-obs':>6} {'-pts':>5} {'evals':>6} {'s':>6}")
        for b in logs["bundle_adjustments"]:
            if b.get("skipped"):
                continue
            lines.append(
                f"{b['n_cameras']:>5} {b['n_points']:>7} "
                f"{b['n_observations']:>7} {b['reprojection_before_px']['mean']:>10.3f} "
                f"{b['reprojection_after_px']['mean']:>9.3f} {b['n_removed_observations']:>6} "
                f"{b['n_deleted_points']:>5} {b['evaluations']:>6} {b['runtime_s']:>6.1f}"
            )
    if logs["failures"]:
        lines.append("")
        lines.append("Failed attempts:")
        for image_id, reasons in sorted(logs["failures"].items()):
            lines.append(f"  {name(image_id)}: {'; '.join(reasons)}")
    if logs["unregistered_images"]:
        lines.append("Not registered:")
        for image_id in logs["unregistered_images"]:
            lines.append(f"  {name(image_id)}: {logs['unregistered_reasons'][image_id]}")
    return "\n".join(lines)
