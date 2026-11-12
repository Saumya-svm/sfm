"""Seed stage: two-view initialization of the incremental SfM pipeline.

Consumes the feature stage's output and produces the seed reconstruction for the incremental stage,
using the conventions in incremental_sfm_team_responsibilities.md:

    * Poses are world-to-camera: X_cam = R @ X_world + t.
    * The first image of seed_pair is the world origin (R = I, t = 0).
    * The seed translation has unit length; absolute scale is unknown.
    * matches[(i, j)] rows are (keypoint_id_in_i, keypoint_id_in_j).
    * points3d is keyed by the feature stage's track IDs.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class InitConfig:
    """Thresholds for seed selection and point filtering."""

    ransac_threshold_px: float = 1.0  # epipolar distance for E and H inliers
    ransac_confidence: float = 0.999
    max_reprojection_error_px: float = 2.0  # per view
    min_triangulation_angle_deg: float = 2.0  # per point
    min_seed_matches: int = 30  # track-linked matches a candidate pair must have
    min_seed_points: int = 20  # accepted 3D points a seed must produce
    min_median_angle_deg: float = 3.0  # median parallax a seed must have
    min_homography_spread: float = 0.1  # below this, a homography means little motion
    max_seed_candidates: int = 10  # pairs to compare; more are tried only if all fail
    target_seed_angle_deg: float = 16.0  # parallax beyond this earns a seed no credit
    max_cycle_rotation_deg: float = 5.0  # disagreement with rotations via other images
    max_cycle_views: int = 5  # third images used for that comparison
    min_view_inlier_ratio: float = 0.5  # median PnP inlier ratio over other images
    max_verification_views: int = 3  # other images used to verify a seed
    min_verification_points: int = 12  # seed points another image must see to be used


# For the poor-seed experiment: lets a forced near-identical pair through the
# parallax checks, which exist precisely to reject such a pair.
POOR_SEED_CONFIG = InitConfig(
    min_triangulation_angle_deg=0.0,
    min_median_angle_deg=0.0,
    max_cycle_rotation_deg=180.0,
    min_view_inlier_ratio=0.0,
)

# recoverPose ignores points further than this many baselines away, 50 by default.
# Nearly every point of a narrow pair is that far, so effectively remove the limit.
_NO_DISTANCE_LIMIT = 1e9


class SeedInitializationError(RuntimeError):
    """No image pair produced a valid seed. `diagnostics` says why each failed."""

    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


def initialize_seed(K, keypoints, matches, tracks, config=None, seed_pair=None):
    """Return camera_poses, points3d, seed_pair, and diagnostics.

    Args:
        K: a shared (3, 3) matrix, or a dict of them keyed by image ID.
        keypoints: dict of image ID -> (N, 2) undistorted pixel coordinates.
        matches: dict of (image_i, image_j) -> (M, 2) keypoint-ID pairs.
        tracks: dict of track ID -> {image ID: keypoint ID}.
        config: optional InitConfig.
        seed_pair: optional (image_i, image_j) to use instead of choosing a pair.
            It must still pass the filters in `config`; see POOR_SEED_CONFIG.

    Raises:
        SeedInitializationError: if no image pair gives a valid seed.
    """
    config = config or InitConfig()
    if seed_pair is None:
        candidates = _rank_seed_candidates(K, keypoints, matches, tracks, config)
    else:
        candidates = [_forced_candidate(seed_pair, K, keypoints, matches, tracks, config)]

    attempts = []
    best = None
    rotation_cache = {}
    for candidate in candidates:
        if best is not None and len(attempts) >= config.max_seed_candidates:
            break
        result = _reconstruct_pair(candidate, K, config)
        if result["failure"] is None:
            _check_rotation_cycles(
                result, candidate["pair"], K, keypoints, matches, config, rotation_cache
            )
        if result["failure"] is None:
            _verify_with_other_views(result, candidate["pair"], K, keypoints, tracks, config)
        succeeded = result["failure"] is None
        attempts.append(
            {
                "pair": candidate["pair"],
                "score": candidate["score"],
                "homography_ratio": candidate["homography_ratio"],
                "homography_spread": candidate["homography_spread"],
                "quality": result["stats"]["quality"] if succeeded else None,
                "failure": result["failure"],
            }
        )
        if succeeded and (best is None or result["stats"]["quality"] > best["stats"]["quality"]):
            best = result

    if best is None:
        raise SeedInitializationError(
            f"No valid seed pair among {len(matches)} matched pairs "
            f"({len(attempts)} were tried).",
            {"attempts": attempts},
        )

    image_i, image_j = best["stats"]["seed_pair"]
    camera_poses = {
        image_i: (np.eye(3), np.zeros(3)),
        image_j: (best["R"], best["t"]),
    }
    diagnostics = {**best["stats"], "attempts": attempts}
    return camera_poses, best["points3d"], (image_i, image_j), diagnostics


def _check_rotation_cycles(result, pair, K, keypoints, matches, config, cache):
    """Reject a pose whose rotation disagrees with the route through other images.

    Two views alone cannot expose a wrong pose: false matches from repeated
    structure can agree on one, and every point then passes the two-view
    filters. The rotation i -> k -> j uses different matches, so it still shows
    the true rotation i -> j. On real data this difference closely tracks the
    true rotation error.

    One route cannot show which side of its triangle is wrong, so rejecting
    takes at least two routes. A pair with fewer is left as it is.
    """
    image_i, image_j = pair
    images = {image_id for key in matches for image_id in key} - {image_i, image_j}
    partners = []
    for image_k in images:
        strength = min(_match_count(matches, image_i, image_k), _match_count(matches, image_k, image_j))
        if strength >= config.min_seed_matches:
            partners.append((strength, image_k))
    partners.sort(key=lambda partner: partner[0], reverse=True)

    errors = []
    for _, image_k in partners[: config.max_cycle_views]:
        R_ik = _relative_rotation(image_i, image_k, K, keypoints, matches, config, cache)
        R_kj = _relative_rotation(image_k, image_j, K, keypoints, matches, config, cache)
        if R_ik is not None and R_kj is not None:
            difference = R_kj @ R_ik @ result["R"].T
            errors.append(float(np.degrees(np.linalg.norm(cv2.Rodrigues(difference)[0]))))

    cycle_error = float(np.median(errors)) if errors else None
    result["stats"]["cycle_rotation_error_deg"] = cycle_error
    if len(errors) >= 2 and cycle_error > config.max_cycle_rotation_deg:
        result["failure"] = f"rotation disagrees with other images by {cycle_error:.1f} deg"


def _match_count(matches, image_a, image_b):
    pair_matches = matches.get((image_a, image_b), matches.get((image_b, image_a)))
    return 0 if pair_matches is None else len(pair_matches)


def _relative_rotation(image_a, image_b, K, keypoints, matches, config, cache):
    """Return the rotation from image_a to image_b, or None if it cannot be found."""
    key = (image_a, image_b) if (image_a, image_b) in matches else (image_b, image_a)
    if key not in cache:
        cache[key] = _estimate_rotation(key, K, keypoints, matches[key], config)
    rotation = cache[key]
    if rotation is None:
        return None
    return rotation if key == (image_a, image_b) else rotation.T


def _estimate_rotation(pair, K, keypoints, pair_matches, config):
    image_i, image_j = pair
    K_i, K_j = _intrinsics(K, image_i), _intrinsics(K, image_j)
    norm_i = _normalize(keypoints[image_i][pair_matches[:, 0]], K_i)
    norm_j = _normalize(keypoints[image_j][pair_matches[:, 1]], K_j)
    try:
        E, mask = cv2.findEssentialMat(
            norm_i,
            norm_j,
            np.eye(3),
            method=cv2.RANSAC,
            prob=config.ransac_confidence,
            threshold=_normalized_threshold(K_i, K_j, config),
        )
        if E is None or mask is None or E.shape[0] < 3:
            return None
        _, R, _, _, _ = cv2.recoverPose(
            E[:3], norm_i, norm_j, np.eye(3), distanceThresh=_NO_DISTANCE_LIMIT, mask=mask.copy()
        )
    except cv2.error:
        return None
    return R


def _verify_with_other_views(result, pair, K, keypoints, tracks, config):
    """Remove points that other images contradict, updating `result`.

    Each other image is registered with PnP. Seed points that a well-fitting
    view disagrees with are dropped, and a seed that fits most views poorly
    fails. The inlier ratio alone is a weak test of the pose, because PnP can
    fit a few points or shared false matches, so _check_rotation_cycles does
    that job. A pair with no usable other image is left as it is.
    """
    points3d = result["points3d"]
    observers = {}
    for track_id in points3d:
        for image_id in tracks[track_id]:
            if image_id not in pair:
                observers.setdefault(image_id, []).append(track_id)
    views = sorted(observers, key=lambda image_id: len(observers[image_id]), reverse=True)
    views = [v for v in views if len(observers[v]) >= config.min_verification_points]
    views = views[: config.max_verification_views]

    ratios = []
    rejected = set()
    for image_id in views:
        track_ids = np.array(observers[image_id])
        object_points = np.array([points3d[int(tid)] for tid in track_ids])
        image_points = keypoints[image_id][[tracks[int(tid)][image_id] for tid in track_ids]]
        inliers = _pnp_inliers(object_points, image_points, _intrinsics(K, image_id), config)
        ratio = len(inliers) / len(track_ids)
        ratios.append(ratio)
        if ratio >= config.min_view_inlier_ratio and len(inliers):
            rejected.update(int(tid) for tid in np.delete(track_ids, inliers))

    stats = result["stats"]
    stats["view_inlier_ratios"] = ratios
    stats["median_view_inlier_ratio"] = float(np.median(ratios)) if ratios else None
    if ratios and np.median(ratios) < config.min_view_inlier_ratio:
        result["failure"] = (
            f"median inlier ratio {np.median(ratios):.2f} over {len(ratios)} other views is too low"
        )
        return
    for track_id in rejected:
        del points3d[track_id]
    stats["n_rejected_by_other_views"] = len(rejected)
    stats["n_points"] = len(points3d)
    if len(points3d) < config.min_seed_points:
        result["failure"] = f"only {len(points3d)} points agree with other views"


def _pnp_inliers(object_points, image_points, K, config):
    """Return indices of the points consistent with one PnP camera pose."""
    try:
        success, _, _, inliers = cv2.solvePnPRansac(
            object_points,
            np.ascontiguousarray(image_points),
            K,
            None,
            iterationsCount=500,
            reprojectionError=config.max_reprojection_error_px,
            confidence=0.999,
        )
    except cv2.error:
        return np.array([], dtype=int)
    if not success or inliers is None:
        return np.array([], dtype=int)
    return inliers.ravel()


def _intrinsics(K, image_id):
    return K[image_id] if isinstance(K, dict) else K


def _normalize(pixels, K):
    """Convert (N, 2) pixel coordinates to normalized camera coordinates."""
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pixels, K, None).reshape(-1, 2)


def _track_ids_for_matches(pair_matches, image_i, image_j, tracks):
    """Return the track ID of each match, or -1 if no track contains it.

    A match counts only if one track holds exactly this keypoint pair, so a
    match that disagrees with the tracks never lends its point to a track ID.
    """
    track_of_pair = {}
    for track_id, observations in tracks.items():
        if image_i in observations and image_j in observations:
            track_of_pair[(observations[image_i], observations[image_j])] = track_id
    return np.array(
        [track_of_pair.get((int(a), int(b)), -1) for a, b in pair_matches],
        dtype=np.int64,
    )


def _rank_seed_candidates(K, keypoints, matches, tracks, config):
    """Return the pairs worth trying, best first.

    The score is tracked matches, reduced when a homography explains the pair
    and is close to a pure rotation, which means the cameras barely moved. A
    homography far from a rotation is not penalized: that is a flat scene seen
    from two distinct positions, which still has parallax.
    """
    candidates = []
    for pair, pair_matches in matches.items():
        candidate = _make_candidate(pair, pair_matches, K, keypoints, tracks, config)
        if candidate["n_tracked"] >= config.min_seed_matches:
            candidates.append(candidate)
    candidates.sort(key=lambda c: (c["score"], c["n_tracked"]), reverse=True)
    return candidates


def _forced_candidate(seed_pair, K, keypoints, matches, tracks, config):
    image_i, image_j = seed_pair
    if (image_i, image_j) in matches:
        pair_matches = np.asarray(matches[(image_i, image_j)])
    elif (image_j, image_i) in matches:
        pair_matches = np.asarray(matches[(image_j, image_i)])[:, ::-1]
    else:
        raise SeedInitializationError(
            f"Forced seed pair {seed_pair} has no matches.", {"attempts": []}
        )
    return _make_candidate((image_i, image_j), pair_matches, K, keypoints, tracks, config)


def _make_candidate(pair, pair_matches, K, keypoints, tracks, config):
    image_i, image_j = pair
    pair_matches = np.asarray(pair_matches).reshape(-1, 2)
    track_ids = _track_ids_for_matches(pair_matches, image_i, image_j, tracks)
    n_tracked = int(np.count_nonzero(track_ids >= 0))

    K_i, K_j = _intrinsics(K, image_i), _intrinsics(K, image_j)
    pixels_i = keypoints[image_i][pair_matches[:, 0]]
    pixels_j = keypoints[image_j][pair_matches[:, 1]]
    norm_i, norm_j = _normalize(pixels_i, K_i), _normalize(pixels_j, K_j)
    threshold = _normalized_threshold(K_i, K_j, config)
    ratio, spread = _homography_evidence(norm_i, norm_j, threshold)
    rotation_likeness = max(0.0, 1.0 - spread / config.min_homography_spread)

    return {
        "pair": pair,
        "track_ids": track_ids,
        "pixels_i": pixels_i,
        "pixels_j": pixels_j,
        "norm_i": norm_i,
        "norm_j": norm_j,
        "threshold": threshold,
        "homography_ratio": ratio,
        "homography_spread": spread,
        "n_tracked": n_tracked,
        "score": n_tracked * (1.0 - ratio * rotation_likeness),
    }


def _normalized_threshold(K_i, K_j, config):
    mean_focal = np.mean([K_i[0, 0], K_i[1, 1], K_j[0, 0], K_j[1, 1]])
    return config.ransac_threshold_px / mean_focal


def _homography_evidence(norm_i, norm_j, threshold):
    """Return the fraction of matches a homography explains, and its spread.

    In normalized coordinates a pure rotation gives a homography whose singular
    values are all equal, so the spread 1 - s_min / s_max is 0, and it grows with
    the ratio of baseline to scene depth.
    """
    try:
        H, mask = cv2.findHomography(norm_i, norm_j, cv2.RANSAC, threshold)
    except cv2.error:
        return 0.0, 1.0
    if H is None or mask is None:
        return 0.0, 1.0
    singular_values = np.linalg.svd(H, compute_uv=False)
    ratio = float(np.count_nonzero(mask)) / len(norm_i)
    return ratio, float(1.0 - singular_values[-1] / singular_values[0])


def _reconstruct_pair(candidate, K, config):
    """Try one pair. The result's `failure` is None on success, else a reason.

    Degenerate data can make OpenCV or the solver raise. That rules out this
    pair, not the whole run.
    """
    try:
        return _solve_pair(candidate, K, config)
    except (cv2.error, np.linalg.LinAlgError) as error:
        return {"failure": f"solver error: {error}"}


def _solve_pair(candidate, K, config):
    image_i, image_j = candidate["pair"]
    norm_i, norm_j = candidate["norm_i"], candidate["norm_j"]

    E, inlier_mask = cv2.findEssentialMat(
        norm_i,
        norm_j,
        np.eye(3),
        method=cv2.RANSAC,
        prob=config.ransac_confidence,
        threshold=candidate["threshold"],
    )
    if E is None or inlier_mask is None or E.shape[0] < 3:
        return {"failure": "essential matrix estimation failed"}

    # Degenerate data can yield several stacked solutions; recoverPose needs one.
    E = E[:3]

    n_essential_inliers = int(np.count_nonzero(inlier_mask))
    _, R, t, pose_mask, _ = cv2.recoverPose(
        E, norm_i, norm_j, np.eye(3), distanceThresh=_NO_DISTANCE_LIMIT, mask=inlier_mask.copy()
    )
    pose_inliers = pose_mask.ravel() > 0
    if np.count_nonzero(pose_inliers) < 5:
        return {"failure": "too few matches survived pose recovery"}
    R, t = _refine_pose(R, t.ravel(), norm_i[pose_inliers], norm_j[pose_inliers])

    # The rough RANSAC model misjudges some matches, so reselect with the refit
    # pose and refit once more.
    pose_inliers = np.abs(_sampson_errors(R, t, norm_i, norm_j)) <= candidate["threshold"]
    if np.count_nonzero(pose_inliers) < 5:
        return {"failure": "too few matches agree with the refined pose"}
    R, t = _refine_pose(R, t, norm_i[pose_inliers], norm_j[pose_inliers])
    n_refined_inliers = int(np.count_nonzero(pose_inliers))

    use = pose_inliers & (candidate["track_ids"] >= 0)
    if not np.any(use):
        return {"failure": "no tracked matches survived pose recovery"}

    pixels_i, pixels_j = candidate["pixels_i"][use], candidate["pixels_j"][use]
    K_i, K_j = _intrinsics(K, image_i), _intrinsics(K, image_j)

    with np.errstate(invalid="ignore", divide="ignore"):
        points = _triangulate(norm_i[use], norm_j[use], R, t)
        depth_i = points[:, 2]
        depth_j = (points @ R.T + t)[:, 2]
        error_i = _reprojection_errors(points, np.eye(3), np.zeros(3), K_i, pixels_i)
        error_j = _reprojection_errors(points, R, t, K_j, pixels_j)
        angles = _triangulation_angles(points, R, t)

    finite = np.isfinite(points).all(axis=1)
    positive_depth = finite & (depth_i > 0) & (depth_j > 0)
    low_error = positive_depth & (
        np.maximum(error_i, error_j) <= config.max_reprojection_error_px
    )
    keep = low_error & (angles >= config.min_triangulation_angle_deg)

    n_points = int(np.count_nonzero(keep))
    if n_points < config.min_seed_points:
        return {"failure": f"only {n_points} points passed filtering"}
    median_angle = float(np.median(angles[keep]))
    if median_angle < config.min_median_angle_deg:
        return {"failure": f"median triangulation angle {median_angle:.2f} deg is too small"}

    # Parallax past the target adds nothing, so very wide pairs compete on points.
    quality = n_points * min(median_angle / config.target_seed_angle_deg, 1.0)
    kept_errors = np.concatenate([error_i[keep], error_j[keep]])
    track_ids = candidate["track_ids"][use][keep]
    return {
        "failure": None,
        "R": R,
        "t": t,
        "points3d": {int(tid): point for tid, point in zip(track_ids, points[keep])},
        "stats": {
            "seed_pair": candidate["pair"],
            "quality": quality,
            "n_matches": len(norm_i),
            "n_tracked_matches": candidate["n_tracked"],
            "n_essential_inliers": n_essential_inliers,
            "n_refined_inliers": n_refined_inliers,
            "n_triangulated": int(np.count_nonzero(use)),
            "n_after_cheirality": int(np.count_nonzero(positive_depth)),
            "n_after_reprojection": int(np.count_nonzero(low_error)),
            "n_points": n_points,
            "homography_ratio": candidate["homography_ratio"],
            "homography_spread": candidate["homography_spread"],
            "reprojection_error_px": _summary(kept_errors),
            "triangulation_angle_deg": _summary(angles[keep]),
            # One entry per kept point and view, for plotting.
            "reprojection_errors_px": kept_errors,
        },
    }


def _sampson_errors(R, t, norm_i, norm_j):
    """First-order epipolar distance of each match, in normalized units."""
    tx, ty, tz = t
    E = np.array([[0.0, -tz, ty], [tz, 0.0, -tx], [-ty, tx, 0.0]]) @ R
    ones = np.ones((len(norm_i), 1))
    x_i, x_j = np.hstack([norm_i, ones]), np.hstack([norm_j, ones])
    Ex_i, Etx_j = x_i @ E.T, x_j @ E
    denominator = np.sqrt(np.sum(Ex_i[:, :2] ** 2 + Etx_j[:, :2] ** 2, axis=1))
    denominator = np.maximum(denominator, 1e-12)  # a point exactly at both epipoles
    return np.sum(x_j * Ex_i, axis=1) / denominator


def _refine_pose(R, t, norm_i, norm_j):
    """Refit (R, t) to all inliers by minimizing the Sampson epipolar error.

    RANSAC returns the model of its best 5-point sample and never refits it,
    which leaves the pose several times less accurate than the inliers allow.
    Returns R and a unit-length t.
    """

    def unpack(params):
        rotation = cv2.Rodrigues(params[:3])[0] @ R
        return rotation, params[3:] / np.linalg.norm(params[3:])

    solution = least_squares(
        lambda params: _sampson_errors(*unpack(params), norm_i, norm_j),
        np.concatenate([np.zeros(3), t]),
    )
    return unpack(solution.x)


def _triangulate(norm_i, norm_j, R, t):
    """Linear triangulation in the frame of the first camera."""
    P_i = np.hstack([np.eye(3), np.zeros((3, 1))])
    P_j = np.hstack([R, t.reshape(3, 1)])
    homogeneous = cv2.triangulatePoints(P_i, P_j, norm_i.T, norm_j.T)
    return (homogeneous[:3] / homogeneous[3]).T


def _reprojection_errors(points, R, t, K, pixels):
    camera = (points @ R.T + t) @ K.T
    return np.linalg.norm(camera[:, :2] / camera[:, 2:] - pixels, axis=1)


def _triangulation_angles(points, R, t):
    """Angle in degrees between the two viewing rays of each point."""
    ray_i = points
    ray_j = points + R.T @ t  # X - C_j, where C_j = -R^T t
    cosine = np.sum(ray_i * ray_j, axis=1) / (
        np.linalg.norm(ray_i, axis=1) * np.linalg.norm(ray_j, axis=1)
    )
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _summary(values):
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def format_report(diagnostics):
    """Return a plain-text report of a successful initialization."""
    error = diagnostics["reprojection_error_px"]
    angle = diagnostics["triangulation_angle_deg"]
    lines = [
        f"Seed pair:             {diagnostics['seed_pair']}",
        f"Pairs tried:           {len(diagnostics['attempts'])}",
        f"Seed quality:          {diagnostics['quality']:.1f}",
        f"Homography ratio:      {diagnostics['homography_ratio']:.2f}",
        f"Homography spread:     {diagnostics['homography_spread']:.2f}",
        f"Matches:               {diagnostics['n_matches']}",
        f"  linked to a track:   {diagnostics['n_tracked_matches']}",
        f"  essential inliers:   {diagnostics['n_essential_inliers']}",
        f"  after refinement:    {diagnostics['n_refined_inliers']}",
        f"Triangulated:          {diagnostics['n_triangulated']}",
        f"  positive depth:      {diagnostics['n_after_cheirality']}",
        f"  low reprojection:    {diagnostics['n_after_reprojection']}",
        f"  rejected by views:   {diagnostics.get('n_rejected_by_other_views', 0)}",
        f"  accepted:            {diagnostics['n_points']}",
        f"View inlier ratios:    {[round(r, 2) for r in diagnostics['view_inlier_ratios']]}",
        f"Cycle rotation error:  {diagnostics['cycle_rotation_error_deg']} deg",
        "Reprojection error px: "
        f"mean {error['mean']:.3f}, median {error['median']:.3f}, "
        f"p95 {error['p95']:.3f}, max {error['max']:.3f}",
        "Triangulation angle:   "
        f"mean {angle['mean']:.2f}, median {angle['median']:.2f}, "
        f"p95 {angle['p95']:.2f}, max {angle['max']:.2f} deg",
    ]
    return "\n".join(lines)
