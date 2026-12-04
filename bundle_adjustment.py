"""Bundle adjustment: refine all camera poses and 3D points together.

Minimizes the pixel reprojection error of every observation (image i sees
point j) over all camera poses (R_i, t_i) and all points X_j:

    sum over (i, j) of  rho( || project(K_i, R_i X_j + t_i) - x_ij ||^2 )

with rho the Huber loss, so the few bad observations left after RANSAC and the
point filters pull less than they would under plain least squares. Solved with
SciPy's trust-region least squares and a sparse Jacobian (each residual depends
on one camera and one point only).

Gauge: moving, rotating or scaling the whole scene does not change any
reprojection error (7 degrees of freedom). They are fixed by holding the first
seed camera at its pose and, for the second seed camera, the translation
coordinate of largest size, which pins the scale of the seed baseline.

Poses are world-to-camera, X_cam = R @ X_world + t, as in the rest of the pipeline.
"""

import time

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation


def bundle_adjust(K, observations, camera_poses, points3d, fixed_camera, scale_camera=None,
                  huber_px=2.0, max_iterations=200):
    """Refine camera_poses and points3d jointly.

    Args:
        K: a shared (3, 3) matrix, or a dict of them keyed by image ID.
        observations: list of (image ID, track ID, (2,) pixel).
        camera_poses: dict of image ID -> (R, t).
        points3d: dict of track ID -> (3,) point.
        fixed_camera: image ID whose pose is held fixed (sets the world frame).
        scale_camera: image ID whose largest translation coordinate is held fixed
            (sets the scale); None leaves the scale free.
        huber_px: Huber loss threshold in pixels.
        max_iterations: cap on function evaluations of the solver.

    Returns (camera_poses, points3d, stats). The inputs are not modified.
    """
    start = time.time()
    image_ids = sorted(camera_poses)
    track_ids = sorted(points3d)
    cam_index = {image_id: k for k, image_id in enumerate(image_ids)}
    pt_index = {tid: k for k, tid in enumerate(track_ids)}
    n_cams, n_pts, n_obs = len(image_ids), len(track_ids), len(observations)

    R0 = np.array([np.asarray(camera_poses[i][0], float) for i in image_ids])
    t0 = np.array([np.ravel(camera_poses[i][1]).astype(float) for i in image_ids])
    X0 = np.array([np.ravel(points3d[tid]).astype(float) for tid in track_ids]).reshape(-1, 3)

    obs_cam = np.array([cam_index[i] for i, _, _ in observations], dtype=int)
    obs_pt = np.array([pt_index[tid] for _, tid, _ in observations], dtype=int)
    obs_px = np.array([np.asarray(px, float) for _, _, px in observations]).reshape(-1, 2)
    Ks = np.array([np.asarray(K[i] if isinstance(K, dict) else K, float) for i in image_ids])

    # Full parameter vector: per camera a rotation update (3, applied on top of R0) and t (3),
    # then the points. The gauge entries are left out of the solver's variables.
    full0 = np.concatenate([np.hstack([np.zeros((n_cams, 3)), t0]).ravel(), X0.ravel()])
    free = np.ones(full0.size, dtype=bool)
    free[6 * cam_index[fixed_camera]: 6 * cam_index[fixed_camera] + 6] = False
    if scale_camera is not None and scale_camera != fixed_camera:
        k = cam_index[scale_camera]
        free[6 * k + 3 + int(np.argmax(np.abs(t0[k])))] = False

    def unpack(x):
        full = full0.copy()
        full[free] = x
        cams = full[: 6 * n_cams].reshape(n_cams, 6)
        R = Rotation.from_rotvec(cams[:, :3]).as_matrix() @ R0
        return R, cams[:, 3:], full[6 * n_cams:].reshape(n_pts, 3)

    def residuals(x):
        R, t, X = unpack(x)
        camera = np.einsum("nij,nj->ni", R[obs_cam], X[obs_pt]) + t[obs_cam]
        projected = np.einsum("nij,nj->ni", Ks[obs_cam], camera)
        return (projected[:, :2] / projected[:, 2:] - obs_px).ravel()

    # Sparsity: the two residuals of an observation depend on its camera's 6 and its point's 3.
    rows = np.repeat(np.arange(2 * n_obs), 9)
    cols = np.empty((n_obs, 2, 9), dtype=int)
    cols[:, :, :6] = (6 * obs_cam)[:, None, None] + np.arange(6)
    cols[:, :, 6:] = (6 * n_cams + 3 * obs_pt)[:, None, None] + np.arange(3)
    sparsity = coo_matrix((np.ones(rows.size), (rows, cols.ravel())),
                          shape=(2 * n_obs, full0.size)).tocsc()[:, free]

    x0 = full0[free]
    before = np.linalg.norm(residuals(x0).reshape(-1, 2), axis=1)
    solution = least_squares(residuals, x0, jac_sparsity=sparsity, method="trf",
                             loss="huber", f_scale=huber_px, x_scale="jac",
                             max_nfev=max_iterations, ftol=1e-6, xtol=1e-8)
    after = np.linalg.norm(solution.fun.reshape(-1, 2), axis=1)

    R, t, X = unpack(solution.x)
    new_poses = {i: (R[k], t[k]) for i, k in cam_index.items()}
    new_points = {tid: X[k] for tid, k in pt_index.items()}
    stats = {
        "n_cameras": n_cams,
        "n_points": n_pts,
        "n_observations": n_obs,
        "n_variables": int(x0.size),
        "reprojection_before_px": {"mean": float(before.mean()), "median": float(np.median(before))},
        "reprojection_after_px": {"mean": float(after.mean()), "median": float(np.median(after))},
        "evaluations": int(solution.nfev),
        "converged": bool(solution.status > 0),
        "runtime_s": time.time() - start,
    }
    return new_poses, new_points, stats
