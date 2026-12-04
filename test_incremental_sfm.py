"""Tests for incremental reconstruction. Run with: python3 -m unittest -v"""

import copy
import unittest

import numpy as np

from incremental_sfm import (
    IncrementalConfig,
    camera_center,
    format_log,
    incremental_sfm,
    kabsch,
    max_ray_angle_deg,
    p3p,
    pixels_to_bearings,
    pnp_ransac,
    reprojection_errors,
    rodrigues,
    triangulate_and_filter,
    triangulate_multiview,
)
from reconstruction_evaluation import apply_sim3, evaluate_reconstruction, umeyama_sim3
from seed_evaluation import relative_pose, rotation_error_deg
from synthetic_data import default_intrinsics, look_at_pose, make_scene, orbit_poses
from two_view_init import initialize_seed


def gt_seed(scene, seed_pair=(0, 1), track_ids=None):
    """A seed built from the ground truth, so the incremental stage is tested on its own.

    The first seed camera is the world origin and the seed baseline is 1, as in
    The seed handoff. Returns camera_poses, points3d and the scale factor.
    """
    image_i, image_j = seed_pair
    R_i, t_i = scene.true_poses[image_i]
    R_ij, t_ij, baseline = relative_pose(scene.true_poses, image_i, image_j)
    camera_poses = {image_i: (np.eye(3), np.zeros(3)), image_j: (R_ij, t_ij / baseline)}
    if track_ids is None:
        track_ids = [tid for tid, obs in scene.tracks.items() if image_i in obs and image_j in obs]
    points3d = {tid: (R_i @ scene.true_points[tid] + t_i) / baseline for tid in track_ids}
    return camera_poses, points3d, baseline


def true_pose_in_seed_frame(scene, image_id, seed_pair=(0, 1)):
    """Ground-truth pose of `image_id` in the seed frame and scale."""
    R_ik, t_ik, _ = relative_pose(scene.true_poses, seed_pair[0], image_id)
    _, _, baseline = relative_pose(scene.true_poses, *seed_pair)
    return R_ik, t_ik / baseline


def run(scene, camera_poses, points3d, config=None):
    return incremental_sfm(scene.K, scene.keypoints, scene.tracks, camera_poses, points3d, config)


def ring_scene(n_images=12, step_deg=10.0, noise_px=0.3, n_points=400, seed=0):
    points = np.random.default_rng(seed + 100).uniform(-1.5, 1.5, size=(n_points, 3))
    return make_scene(poses=orbit_poses(n_images, step_deg=step_deg), points=points,
                      noise_px=noise_px, seed=seed)


# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------
class PnPTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)
        self.K = default_intrinsics()

    def project(self, X, R, t):
        camera = (X @ R.T + t) @ self.K.T
        return camera[:, :2] / camera[:, 2:]

    def test_p3p_contains_the_true_pose(self):
        for _ in range(100):
            R, t = look_at_pose(self.rng.uniform(-5, 5, 3) + [0, 0, -8])
            X = self.rng.uniform(-1.5, 1.5, (3, 3))
            solutions = p3p(pixels_to_bearings(self.project(X, R, t), self.K), X)
            self.assertGreaterEqual(len(solutions), 1)
            self.assertLessEqual(len(solutions), 4)
            best = min(np.linalg.norm(Rs - R) + np.linalg.norm(ts - t) for Rs, ts in solutions)
            self.assertLess(best, 1e-6)

    def test_p3p_solutions_are_rotations(self):
        R, t = look_at_pose((1.0, 2.0, -7.0))
        X = self.rng.uniform(-1.5, 1.5, (3, 3))
        for Rs, _ in p3p(pixels_to_bearings(self.project(X, R, t), self.K), X):
            np.testing.assert_allclose(Rs @ Rs.T, np.eye(3), atol=1e-9)
            self.assertAlmostEqual(np.linalg.det(Rs), 1.0, places=9)

    def test_kabsch_recovers_a_rigid_motion(self):
        R = rodrigues(np.array([0.3, -0.2, 0.5]))
        t = np.array([1.0, -2.0, 0.5])
        X = self.rng.normal(size=(10, 3))
        R_est, t_est = kabsch(X, X @ R.T + t)
        np.testing.assert_allclose(R_est, R, atol=1e-10)
        np.testing.assert_allclose(t_est, t, atol=1e-10)

    def test_rodrigues_matches_known_rotation(self):
        R = rodrigues(np.array([0.0, 0.0, np.pi / 2]))
        np.testing.assert_allclose(R @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)

    def test_ransac_pose_with_noise_and_outliers(self):
        R, t = look_at_pose((2.0, 1.0, -7.0))
        X = self.rng.uniform(-1.5, 1.5, (300, 3))
        x = self.project(X, R, t) + self.rng.normal(0, 0.3, (300, 2))
        x[:90] = self.rng.uniform(0, 1000, (90, 2))  # 30% outliers
        R_est, t_est, inliers, _ = pnp_ransac(X, x, self.K)
        self.assertLess(rotation_error_deg(R_est, R), 0.1)
        self.assertLess(np.linalg.norm(camera_center(R_est, t_est) - camera_center(R, t)), 0.02)
        self.assertGreater(inliers[90:].mean(), 0.95)
        self.assertLess(inliers[:90].mean(), 0.05)

    def test_ransac_handles_a_shallow_scene(self):
        # A thin slab far away: a narrow field of view where 6-point DLT is unstable.
        R, t = look_at_pose((0.5, 0.2, -30.0))
        X = self.rng.uniform(-1.5, 1.5, (200, 3))
        X[:, 2] *= 0.05
        x = self.project(X, R, t) + self.rng.normal(0, 0.3, (200, 2))
        R_est, _, inliers, _ = pnp_ransac(X, x, self.K)
        self.assertLess(rotation_error_deg(R_est, R), 1.0)
        self.assertGreater(inliers.mean(), 0.9)

    def test_too_few_points_returns_none(self):
        self.assertIsNone(pnp_ransac(np.zeros((3, 3)), np.zeros((3, 2)), self.K))


class TriangulationTests(unittest.TestCase):
    def setUp(self):
        self.K = default_intrinsics()
        self.poses = list(orbit_poses(4, step_deg=10).values())
        self.point = np.array([0.3, -0.2, 0.4])
        self.pixels = [self.project(self.point, R, t) for R, t in self.poses]

    def project(self, X, R, t):
        camera = self.K @ (R @ X + t)
        return camera[:2] / camera[2]

    def test_exact_on_noiseless_views(self):
        point = triangulate_multiview(self.pixels, self.poses, [self.K] * 4)
        np.testing.assert_allclose(point, self.point, atol=1e-9)

    def test_uses_per_view_intrinsics(self):
        intrinsics = [self.K.copy() for _ in self.poses]
        intrinsics[1][0, 0] = intrinsics[1][1, 1] = 1500.0
        pixels = [self.K_project(self.point, pose, K) for pose, K in zip(self.poses, intrinsics)]
        point = triangulate_multiview(pixels, self.poses, intrinsics)
        np.testing.assert_allclose(point, self.point, atol=1e-9)

    def K_project(self, X, pose, K):
        R, t = pose
        camera = K @ (R @ X + t)
        return camera[:2] / camera[2]

    def test_bad_view_is_dropped_and_point_kept(self):
        pixels = [p.copy() for p in self.pixels]
        pixels[2] = pixels[2] + [40.0, -30.0]
        point, kept = triangulate_and_filter(pixels, self.poses, [self.K] * 4, IncrementalConfig())
        self.assertIsNotNone(point)
        self.assertEqual(kept, [0, 1, 3])
        np.testing.assert_allclose(point, self.point, atol=1e-6)

    def test_point_behind_the_cameras_is_rejected(self):
        R, t = self.poses[0]
        behind = camera_center(R, t) - 2.0 * R[2]  # behind camera 0, along its axis
        pixels = [self.project(behind, R_, t_) for R_, t_ in self.poses[:2]]
        point, _ = triangulate_and_filter(pixels, self.poses[:2], [self.K] * 2, IncrementalConfig())
        self.assertIsNone(point)

    def test_small_parallax_is_rejected(self):
        poses = [look_at_pose((0.0, 0.0, -6.0)), look_at_pose((0.05, 0.0, -6.0))]
        pixels = [self.project(self.point, R, t) for R, t in poses]
        self.assertLess(max_ray_angle_deg(self.point, poses), 2.0)
        point, _ = triangulate_and_filter(pixels, poses, [self.K] * 2, IncrementalConfig())
        self.assertIsNone(point)


# --------------------------------------------------------------------------------------
# The incremental loop
# --------------------------------------------------------------------------------------
class AccuracyTests(unittest.TestCase):
    def assert_poses_match_truth(self, scene, poses, max_rotation_deg, max_center_error):
        for image_id, (R, t) in poses.items():
            R_true, t_true = true_pose_in_seed_frame(scene, image_id)
            self.assertLess(rotation_error_deg(R, R_true), max_rotation_deg, f"image {image_id}")
            center_error = np.linalg.norm(camera_center(R, t) - camera_center(R_true, t_true))
            self.assertLess(center_error, max_center_error, f"image {image_id}")

    def test_noiseless_scene_is_recovered_exactly(self):
        scene = ring_scene(noise_px=0.0)
        poses, points3d, logs = run(scene, *gt_seed(scene)[:2])
        self.assertEqual(sorted(poses), sorted(scene.keypoints))
        self.assert_poses_match_truth(scene, poses, 1e-4, 1e-5)
        self.assertLess(logs["reprojection_error_px"]["max"], 1e-4)

    def test_noisy_scene_registers_every_image(self):
        scene = ring_scene(noise_px=0.3)
        poses, points3d, logs = run(scene, *gt_seed(scene)[:2])
        self.assertEqual(len(poses), 12)
        # Seed baseline 1 = 1.05 world units here; centre errors are in baselines.
        self.assert_poses_match_truth(scene, poses, 0.3, 0.05)
        self.assertLess(logs["reprojection_error_px"]["mean"], 1.0)
        self.assertLessEqual(logs["reprojection_error_px"]["max"], 2.0)

    def test_points_match_the_truth(self):
        scene = ring_scene(noise_px=0.3)
        camera_poses, seed_points, baseline = gt_seed(scene)
        _, points3d, _ = run(scene, camera_poses, seed_points)
        R_0, t_0 = scene.true_poses[0]
        errors = [np.linalg.norm(points3d[tid] * baseline - (R_0 @ scene.true_points[tid] + t_0))
                  for tid in points3d]
        self.assertLess(np.median(errors), 0.01)

    def test_long_sequence_drift_stays_small(self):
        scene = ring_scene(n_images=30, step_deg=6.0, noise_px=0.3, n_points=500)
        poses, _, _ = run(scene, *gt_seed(scene)[:2])
        self.assertEqual(len(poses), 30)
        evaluation = evaluate_reconstruction(poses, scene.true_poses)
        self.assertLess(evaluation["rotation_error_deg"]["max"], 0.5)
        self.assertLess(evaluation["position_error_relative"], 0.01)

    def test_works_with_two_view_seed(self):
        scene = ring_scene(noise_px=0.3)
        seed_poses, seed_points, seed_pair, _ = initialize_seed(
            scene.K, scene.keypoints, scene.matches, scene.tracks
        )
        poses, points3d, logs = run(scene, seed_poses, seed_points)
        self.assertEqual(len(poses), 12)
        evaluation = evaluate_reconstruction(poses, scene.true_poses)
        self.assertLess(evaluation["rotation_error_deg"]["max"], 0.5)
        # In this scene the seed pair can already see every point, so the map
        # need not grow; it must not lose points either.
        self.assertGreaterEqual(len(points3d), len(seed_points))

    def test_per_image_intrinsics(self):
        K = {i: default_intrinsics() for i in range(12)}
        for i in range(0, 12, 3):
            K[i] = K[i].copy()
            K[i][0, 0] = K[i][1, 1] = 1300.0
        scene = ring_scene(noise_px=0.0)
        # Re-project every keypoint with its own image's K.
        for tid, observations in scene.tracks.items():
            for image_id, keypoint_id in observations.items():
                R, t = scene.true_poses[image_id]
                camera = K[image_id] @ (R @ scene.true_points[tid] + t)
                scene.keypoints[image_id][keypoint_id] = camera[:2] / camera[2]
        scene.K = K
        poses, _, _ = run(scene, *gt_seed(scene)[:2])
        self.assertEqual(len(poses), 12)
        self.assert_poses_match_truth(scene, poses, 1e-4, 1e-5)


class ConventionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = ring_scene(noise_px=0.3)
        cls.seed_poses, cls.seed_points, _ = gt_seed(cls.scene)
        cls.poses, cls.points3d, cls.logs = run(cls.scene, cls.seed_poses, cls.seed_points)

    def test_seed_cameras_are_unchanged(self):
        for image_id, (R, t) in self.seed_poses.items():
            np.testing.assert_array_equal(self.poses[image_id][0], R)
            np.testing.assert_array_equal(self.poses[image_id][1], t)
        np.testing.assert_array_equal(self.poses[0][0], np.eye(3))

    def test_new_cameras_are_in_the_seed_frame_and_scale(self):
        # No alignment: the poses must already be in the frame B set up.
        R, t = self.poses[6]
        R_true, t_true = true_pose_in_seed_frame(self.scene, 6)
        self.assertLess(rotation_error_deg(R, R_true), 0.3)
        self.assertLess(np.linalg.norm(t - t_true) / np.linalg.norm(t_true), 0.02)

    def test_point_keys_are_track_ids(self):
        self.assertTrue(set(self.points3d) <= set(self.scene.tracks))
        self.assertTrue(set(self.seed_points) <= set(self.points3d))

    def test_each_point_projects_onto_its_tracked_keypoints(self):
        for tid, views in self.logs["observations"].items():
            self.assertGreaterEqual(len(views), 2)
            for image_id in views:
                R, t = self.poses[image_id]
                pixel = self.scene.keypoints[image_id][self.scene.tracks[tid][image_id]]
                error = reprojection_errors(self.points3d[tid][None], R, t, self.scene.K,
                                            pixel[None])[0]
                self.assertLessEqual(error, 2.0)

    def test_inputs_are_not_modified(self):
        scene = ring_scene(noise_px=0.3, seed=3)
        poses, points3d, _ = gt_seed(scene)
        tracks_before = copy.deepcopy(scene.tracks)
        points_before = copy.deepcopy(points3d)
        poses_before = copy.deepcopy(poses)
        run(scene, poses, points3d)
        self.assertEqual(scene.tracks, tracks_before)
        self.assertEqual(sorted(poses), sorted(poses_before))
        for tid in points_before:
            np.testing.assert_array_equal(points3d[tid], points_before[tid])

    def test_logs_describe_every_step(self):
        steps = self.logs["steps"]
        self.assertEqual(steps[0]["event"], "seed")
        self.assertEqual(len(self.logs["registration_order"]), 10)
        registered = [s["n_registered"] for s in steps]
        self.assertEqual(registered, sorted(registered))
        self.assertEqual(registered[-1], 12)
        for step in steps[1:]:
            self.assertGreaterEqual(step["n_inliers"], IncrementalConfig().min_pnp_inliers)
        self.assertIn("Registered images:     12 / 12", format_log(self.logs))


class SelectionTests(unittest.TestCase):
    def test_next_image_has_the_most_correspondences(self):
        scene = ring_scene(noise_px=0.3)
        poses, points3d, _ = gt_seed(scene)
        # Image 7 keeps only 30 of its seed tracks, so image 2 has more 2D-3D matches.
        seen_by_7 = [tid for tid in points3d if 7 in scene.tracks[tid]]
        for tid in seen_by_7[30:]:
            del scene.tracks[tid][7]
        _, _, logs = run(scene, poses, points3d)
        first = logs["registration_order"][0]
        counts = {i: sum(1 for tid in points3d if i in scene.tracks[tid])
                  for i in scene.keypoints if i not in poses}
        self.assertEqual(counts[first], max(counts.values()))
        self.assertNotEqual(first, 7)


class FailureTests(unittest.TestCase):
    def test_image_with_too_few_tracks_is_not_registered(self):
        scene = ring_scene(noise_px=0.3)
        kept = 0
        for observations in scene.tracks.values():
            if 5 in observations:
                if kept >= 8:
                    del observations[5]
                kept += 1
        poses, _, logs = run(scene, *gt_seed(scene)[:2])
        self.assertNotIn(5, poses)
        self.assertIn(5, logs["unregistered_images"])
        self.assertIn("correspondences", logs["unregistered_reasons"][5])
        self.assertEqual(len(poses), 11)

    def test_image_with_wrong_tracks_is_rejected(self):
        scene = ring_scene(noise_px=0.3)
        rng = np.random.default_rng(7)
        for observations in scene.tracks.values():
            if 9 in observations:
                observations[9] = int(rng.integers(len(scene.keypoints[9])))
        poses, points3d, logs = run(scene, *gt_seed(scene)[:2])
        self.assertNotIn(9, poses)
        self.assertIn(9, logs["failures"])
        self.assertTrue(all(9 not in views for views in logs["observations"].values()))
        self.assertLessEqual(logs["reprojection_error_px"]["max"], 2.0)

    def test_corrupted_track_entries_are_filtered(self):
        scene = ring_scene(noise_px=0.3)
        rng = np.random.default_rng(8)
        corrupted = set()
        for tid, observations in scene.tracks.items():
            for image_id in list(observations):
                if image_id not in (0, 1) and rng.random() < 0.15:
                    observations[image_id] = int(rng.integers(len(scene.keypoints[image_id])))
                    corrupted.add((tid, image_id))
        poses, points3d, logs = run(scene, *gt_seed(scene)[:2])
        self.assertEqual(len(poses), 12)
        evaluation = evaluate_reconstruction(poses, scene.true_poses)
        self.assertLess(evaluation["rotation_error_deg"]["max"], 0.5)
        self.assertLessEqual(logs["reprojection_error_px"]["max"], 2.0)
        used = {(tid, i) for tid, views in logs["observations"].items() for i in views}
        # A wrong keypoint can land near the right place by chance; almost none do.
        self.assertLess(len(used & corrupted), 0.01 * len(corrupted))

    def test_failed_image_is_retried_after_the_map_grows(self):
        scene = ring_scene(noise_px=0.3)
        seed_tracks = [tid for tid in sorted(scene.tracks)[:60]
                       if 0 in scene.tracks[tid] and 1 in scene.tracks[tid]]
        poses, points3d, _ = gt_seed(scene, track_ids=seed_tracks)
        # Image 2's keypoints of every seed point are wrong, so it fails at first.
        rng = np.random.default_rng(9)
        for tid in seed_tracks:
            if 2 in scene.tracks[tid]:
                scene.tracks[tid][2] = int(rng.integers(len(scene.keypoints[2])))
        config = IncrementalConfig(min_correspondences=10)
        poses_out, _, logs = run(scene, poses, points3d, config)
        self.assertIn(2, logs["failures"])
        self.assertIn(2, poses_out)
        step = next(s for s in logs["steps"] if s["image"] == 2)
        self.assertGreater(step["attempt"], 1)

    def test_seed_with_no_other_views_is_returned_unchanged(self):
        scene = ring_scene(n_images=2, noise_px=0.3)
        seed_poses, seed_points, _ = gt_seed(scene)
        poses, points3d, logs = run(scene, seed_poses, seed_points)
        self.assertEqual(sorted(poses), [0, 1])
        self.assertEqual(len(points3d), len(seed_points))
        self.assertEqual(logs["registration_order"], [])

    def test_empty_seed_does_not_crash(self):
        scene = ring_scene(noise_px=0.3)
        poses, points3d, logs = run(scene, {}, {})
        self.assertEqual(poses, {})
        self.assertEqual(points3d, {})
        self.assertEqual(len(logs["unregistered_images"]), 12)


class EvaluationTests(unittest.TestCase):
    def test_umeyama_recovers_a_known_similarity(self):
        rng = np.random.default_rng(2)
        source = rng.normal(size=(20, 3))
        sim3 = (2.5, rodrigues(np.array([0.4, 0.1, -0.3])), np.array([1.0, 2.0, 3.0]))
        s, R, t = umeyama_sim3(source, apply_sim3(sim3, source))
        self.assertAlmostEqual(s, 2.5, places=9)
        np.testing.assert_allclose(R, sim3[1], atol=1e-9)
        np.testing.assert_allclose(t, sim3[2], atol=1e-9)

    def test_exact_poses_give_zero_error(self):
        scene = ring_scene(noise_px=0.0)
        poses = {i: true_pose_in_seed_frame(scene, i) for i in scene.true_poses}
        evaluation = evaluate_reconstruction(poses, scene.true_poses)
        self.assertLess(evaluation["position_error"]["max"], 1e-9)
        self.assertLess(evaluation["rotation_error_deg"]["max"], 1e-6)
        self.assertLess(evaluation["relative_rotation_error_deg"]["max"], 1e-6)
        _, _, baseline = relative_pose(scene.true_poses, 0, 1)
        self.assertAlmostEqual(evaluation["sim3_scale"], baseline, places=9)


if __name__ == "__main__":
    unittest.main()
