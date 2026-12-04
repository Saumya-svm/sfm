"""Tests for bundle adjustment. Run with: python3 -m unittest -v test_bundle_adjustment"""

import unittest

import numpy as np

from bundle_adjustment import bundle_adjust
from incremental_sfm import IncrementalConfig, camera_center, rodrigues
from reconstruction_evaluation import evaluate_reconstruction
from test_incremental_sfm import gt_seed, ring_scene, run, true_pose_in_seed_frame


def scene_observations(scene, poses, points3d):
    return [(i, tid, scene.keypoints[i][scene.tracks[tid][i]])
            for tid in points3d for i in scene.tracks[tid] if i in poses]


def true_reconstruction(scene):
    """Ground-truth poses and points in the seed frame and scale (seed pair (0, 1))."""
    _, _, baseline = gt_seed(scene)
    R_0, t_0 = scene.true_poses[0]
    poses = {i: true_pose_in_seed_frame(scene, i) for i in scene.true_poses}
    points = {tid: (R_0 @ X + t_0) / baseline for tid, X in scene.true_points.items()}
    return poses, points


class BundleAdjustTests(unittest.TestCase):
    def test_noiseless_truth_stays_put(self):
        scene = ring_scene(noise_px=0.0, n_images=6)
        poses, points = true_reconstruction(scene)
        new_poses, new_points, stats = bundle_adjust(
            scene.K, scene_observations(scene, poses, points), poses, points, 0, 1)
        self.assertLess(stats["reprojection_after_px"]["mean"], 1e-6)
        for i in poses:
            np.testing.assert_allclose(new_poses[i][1], poses[i][1], atol=1e-6)

    def test_recovers_from_perturbed_poses_and_points(self):
        scene = ring_scene(noise_px=0.0, n_images=8)
        poses, points = true_reconstruction(scene)
        rng = np.random.default_rng(1)
        noisy_poses = {i: (rodrigues(rng.normal(0, 0.01, 3)) @ R, t + rng.normal(0, 0.01, 3))
                       if i not in (0, 1) else (R, t) for i, (R, t) in poses.items()}
        noisy_points = {tid: X + rng.normal(0, 0.01, 3) for tid, X in points.items()}
        new_poses, _, stats = bundle_adjust(
            scene.K, scene_observations(scene, poses, points), noisy_poses, noisy_points, 0, 1,
            huber_px=1e6)
        self.assertGreater(stats["reprojection_before_px"]["mean"], 1.0)
        self.assertLess(stats["reprojection_after_px"]["mean"], 1e-4)
        for i in poses:
            self.assertLess(np.linalg.norm(camera_center(*new_poses[i]) - camera_center(*poses[i])),
                            1e-4, f"image {i}")

    def test_gauge_is_fixed(self):
        scene = ring_scene(noise_px=0.5, n_images=8)
        poses, points = true_reconstruction(scene)
        new_poses, _, _ = bundle_adjust(
            scene.K, scene_observations(scene, poses, points), poses, points, 0, 1)
        np.testing.assert_array_equal(new_poses[0][0], poses[0][0])
        np.testing.assert_array_equal(new_poses[0][1], poses[0][1])
        k = int(np.argmax(np.abs(poses[1][1])))
        self.assertEqual(new_poses[1][1][k], poses[1][1][k])

    def test_inputs_are_not_modified(self):
        scene = ring_scene(noise_px=0.5, n_images=6)
        poses, points = true_reconstruction(scene)
        before = {i: (R.copy(), t.copy()) for i, (R, t) in poses.items()}
        bundle_adjust(scene.K, scene_observations(scene, poses, points), poses, points, 0, 1)
        for i in poses:
            np.testing.assert_array_equal(poses[i][1], before[i][1])


class IncrementalWithBundleAdjustmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = ring_scene(n_images=20, step_deg=6.0, noise_px=0.5, n_points=400)
        cls.seed_poses, cls.seed_points, _ = gt_seed(cls.scene)

    def test_off_by_default(self):
        _, _, logs = run(self.scene, self.seed_poses, self.seed_points)
        self.assertEqual(logs["bundle_adjustments"], [])

    def test_schedules_run_the_expected_number_of_times(self):
        for config, expected in [(IncrementalConfig(ba_at_end=True), 1),
                                 (IncrementalConfig(ba_every=5), 4),  # after 5, 10, 15, then 18
                                 (IncrementalConfig(ba_every=1), 18)]:
            _, _, logs = run(self.scene, self.seed_poses, self.seed_points, config)
            self.assertEqual(len(logs["bundle_adjustments"]), expected, config)

    def test_registers_everything_and_keeps_the_first_camera(self):
        poses, points3d, logs = run(self.scene, self.seed_poses, self.seed_points,
                                    IncrementalConfig(ba_every=5))
        self.assertEqual(len(poses), 20)
        np.testing.assert_array_equal(poses[0][0], np.eye(3))
        np.testing.assert_array_equal(poses[0][1], np.zeros(3))
        self.assertLessEqual(logs["reprojection_error_px"]["max"], 2.0)
        for tid, views in logs["observations"].items():
            self.assertGreaterEqual(len(views), 2)
            self.assertIn(tid, points3d)

    def test_not_worse_than_without(self):
        without, _, _ = run(self.scene, self.seed_poses, self.seed_points)
        with_ba, _, _ = run(self.scene, self.seed_poses, self.seed_points,
                            IncrementalConfig(ba_at_end=True))
        error_without = evaluate_reconstruction(without, self.scene.true_poses)
        error_with = evaluate_reconstruction(with_ba, self.scene.true_poses)
        self.assertLessEqual(error_with["position_error_rmse"],
                             1.05 * error_without["position_error_rmse"])


if __name__ == "__main__":
    unittest.main()
