"""Tests for two-view initialization. Run with: python3 -m unittest -v"""

import unittest
from unittest import mock

import cv2
import numpy as np

from seed_evaluation import (
    distances_to_scan,
    evaluate_seed,
    points_in_true_world,
    relative_pose,
    rotation_error_deg,
    translation_error_deg,
)
from synthetic_data import default_intrinsics, look_at_pose, make_scene, orbit_poses
from two_view_init import (
    POOR_SEED_CONFIG,
    InitConfig,
    SeedInitializationError,
    initialize_seed,
)


def initialize(scene, config=None, seed_pair=None):
    return initialize_seed(
        scene.K, scene.keypoints, scene.matches, scene.tracks, config, seed_pair
    )


def near_identical_scene(baseline=0.02, noise_px=0.0):
    points = np.random.default_rng(4).uniform(-1.0, 1.0, size=(300, 3))
    poses = {
        0: look_at_pose((0.0, 0.0, -6.0)),
        1: look_at_pose((baseline, 0.0, -6.0)),
    }
    return make_scene(poses=poses, points=points, noise_px=noise_px)


def flat_scene(relief=0.0):
    """A wall seen by two almost co-located cameras and one distant camera."""
    rng = np.random.default_rng(5)
    points = rng.uniform(-1.5, 1.5, size=(300, 3))
    points[:, 2] = rng.uniform(-relief, relief, size=300)
    poses = {
        0: look_at_pose((0.0, 0.0, -6.0)),
        1: look_at_pose((0.02, 0.0, -6.0)),
        2: look_at_pose((3.0, 0.5, -5.2)),
    }
    scene = make_scene(poses=poses, points=points, noise_px=0.3)
    for pair in ((0, 2), (1, 2)):
        scene.matches[pair] = scene.matches[pair][:150]
    return scene


class AccuracyTests(unittest.TestCase):
    def assert_recovers_truth(self, scene, max_point_error):
        poses, points3d, (image_i, image_j), _ = initialize(scene)
        R_true, t_true, baseline = relative_pose(scene.true_poses, image_i, image_j)
        R, t = poses[image_j]

        self.assertLess(rotation_error_deg(R, R_true), 0.1)
        self.assertLess(translation_error_deg(t, t_true), 0.2)

        R_i, t_i = scene.true_poses[image_i]
        errors = [
            np.linalg.norm(point * baseline - (R_i @ scene.true_points[tid] + t_i))
            for tid, point in points3d.items()
        ]
        self.assertLess(np.median(errors), max_point_error)

    def test_recovers_pose_and_points_from_noiseless_data(self):
        self.assert_recovers_truth(make_scene(noise_px=0.0), 1e-3)

    def test_recovers_pose_and_points_from_noisy_data(self):
        self.assert_recovers_truth(make_scene(noise_px=0.5), 0.05)

    def test_recovers_truth_with_outlier_matches(self):
        self.assert_recovers_truth(make_scene(noise_px=0.3, outlier_fraction=0.3), 0.05)

    def test_pose_stays_accurate_across_random_scenes(self):
        rotation_errors = []
        for seed in range(20):
            scene = make_scene(noise_px=0.3, outlier_fraction=0.3, seed=seed)
            poses, _, (image_i, image_j), _ = initialize(scene)
            R_true, _, _ = relative_pose(scene.true_poses, image_i, image_j)
            rotation_errors.append(rotation_error_deg(poses[image_j][0], R_true))
        # Refitting on the true inliers from the true pose gives a worst case of
        # about 0.11 deg on these scenes, so this limit sits just above that.
        self.assertLess(np.max(rotation_errors), 0.15)

    def test_recovers_truth_with_per_image_intrinsics(self):
        scene = make_scene(noise_px=0.0)
        shared = scene.K
        scene.K = {image_id: shared for image_id in scene.keypoints}
        self.assert_recovers_truth(scene, 1e-3)

    def test_handles_different_focal_lengths(self):
        """Keypoints of one image are rescaled, as if taken with another camera."""
        scene = make_scene(noise_px=0.0)
        K_other = default_intrinsics()
        K_other[0, 0] = K_other[1, 1] = 1500.0
        K_other[0, 2], K_other[1, 2] = 700.0, 500.0
        for image_id in (1, 3, 5):
            normalized = (scene.keypoints[image_id] - scene.K[:2, 2]) / 1000.0
            scene.keypoints[image_id] = normalized * 1500.0 + K_other[:2, 2]
        shared = scene.K
        scene.K = {i: K_other if i in (1, 3, 5) else shared for i in scene.keypoints}
        self.assert_recovers_truth(scene, 1e-3)


class ConventionTests(unittest.TestCase):
    def setUp(self):
        self.scene = make_scene(outlier_fraction=0.2)
        self.poses, self.points3d, self.seed_pair, self.diagnostics = initialize(self.scene)

    def test_first_seed_image_is_world_origin(self):
        R, t = self.poses[self.seed_pair[0]]
        np.testing.assert_array_equal(R, np.eye(3))
        np.testing.assert_array_equal(t, np.zeros(3))

    def test_seed_translation_has_unit_length(self):
        _, t = self.poses[self.seed_pair[1]]
        self.assertEqual(t.shape, (3,))
        self.assertAlmostEqual(np.linalg.norm(t), 1.0)

    def test_output_has_exactly_the_seed_cameras(self):
        self.assertEqual(set(self.poses), set(self.seed_pair))

    def test_point_keys_are_track_ids_seen_in_both_seed_images(self):
        image_i, image_j = self.seed_pair
        self.assertTrue(self.points3d)
        for track_id, point in self.points3d.items():
            self.assertIn(track_id, self.scene.tracks)
            self.assertIn(image_i, self.scene.tracks[track_id])
            self.assertIn(image_j, self.scene.tracks[track_id])
            self.assertEqual(point.shape, (3,))

    def test_each_point_projects_onto_its_own_tracked_keypoints(self):
        for track_id, point in self.points3d.items():
            for image_id, (R, t) in self.poses.items():
                keypoint_id = self.scene.tracks[track_id][image_id]
                projected = self.scene.K @ (R @ point + t)
                pixel = projected[:2] / projected[2]
                observed = self.scene.keypoints[image_id][keypoint_id]
                self.assertLessEqual(np.linalg.norm(pixel - observed), 2.0)

    def test_reported_reprojection_error_respects_the_threshold(self):
        limit = InitConfig().max_reprojection_error_px
        self.assertLessEqual(self.diagnostics["reprojection_error_px"]["max"], limit)


class HandoffToIncrementalTests(unittest.TestCase):
    def test_new_camera_registers_with_pnp_in_the_seed_frame(self):
        scene = make_scene(noise_px=0.3)
        poses, points3d, (image_i, image_j), _ = initialize(scene)
        new_image = next(i for i in scene.keypoints if i not in (image_i, image_j))

        track_ids = [tid for tid in points3d if new_image in scene.tracks[tid]]
        object_points = np.array([points3d[tid] for tid in track_ids])
        image_points = np.array(
            [scene.keypoints[new_image][scene.tracks[tid][new_image]] for tid in track_ids]
        )
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            object_points, image_points, scene.K, None, reprojectionError=2.0
        )

        self.assertTrue(success)
        self.assertGreater(len(inliers), 0.9 * len(track_ids))

        # The new camera must agree with its true pose relative to the world camera.
        R_true, t_true, baseline = relative_pose(scene.true_poses, image_i, new_image)
        _, _, seed_baseline = relative_pose(scene.true_poses, image_i, image_j)
        R_new = cv2.Rodrigues(rvec)[0]
        self.assertLess(rotation_error_deg(R_new, R_true), 1.0)
        np.testing.assert_allclose(tvec.ravel() * seed_baseline, t_true, atol=0.05)


class SeedSelectionTests(unittest.TestCase):
    def test_prefers_parallax_over_a_narrow_pair_with_more_matches(self):
        # Images 0 and 1 are almost co-located. Image 2 gives real parallax but
        # has fewer matches, so match count alone would pick the narrow pair.
        rng = np.random.default_rng(1)
        points = rng.uniform(-1.0, 1.0, size=(300, 3))
        poses = {
            0: look_at_pose((0.0, 0.0, -6.0)),
            1: look_at_pose((0.02, 0.0, -6.0)),
            2: look_at_pose((3.0, 0.0, -5.2), target=(1.2, 0.0, 0.0)),
        }
        scene = make_scene(poses=poses, points=points)
        for pair in ((0, 2), (1, 2)):
            scene.matches[pair] = scene.matches[pair][:150]

        _, _, seed_pair, _ = initialize(scene)

        self.assertIn(2, seed_pair)

    def test_falls_back_when_the_best_scored_pair_fails(self):
        scene = make_scene(outlier_fraction=0.0, noise_px=0.2)
        # Scramble one pair's keypoints so it cannot give a consistent geometry.
        rng = np.random.default_rng(2)
        pair = (0, 3)
        tracked_i = [track[0] for track in scene.tracks.values() if 0 in track and 3 in track]
        scene.keypoints[0][tracked_i] = rng.uniform((0, 0), (1280, 960), (len(tracked_i), 2))
        scene.matches = {
            pair: scene.matches[pair],
            (1, 4): scene.matches[(1, 4)],
        }

        _, points3d, seed_pair, diagnostics = initialize(scene)

        self.assertEqual(seed_pair, (1, 4))
        self.assertTrue(points3d)
        self.assertEqual(len(diagnostics["attempts"]), 2)
        self.assertEqual(diagnostics["attempts"][0]["pair"], pair)
        self.assertIsNotNone(diagnostics["attempts"][0]["failure"])


    def test_flat_scene_rejects_the_pair_with_too_little_motion(self):
        _, _, seed_pair, diagnostics = initialize(flat_scene())
        self.assertIn(2, seed_pair)
        failures = {a["pair"]: a["failure"] for a in diagnostics["attempts"]}
        self.assertIsNotNone(failures[(0, 1)])  # too little parallax: no points survive

    def test_compares_valid_pairs_rather_than_taking_the_first(self):
        scene = make_scene()
        _, _, seed_pair, diagnostics = initialize(scene)
        qualities = [a["quality"] for a in diagnostics["attempts"] if a["quality"]]
        self.assertGreater(len(qualities), 1)
        self.assertEqual(diagnostics["quality"], max(qualities))
        self.assertEqual(seed_pair, diagnostics["seed_pair"])

    def test_tries_more_pairs_only_until_the_candidate_limit(self):
        scene = make_scene()
        _, _, _, diagnostics = initialize(scene, InitConfig(max_seed_candidates=2))
        self.assertEqual(len(diagnostics["attempts"]), 2)

    def test_solver_error_on_one_pair_does_not_stop_the_run(self):
        real = cv2.findEssentialMat
        calls = []

        def fail_once(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise cv2.error("degenerate")
            return real(*args, **kwargs)

        with mock.patch("two_view_init.cv2.findEssentialMat", fail_once):
            _, points3d, _, diagnostics = initialize(make_scene())

        self.assertTrue(points3d)
        self.assertIn("solver error", diagnostics["attempts"][0]["failure"])


class ForcedSeedTests(unittest.TestCase):
    def test_uses_the_requested_pair(self):
        _, points3d, seed_pair, diagnostics = initialize(make_scene(), seed_pair=(1, 3))
        self.assertEqual(seed_pair, (1, 3))
        self.assertTrue(points3d)
        self.assertEqual(len(diagnostics["attempts"]), 1)

    def test_reversed_pair_makes_its_first_image_the_world_origin(self):
        scene = make_scene(noise_px=0.0)
        poses, _, seed_pair, _ = initialize(scene, seed_pair=(3, 1))
        self.assertEqual(seed_pair, (3, 1))
        np.testing.assert_array_equal(poses[3][0], np.eye(3))
        R_true, _, _ = relative_pose(scene.true_poses, 3, 1)
        self.assertLess(rotation_error_deg(poses[1][0], R_true), 0.1)

    def test_pair_without_matches_is_an_error(self):
        with self.assertRaises(SeedInitializationError):
            initialize(make_scene(), seed_pair=(0, 99))

    def test_near_identical_pair_fails_the_default_filters(self):
        with self.assertRaises(SeedInitializationError) as caught:
            initialize(near_identical_scene(), seed_pair=(0, 1))
        self.assertIn("points passed filtering", caught.exception.diagnostics["attempts"][0]["failure"])

    def test_poor_seed_config_reconstructs_a_near_identical_pair(self):
        scene = near_identical_scene(noise_px=0.3)
        poses, points3d, _, diagnostics = initialize(scene, POOR_SEED_CONFIG, (0, 1))
        self.assertEqual(set(poses), {0, 1})
        self.assertGreater(len(points3d), 100)
        self.assertLess(diagnostics["triangulation_angle_deg"]["median"], 1.0)


def scene_with_false_pair():
    """Replace the matches of images 0 and 1 with ones agreeing on a wrong rotation.

    This imitates repeated structure: the pair is self-consistent, so it passes
    every two-view filter, but the other images still show the true geometry.
    """
    scene = make_scene(noise_px=0.2)
    R_true, t_true = scene.true_poses[1]
    wrong = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(25.0)]))[0] @ R_true
    fake_poses = {0: scene.true_poses[0], 1: (wrong, t_true)}
    points = np.random.default_rng(6).uniform(-1.5, 1.5, size=(400, 3))
    fake = make_scene(poses=fake_poses, points=points, noise_px=0.2, n_distractors=0, seed=7)

    offsets = {image_id: len(scene.keypoints[image_id]) for image_id in (0, 1)}
    for image_id in (0, 1):
        scene.keypoints[image_id] = np.vstack([scene.keypoints[image_id], fake.keypoints[image_id]])
    fake_tracks = {}
    for track_id, track in fake.tracks.items():
        fake_tracks[track_id + 100000] = {i: k + offsets[i] for i, k in track.items()}
    scene.tracks = {
        **{tid: {i: k for i, k in t.items() if i != 1} for tid, t in scene.tracks.items()},
        **fake_tracks,
    }
    scene.matches[(0, 1)] = fake.matches[(0, 1)] + np.array([offsets[0], offsets[1]])
    return scene


class WrongPoseTests(unittest.TestCase):
    def test_false_pair_passes_when_the_cycle_check_is_off(self):
        config = InitConfig(max_cycle_rotation_deg=180.0)
        _, points3d, _, _ = initialize(scene_with_false_pair(), config, (0, 1))
        self.assertGreater(len(points3d), 100)

    def test_cycle_check_rejects_a_self_consistent_false_pair(self):
        with self.assertRaises(SeedInitializationError) as caught:
            initialize(scene_with_false_pair(), seed_pair=(0, 1))
        self.assertIn("disagrees", caught.exception.diagnostics["attempts"][0]["failure"])

    def test_true_pair_agrees_with_its_cycles(self):
        _, _, _, diagnostics = initialize(make_scene(noise_px=0.3))
        self.assertLess(diagnostics["cycle_rotation_error_deg"], 1.0)

    def test_automatic_selection_skips_the_false_pair(self):
        scene = scene_with_false_pair()
        poses, _, seed_pair, _ = initialize(scene)
        self.assertNotEqual(seed_pair, (0, 1))
        R_true, _, _ = relative_pose(scene.true_poses, *seed_pair)
        self.assertLess(rotation_error_deg(poses[seed_pair[1]][0], R_true), 0.5)

    def test_point_contradicted_by_another_view_is_removed(self):
        scene = make_scene(noise_px=0.2)
        _, points3d, seed_pair, _ = initialize(scene)
        other = next(i for i in scene.keypoints if i not in seed_pair)
        track_id = next(t for t in points3d if other in scene.tracks[t])
        scene.keypoints[other][scene.tracks[track_id][other]] += 40.0

        _, points3d, _, diagnostics = initialize(scene, seed_pair=seed_pair)

        self.assertNotIn(track_id, points3d)
        self.assertGreaterEqual(diagnostics["n_rejected_by_other_views"], 1)

    def test_single_route_cannot_reject_a_good_pair(self):
        """On an exact plane the other two sides of the only triangle are wrong."""
        scene = flat_scene()
        poses, _, _, diagnostics = initialize(scene, seed_pair=(0, 2))
        self.assertGreater(diagnostics["cycle_rotation_error_deg"], 5.0)
        R_true, _, _ = relative_pose(scene.true_poses, 0, 2)
        self.assertLess(rotation_error_deg(poses[2][0], R_true), 0.5)

    def test_pair_with_no_third_image_is_left_unchecked(self):
        scene = make_scene(poses=orbit_poses(2, step_deg=30.0))
        _, _, _, diagnostics = initialize(scene)
        self.assertIsNone(diagnostics["cycle_rotation_error_deg"])
        self.assertIsNone(diagnostics["median_view_inlier_ratio"])


class NarrowBaselineTests(unittest.TestCase):
    def test_recovers_pose_when_points_are_past_the_recover_pose_limit(self):
        """With a 0.02 baseline, every point is about 300 baselines away."""
        scene = near_identical_scene(noise_px=0.0)
        poses, _, _, _ = initialize(scene, POOR_SEED_CONFIG, (0, 1))
        R_true, t_true, _ = relative_pose(scene.true_poses, 0, 1)
        self.assertLess(rotation_error_deg(poses[1][0], R_true), 0.01)
        self.assertLess(translation_error_deg(poses[1][1], t_true), 1.0)


class EvaluationTests(unittest.TestCase):
    def test_error_formulas_give_known_angles(self):
        rotation = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(30.0)]))[0]
        self.assertAlmostEqual(rotation_error_deg(rotation, np.eye(3)), 30.0)
        self.assertAlmostEqual(
            translation_error_deg(np.array([1.0, 0, 0]), np.array([0, 5.0, 0])), 90.0
        )

    def test_rotation_error_stays_accurate_for_tiny_angles(self):
        rotation = cv2.Rodrigues(np.array([0.0, np.radians(0.002), 0.0]))[0]
        slightly_off = rotation * (1.0 + 1e-7)  # like a pose read from rounded values
        self.assertAlmostEqual(rotation_error_deg(slightly_off, np.eye(3)), 0.002, places=5)

    def test_noiseless_seed_evaluates_to_almost_no_error(self):
        scene = make_scene(noise_px=0.0)
        poses, points3d, seed_pair, _ = initialize(scene)
        result = evaluate_seed(
            scene.K, scene.keypoints, scene.tracks, poses, points3d, seed_pair, scene.true_poses
        )
        self.assertLess(result["rotation_error_deg"], 1e-3)
        self.assertLess(result["translation_error_deg"], 1e-3)
        self.assertLess(result["pose_induced_point_error"]["median"], 1e-3)

    def test_true_pose_triangulation_isolates_pose_error(self):
        """Corrupting only the pose must show up as pose-induced point error."""
        scene = make_scene(noise_px=0.0)
        poses, points3d, seed_pair, _ = initialize(scene)
        image_j = seed_pair[1]
        R, t = poses[image_j]
        bad_R = cv2.Rodrigues(np.array([0.0, np.radians(1.0), 0.0]))[0] @ R
        moved = {tid: bad_R @ R.T @ point for tid, point in points3d.items()}
        result = evaluate_seed(
            scene.K,
            scene.keypoints,
            scene.tracks,
            {**poses, image_j: (bad_R, t)},
            moved,
            seed_pair,
            scene.true_poses,
        )
        self.assertAlmostEqual(result["rotation_error_deg"], 1.0, places=2)
        self.assertGreater(result["pose_induced_point_error"]["median"], 0.01)

    def test_points_map_back_onto_the_true_world_and_scan(self):
        scene = make_scene(noise_px=0.0)
        _, points3d, seed_pair, _ = initialize(scene)
        world = points_in_true_world(points3d, seed_pair, scene.true_poses)
        for track_id, point in world.items():
            np.testing.assert_allclose(point, scene.true_points[track_id], atol=1e-3)

        scan = np.array(list(scene.true_points.values()))
        distances = distances_to_scan(world, scan)
        self.assertEqual(len(distances), len(world))
        self.assertLess(np.max(distances), 1e-3)


class FailureTests(unittest.TestCase):
    def assert_no_seed(self, scene, config=None):
        with self.assertRaises(SeedInitializationError) as caught:
            initialize(scene, config)
        return caught.exception.diagnostics

    def test_rejects_pure_rotation(self):
        R_a, _ = look_at_pose((0.0, 0.0, -6.0))
        rotation = cv2.Rodrigues(np.array([0.0, np.radians(8.0), 0.0]))[0]
        center = np.array([0.0, 0.0, -6.0])
        R_b = rotation @ R_a
        poses = {0: (R_a, -R_a @ center), 1: (R_b, -R_b @ center)}
        self.assert_no_seed(make_scene(poses=poses, noise_px=0.3))

    def test_rejects_too_few_matches(self):
        rng = np.random.default_rng(3)
        scene = make_scene(points=rng.uniform(-1, 1, size=(10, 3)))
        diagnostics = self.assert_no_seed(scene)
        self.assertEqual(diagnostics["attempts"], [])

    def test_rejects_empty_input(self):
        with self.assertRaises(SeedInitializationError):
            initialize_seed(default_intrinsics(), {}, {}, {})

    def test_matches_outside_any_track_produce_no_points(self):
        scene = make_scene()
        scene.tracks = {}
        self.assert_no_seed(scene)

    def test_match_disagreeing_with_its_track_produces_no_point(self):
        scene = make_scene(poses=orbit_poses(2, step_deg=30.0))
        track_id, track = next(iter(scene.tracks.items()))
        scene.matches[(0, 1)] = np.array(
            [row for row in scene.matches[(0, 1)] if row[0] != track[0]]
            + [[track[0], (track[1] + 1) % len(scene.keypoints[1])]]
        )
        _, points3d, _, _ = initialize(scene)
        self.assertNotIn(track_id, points3d)


if __name__ == "__main__":
    unittest.main()
