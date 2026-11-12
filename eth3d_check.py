"""Check two-view initialization on a real ETH3D scene.

TEMPORARY: the matching and track building here are a simple stand-in for
the feature module, written only so the seed code can run on real images.
Replace build_feature_output() with the feature module when it is ready.

Usage:
    python3 eth3d_check.py SCENE_DIR [--scale 0.25] [--out DIR] [--scan-dir DIR]
        [--force-closest-pair]

SCENE_DIR holds dslr_calibration_undistorted/ and images/dslr_images_undistorted/.
"""

import argparse
import itertools
import pickle
import re
import time
from pathlib import Path

import cv2
import numpy as np

from demo_two_view_init import plot_initial_reconstruction
from seed_evaluation import (
    distances_to_scan,
    evaluate_seed,
    points_in_true_world,
    relative_pose,
    rotation_error_deg,
    translation_error_deg,
)
from two_view_init import (
    POOR_SEED_CONFIG,
    SeedInitializationError,
    _normalize,
    format_report,
    initialize_seed,
)

RATIO_TEST = 0.75
RANSAC_THRESHOLD_PX = 1.0
MIN_VERIFIED_MATCHES = 30


def quaternion_to_rotation(w, x, y, z):
    # The files store 6 decimals, so the quaternions are not exactly unit length.
    w, x, y, z = np.array([w, x, y, z]) / np.linalg.norm([w, x, y, z])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def read_cameras(path):
    """Return camera ID -> K from a COLMAP cameras.txt with pinhole cameras."""
    cameras = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        fields = line.split()
        camera_id, model = int(fields[0]), fields[1]
        params = [float(v) for v in fields[4:]]
        if model == "PINHOLE":
            fx, fy, cx, cy = params
        elif model == "SIMPLE_PINHOLE":
            fx, cx, cy = params
            fy = fx
        else:
            raise ValueError(f"Expected undistorted cameras, found {model}")
        cameras[camera_id] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    return cameras


def read_images(path):
    """Return a list of (name, camera ID, R, t), sorted by name.

    COLMAP images.txt has two lines per image; the second lists 2D points and
    can be empty, so lines must not be skipped when blank.
    """
    lines = [line for line in Path(path).read_text().splitlines() if not line.startswith("#")]
    images = []
    for line in lines[0::2]:
        fields = line.split()
        if not fields:
            continue
        qw, qx, qy, qz, tx, ty, tz = (float(v) for v in fields[1:8])
        R = quaternion_to_rotation(qw, qx, qy, qz)
        images.append((fields[9], int(fields[8]), R, np.array([tx, ty, tz])))
    return sorted(images, key=lambda image: image[0])


def load_scene(scene_dir, scale):
    """Return gray images, K, and true poses keyed by consecutive image IDs."""
    scene_dir = Path(scene_dir)
    calibration = scene_dir / "dslr_calibration_undistorted"
    cameras = read_cameras(calibration / "cameras.txt")
    entries = read_images(calibration / "images.txt")

    gray, K, true_poses, names = {}, {}, {}, {}
    for image_id, (name, camera_id, R, t) in enumerate(entries):
        path = scene_dir / "images" / name
        if not path.exists():
            path = scene_dir / "images" / "dslr_images_undistorted" / Path(name).name
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(path)
        full_height, full_width = image.shape
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        # Pixel centers move under resizing, so scale by the true size ratio and
        # keep COLMAP's convention that pixel centers sit at half-integers.
        height, width = image.shape
        K_image = cameras[camera_id].copy()
        K_image[0] *= width / full_width
        K_image[1] *= height / full_height

        gray[image_id] = image
        K[image_id] = K_image
        true_poses[image_id] = (R, t)
        names[image_id] = Path(name).name
    return gray, K, true_poses, names


def extract_features(gray):
    sift = cv2.SIFT_create(nfeatures=8000)
    keypoints, descriptors = {}, {}
    for image_id, image in gray.items():
        found, described = sift.detectAndCompute(image, None)
        # OpenCV puts pixel centers at integers; COLMAP's K puts them at +0.5.
        keypoints[image_id] = np.array([k.pt for k in found], dtype=np.float64) + 0.5
        # RootSIFT makes L2 distance behave like the better Hellinger distance.
        described = described / np.maximum(described.sum(axis=1, keepdims=True), 1e-9)
        descriptors[image_id] = np.sqrt(described).astype(np.float32)
    return keypoints, descriptors


def match_pair(descriptors_i, descriptors_j, keypoints_i, keypoints_j, K_i, K_j, matcher):
    """Return verified (M, 2) keypoint-ID pairs, with counts for reporting."""
    forward = matcher.knnMatch(descriptors_i, descriptors_j, k=2)
    backward = matcher.knnMatch(descriptors_j, descriptors_i, k=1)
    mutual_of_j = {pair[0].queryIdx: pair[0].trainIdx for pair in backward if pair}
    candidates = np.array(
        [
            (pair[0].queryIdx, pair[0].trainIdx)
            for pair in forward
            if len(pair) == 2
            and pair[0].distance < RATIO_TEST * pair[1].distance
            and mutual_of_j.get(pair[0].trainIdx) == pair[0].queryIdx
        ],
        dtype=np.int64,
    ).reshape(-1, 2)
    if len(candidates) < MIN_VERIFIED_MATCHES:
        return None, len(candidates)

    norm_i = _normalize(keypoints_i[candidates[:, 0]], K_i)
    norm_j = _normalize(keypoints_j[candidates[:, 1]], K_j)
    focal = np.mean([K_i[0, 0], K_i[1, 1], K_j[0, 0], K_j[1, 1]])
    _, mask = cv2.findEssentialMat(
        norm_i,
        norm_j,
        np.eye(3),
        method=cv2.RANSAC,
        prob=0.999,
        threshold=RANSAC_THRESHOLD_PX / focal,
    )
    if mask is None:
        return None, len(candidates)
    verified = candidates[mask.ravel() > 0]
    if len(verified) < MIN_VERIFIED_MATCHES:
        return None, len(candidates)
    return verified, len(candidates)


def build_tracks(matches):
    """Merge matches with union-find, dropping tracks that repeat an image."""
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for (image_i, image_j), pair_matches in matches.items():
        for a, b in pair_matches:
            parent[find((image_i, int(a)))] = find((image_j, int(b)))

    groups = {}
    for node in list(parent):
        groups.setdefault(find(node), []).append(node)

    tracks = {}
    n_conflicting = 0
    for members in groups.values():
        if len({image_id for image_id, _ in members}) != len(members):
            n_conflicting += 1
            continue
        tracks[len(tracks)] = dict(members)
    return tracks, n_conflicting


def build_feature_output(gray, K):
    """Stand-in for the feature stage: return keypoints, matches, tracks, and statistics."""
    keypoints, descriptors = extract_features(gray)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches = {}
    n_candidates = n_verified = 0
    for image_i, image_j in itertools.combinations(sorted(gray), 2):
        verified, n_pair_candidates = match_pair(
            descriptors[image_i],
            descriptors[image_j],
            keypoints[image_i],
            keypoints[image_j],
            K[image_i],
            K[image_j],
            matcher,
        )
        n_candidates += n_pair_candidates
        if verified is not None:
            matches[(image_i, image_j)] = verified
            n_verified += len(verified)
    tracks, n_conflicting = build_tracks(matches)
    return (
        keypoints,
        matches,
        tracks,
        {
            "n_candidates": n_candidates,
            "n_verified": n_verified,
            "n_conflicting_tracks": n_conflicting,
        },
    )


def closest_matched_pair(matches, true_poses):
    """Return the matched pair with the smallest true camera distance."""
    return min(matches, key=lambda pair: relative_pose(true_poses, *pair)[2])


def register_third_camera(K, keypoints, tracks, points3d, seed_pair, true_poses):
    """Incremental-style check: register the best unused image with PnP."""
    counts = {}
    for track_id in points3d:
        for image_id in tracks[track_id]:
            if image_id not in seed_pair:
                counts[image_id] = counts.get(image_id, 0) + 1
    if not counts:
        return None
    new_image = max(counts, key=counts.get)
    track_ids = [tid for tid in points3d if new_image in tracks[tid]]
    object_points = np.array([points3d[tid] for tid in track_ids])
    image_points = np.array([keypoints[new_image][tracks[tid][new_image]] for tid in track_ids])
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        object_points, image_points, K[new_image], None, reprojectionError=2.0, iterationsCount=1000
    )
    if not success or inliers is None:
        return {"image": new_image, "n_correspondences": len(track_ids), "registered": False}

    R_true, t_true, _ = relative_pose(true_poses, seed_pair[0], new_image)
    R_new = cv2.Rodrigues(rvec)[0]
    return {
        "image": new_image,
        "registered": True,
        "n_correspondences": len(track_ids),
        "n_inliers": len(inliers),
        "rotation_error_deg": rotation_error_deg(R_new, R_true),
        "translation_error_deg": translation_error_deg(tvec.ravel(), t_true),
    }


def read_ply_points(path):
    """Read x, y, z from a binary or ASCII PLY file with float vertices."""
    with open(path, "rb") as file:
        header = []
        while True:
            line = file.readline().decode("ascii", "replace").strip()
            header.append(line)
            if line == "end_header":
                break
        n_vertices = int(next(re.findall(r"\d+", h)[0] for h in header if h.startswith("element vertex")))
        ply_format = next(h.split()[1] for h in header if h.startswith("format"))
        types = {
            "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
            "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
            "ushort": "u2", "uint16": "u2", "short": "i2", "int16": "i2",
            "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
        }
        fields = []
        in_vertex = False
        for line in header:
            if line.startswith("element"):
                in_vertex = line.startswith("element vertex")
            elif in_vertex and line.startswith("property"):
                _, kind, name = line.split()
                fields.append((name, types[kind]))
        if ply_format == "ascii":
            data = np.loadtxt(file, max_rows=n_vertices)
            names = [name for name, _ in fields]
            return data[:, [names.index(axis) for axis in "xyz"]]
        endian = "<" if ply_format == "binary_little_endian" else ">"
        dtype = np.dtype([(name, endian + kind) for name, kind in fields])
        vertices = np.fromfile(file, dtype=dtype, count=n_vertices)
    return np.column_stack([vertices[axis] for axis in "xyz"]).astype(np.float64)


def read_aligned_scans(scan_dir):
    """Return all laser scans in a directory, moved into the ground-truth frame.

    Each scan is stored in its own frame. scan_alignment.mlp gives the 4 x 4
    matrix that places it.
    """
    scan_dir = Path(scan_dir)
    project = (scan_dir / "scan_alignment.mlp").read_text()
    entries = re.findall(
        r'filename="([^"]+)".*?<MLMatrix44>(.*?)</MLMatrix44>', project, flags=re.DOTALL
    )
    scans = []
    for filename, matrix_text in entries:
        matrix = np.array(matrix_text.split(), dtype=np.float64).reshape(4, 4)
        points = read_ply_points(scan_dir / filename)
        scans.append(points @ matrix[:3, :3].T + matrix[:3, 3])
    return np.vstack(scans)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene_dir")
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--out", default=".")
    parser.add_argument("--scan-dir", help="directory with scan PLYs and scan_alignment.mlp")
    parser.add_argument("--force-closest-pair", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    start = time.time()
    gray, K, true_poses, names = load_scene(args.scene_dir, args.scale)
    first = next(iter(gray))
    print(f"Images: {len(gray)} at {gray[first].shape[1]}x{gray[first].shape[0]}")

    cache = out / f"features_scale{args.scale}.pkl"
    if cache.exists():
        keypoints, matches, tracks, stats = pickle.loads(cache.read_bytes())
        print("Loaded cached matches")
    else:
        keypoints, matches, tracks, stats = build_feature_output(gray, K)
        cache.write_bytes(pickle.dumps((keypoints, matches, tracks, stats)))
    lengths = [len(track) for track in tracks.values()]
    print(
        f"Keypoints per image: {np.mean([len(k) for k in keypoints.values()]):.0f}\n"
        f"Matched pairs: {len(matches)} of {len(gray) * (len(gray) - 1) // 2}\n"
        f"Candidate matches: {stats['n_candidates']}, verified: {stats['n_verified']}\n"
        f"Tracks: {len(tracks)} (dropped {stats['n_conflicting_tracks']} conflicting), "
        f"mean length {np.mean(lengths):.2f}\n"
        f"Matching stage took {time.time() - start:.0f} s"
    )

    start = time.time()
    if args.force_closest_pair:
        forced = closest_matched_pair(matches, true_poses)
        print(f"Forcing closest pair {forced}: {relative_pose(true_poses, *forced)[2]:.3f} m apart")
        result = initialize_seed(K, keypoints, matches, tracks, POOR_SEED_CONFIG, forced)
    else:
        result = initialize_seed(K, keypoints, matches, tracks)
    camera_poses, points3d, seed_pair, diagnostics = result
    print(f"\nInitialization took {time.time() - start:.1f} s")
    print(format_report(diagnostics))
    print(f"Seed images: {names[seed_pair[0]]}, {names[seed_pair[1]]}")
    print(f"True baseline: {relative_pose(true_poses, *seed_pair)[2]:.3f} m")
    print("\nPairs compared:")
    for attempt in diagnostics["attempts"]:
        quality = "-" if attempt["quality"] is None else f"{attempt['quality']:.1f}"
        print(
            f"  {str(attempt['pair']):10} score {attempt['score']:7.1f} "
            f"H ratio {attempt['homography_ratio']:.2f} "
            f"spread {attempt['homography_spread']:.2f} "
            f"quality {quality:>7} {attempt['failure'] or ''}"
        )

    evaluation = evaluate_seed(K, keypoints, tracks, camera_poses, points3d, seed_pair, true_poses)
    print("\nAgainst ground truth:")
    print(f"  Rotation error:     {evaluation['rotation_error_deg']:.3f} deg")
    print(f"  Translation error:  {evaluation['translation_error_deg']:.3f} deg")
    print(f"  Point error from pose alone (baselines): {evaluation['pose_induced_point_error']}")

    third = register_third_camera(K, keypoints, tracks, points3d, seed_pair, true_poses)
    print(f"\nThird camera (PnP): {third}")

    if args.scan_dir:
        scan = read_aligned_scans(args.scan_dir)
        world = points_in_true_world(points3d, seed_pair, true_poses)
        distances = distances_to_scan(world, scan)
        print(
            f"\nLaser scan: {len(scan)} points. Distance from seed points (m): "
            f"median {np.median(distances):.4f}, p95 {np.percentile(distances, 95):.4f}, "
            f"max {np.max(distances):.4f}"
        )

    figure = out / ("closest_pair.png" if args.force_closest_pair else "seed.png")
    plot_initial_reconstruction(camera_poses, points3d, diagnostics, figure)
    print(f"\nSaved {figure}")


if __name__ == "__main__":
    try:
        main()
    except SeedInitializationError as error:
        print(f"No seed: {error}")
        for attempt in error.diagnostics["attempts"]:
            print(f"  {attempt['pair']}: {attempt['failure']}")
