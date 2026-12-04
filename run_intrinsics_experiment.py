"""Intrinsics experiment and COLMAP reference: ground-truth vs COLMAP-estimated intrinsics.

1. COLMAP (pycolmap) reconstructs the scene from the same downscaled images our
   pipeline uses, twice:
     colmap_selfcalib  no calibration given: one shared PINHOLE camera, focal length
                       initialised at COLMAP's default (1.2 x the larger image side,
                       no EXIF in the downscaled copies) and refined by its BA.
     colmap_gtK        the ground-truth intrinsics, held fixed.
   Both are graded against the ground truth like our runs: the COLMAP reference rows.
2. Our pipeline runs with the ground-truth K and with colmap_selfcalib's K (the
   feature stage is rerun with that K, since matching uses it), without BA and with
   BA at the end, --runs times each.

Usage:
    python run_intrinsics_experiment.py ../data/eth3d/courtyard --out ../data/features_output \
        --scan-dir ../data/eth3d/courtyard/dslr_scan_eval --work ../data/colmap_work

Writes results/<scene>_intrinsics_experiment.json and prints a table.
"""

import argparse
import json
import multiprocessing as mp
import os
import pickle
import shutil

import cv2
import numpy as np
import pycolmap

from eth3d_check import read_aligned_scans
from experiment_common import format_table, grade, prepare_scan_metrics
from features import read_cameras, read_images_data, run_feature_stage
from incremental_sfm import IncrementalConfig, incremental_sfm
from two_view_init import SeedInitializationError, initialize_seed

_DATA = {}


# --------------------------------------------------------------------------------------
# COLMAP
# --------------------------------------------------------------------------------------
def prepare_images(scene_dir, scale, image_dir):
    """Downscale like the feature stage, crop all images to a common size from the
    top-left corner (keeps every pixel's coordinates, so K is unchanged) and write
    them as <id>.png without EXIF. Returns our image names (position = image ID)."""
    calib = os.path.join(scene_dir, "dslr_calibration_undistorted")
    names, _ = read_images_data(os.path.join(calib, "images.txt"))
    images = [cv2.resize(cv2.imread(os.path.join(scene_dir, "images", n)), None, fx=scale,
                         fy=scale, interpolation=cv2.INTER_AREA) for n in names]
    h = min(im.shape[0] for im in images)
    w = min(im.shape[1] for im in images)
    os.makedirs(image_dir, exist_ok=True)
    for i, im in enumerate(images):
        cv2.imwrite(os.path.join(image_dir, f"{i:03d}.png"), im[:h, :w])
    return names, (w, h)


def gt_intrinsics(scene_dir, scale):
    """Ground-truth K per image ID, scaled like the feature stage."""
    calib = os.path.join(scene_dir, "dslr_calibration_undistorted")
    cameras = read_cameras(os.path.join(calib, "cameras.txt"))
    names, data = read_images_data(os.path.join(calib, "images.txt"))
    K = {}
    for i, n in enumerate(names):
        K_i = cameras[data[n]["camera_id"]]["K"].copy()
        K_i[:2] *= scale
        K[i] = K_i
    return K


def run_colmap(image_dir, work_dir, fixed_K=None):
    """Feature extraction, exhaustive matching and incremental mapping. With fixed_K
    (image ID -> K) every image gets its own camera with those intrinsics, held fixed.
    Returns the largest reconstruction."""
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir)
    os.makedirs(work_dir)
    database = os.path.join(work_dir, "database.db")
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    mode = pycolmap.CameraMode.PER_IMAGE if fixed_K else pycolmap.CameraMode.SINGLE
    pycolmap.extract_features(database, image_dir, camera_mode=mode, reader_options=reader)

    if fixed_K:
        db = pycolmap.Database.open(database)
        for image in db.read_all_images():
            K = fixed_K[int(os.path.splitext(image.name)[0])]
            camera = db.read_camera(image.camera_id)
            camera.params = [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]
            camera.has_prior_focal_length = True
            db.update_camera(camera)
        db.close()

    pycolmap.match_exhaustive(database)
    options = pycolmap.IncrementalPipelineOptions()
    options.random_seed = 0
    if fixed_K:
        options.ba_refine_focal_length = False
        options.ba_refine_principal_point = False
        options.ba_refine_extra_params = False
    models = pycolmap.incremental_mapping(database, image_dir, os.path.join(work_dir, "sparse"),
                                          options)
    return max(models.values(), key=lambda r: r.num_reg_images())


def colmap_poses_points(reconstruction):
    poses = {}
    for image in reconstruction.images.values():
        if not image.has_pose:
            continue
        cam_from_world = image.cam_from_world
        cam_from_world = cam_from_world() if callable(cam_from_world) else cam_from_world
        poses[int(os.path.splitext(image.name)[0])] = (
            np.array(cam_from_world.rotation.matrix()), np.array(cam_from_world.translation))
    points = {pid: np.array(p.xyz) for pid, p in reconstruction.points3D.items()}
    return poses, points


def colmap_K(reconstruction):
    camera = next(iter(reconstruction.cameras.values()))
    return np.array(camera.calibration_matrix())


# --------------------------------------------------------------------------------------
# Our pipeline with given intrinsics
# --------------------------------------------------------------------------------------
def scene_with_intrinsics(scene_dir, K_scaled, scale, new_dir):
    """Copy of the scene layout whose cameras.txt holds K_scaled / scale for every camera."""
    calib = os.path.join(scene_dir, "dslr_calibration_undistorted")
    new_calib = os.path.join(new_dir, "dslr_calibration_undistorted")
    os.makedirs(new_calib, exist_ok=True)
    shutil.copy(os.path.join(calib, "images.txt"), new_calib)  # reference poses, evaluation only
    fx, fy, cx, cy = (float(v) / scale for v in (K_scaled[0, 0], K_scaled[1, 1],
                                                 K_scaled[0, 2], K_scaled[1, 2]))
    with open(os.path.join(new_calib, "cameras.txt"), "w") as f:
        for camera_id, cam in read_cameras(os.path.join(calib, "cameras.txt")).items():
            f.write(f"{camera_id} PINHOLE {cam['width']} {cam['height']} {fx!r} {fy!r} {cx!r} {cy!r}\n")
    link = os.path.join(new_dir, "images")
    if not os.path.lexists(link):
        os.symlink(os.path.abspath(os.path.join(scene_dir, "images")), link)


def _run(job):
    intrinsics, schedule, run = job
    handoffs, gt_poses, scan, scan_tree = _DATA["data"]
    A = handoffs[intrinsics]
    result = {"intrinsics": intrinsics, "schedule": schedule, "run": run}
    try:
        seed_poses, seed_points, _, _ = initialize_seed(A["K"], A["keypoints"], A["matches"],
                                                        A["tracks"])
        config = IncrementalConfig(random_seed=run, ba_at_end=(schedule == "end"))
        poses, points, logs = incremental_sfm(A["K"], A["keypoints"], A["tracks"], seed_poses,
                                              seed_points, config)
        result.update(grade(poses, points, logs, gt_poses, len(A["keypoints"]), scan, scan_tree))
    except SeedInitializationError as error:
        result["error"] = f"no seed: {error}"
    print(f"done {intrinsics} {schedule} run {run}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene_dir")
    parser.add_argument("--out", default="features_output", help="folder with the saved handoff")
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--scan-dir")
    parser.add_argument("--work", default="colmap_work", help="scratch folder for COLMAP")
    parser.add_argument("--results", default="results")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    scene = os.path.basename(os.path.normpath(args.scene_dir))

    prefix = os.path.join(args.out, f"{scene}_scale{args.scale}")
    with open(prefix + ".pkl", "rb") as f:
        handoff_gt = pickle.load(f)
    with open(prefix + "_gt_EVAL_ONLY.pkl", "rb") as f:
        gt_poses = pickle.load(f)["gt_poses"]
    scan = scan_tree = None
    if args.scan_dir:
        from scipy.spatial import cKDTree
        scan = read_aligned_scans(args.scan_dir)
        scan_tree = cKDTree(scan)
        prepare_scan_metrics(scan)

    # 1. COLMAP, self-calibrated and with the ground-truth intrinsics
    image_dir = os.path.join(args.work, "images")
    names, size = prepare_images(args.scene_dir, args.scale, image_dir)
    K_gt = gt_intrinsics(args.scene_dir, args.scale)
    colmap = {}
    for name, fixed in (("colmap_selfcalib", None), ("colmap_gtK", K_gt)):
        reconstruction = run_colmap(image_dir, os.path.join(args.work, name), fixed)
        poses, points = colmap_poses_points(reconstruction)
        colmap[name] = (reconstruction, poses, points)
        print(f"{name}: {len(poses)}/{len(names)} images, {len(points)} points", flush=True)
    K_colmap = colmap_K(colmap["colmap_selfcalib"][0])
    K_gt_mean = np.mean([K_gt[i] for i in K_gt], axis=0)

    reference_rows = []
    for name, (_, poses, points) in colmap.items():
        row = {"method": name, "image_size": list(size)}
        row.update(grade(poses, points, None, gt_poses, len(names), scan, scan_tree))
        reference_rows.append(row)

    # 2. Our pipeline with the ground-truth K and with COLMAP's K
    colmap_scene = os.path.join(args.work, f"{scene}_colmapK")
    scene_with_intrinsics(args.scene_dir, K_colmap, args.scale, colmap_scene)
    handoff_colmap, _ = run_feature_stage(colmap_scene, args.scale, args.work, figures=False)
    _DATA["data"] = ({"gt": handoff_gt, "colmap": handoff_colmap}, gt_poses, scan, scan_tree)
    jobs = [(k, s, r) for k in ("gt", "colmap") for s in ("none", "end") for r in range(args.runs)]
    with mp.get_context("fork").Pool(args.workers) as pool:
        results = list(pool.imap_unordered(_run, jobs))
    results.sort(key=lambda r: (r["intrinsics"] != "gt", r["schedule"] != "none", r["run"]))

    intrinsics = {
        "K_gt_mean": K_gt_mean.tolist(),
        "K_colmap": K_colmap.tolist(),
        "focal_error_percent": float(100 * (np.mean([K_colmap[0, 0], K_colmap[1, 1]])
                                            / np.mean([K_gt_mean[0, 0], K_gt_mean[1, 1]]) - 1)),
        "principal_point_offset_px": float(np.hypot(K_colmap[0, 2] - K_gt_mean[0, 2],
                                                    K_colmap[1, 2] - K_gt_mean[1, 2])),
    }
    os.makedirs(args.results, exist_ok=True)
    path = os.path.join(args.results, f"{scene}_intrinsics_experiment.json")
    with open(path, "w") as f:
        json.dump({"intrinsics": intrinsics, "colmap": reference_rows, "runs": results}, f,
                  indent=2)

    print("\nIntrinsics (scaled):", json.dumps(intrinsics, indent=1))
    print("\nCOLMAP reference:")
    print(format_table(reference_rows, ("method",)))
    print(f"\nOur pipeline, median over {args.runs} runs:")
    print(format_table(results, ("intrinsics", "schedule")))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
