"""Convert a binary COLMAP model (e.g. a Tanks and Temples scene) to the ETH3D-style layout
the feature stage reads.

Reads <src>/sparse/0/cameras.bin and images.bin and writes

    <dst>/dslr_calibration_undistorted/cameras.txt   (PINHOLE)
    <dst>/dslr_calibration_undistorted/images.txt    (poses only, no 2D points)
    <dst>/images/<name>                              (symlinks to <src>/images)

keeping every `--every`-th image in name order. The COLMAP poses become the
reference poses (evaluation only), like ETH3D's ground truth. If the images are
smaller than the COLMAP camera (some distributions downsample them), the
intrinsics are rescaled to the actual image size.

Usage:
    python colmap_to_eth3d.py ../data/tnt/truck ../data/tnt/truck_every3 --every 3
"""

import argparse
import os
import struct

import cv2

# COLMAP camera models: id -> (name, number of parameters)
CAMERA_MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4),
                 3: ("RADIAL", 5), 4: ("OPENCV", 8)}


def read_cameras_bin(path):
    cameras = {}
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            camera_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            name, n_params = CAMERA_MODELS[model_id]
            params = struct.unpack(f"<{n_params}d", f.read(8 * n_params))
            cameras[camera_id] = (name, width, height, params)
    return cameras


def read_images_bin(path):
    images = {}
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            image_id, qw, qx, qy, qz, tx, ty, tz, camera_id = struct.unpack("<i7di", f.read(64))
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            (n_points,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * n_points, 1)  # x, y (doubles) and point3D id (int64) per 2D point
            images[name.decode()] = (image_id, (qw, qx, qy, qz), (tx, ty, tz), camera_id)
    return images


def pinhole(name, params):
    """fx, fy, cx, cy; only distortion-free models are accepted."""
    if name == "PINHOLE":
        return params
    if name == "SIMPLE_PINHOLE":
        f, cx, cy = params
        return (f, f, cx, cy)
    raise ValueError(f"camera model {name} has distortion; undistort the images first")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src", help="scene folder with images/ and sparse/0/")
    parser.add_argument("dst", help="output scene folder")
    parser.add_argument("--every", type=int, default=1, help="keep every N-th image")
    args = parser.parse_args()

    cameras = read_cameras_bin(os.path.join(args.src, "sparse", "0", "cameras.bin"))
    images = read_images_bin(os.path.join(args.src, "sparse", "0", "images.bin"))
    names = sorted(images)[:: args.every]

    calib = os.path.join(args.dst, "dslr_calibration_undistorted")
    image_dir = os.path.join(args.dst, "images")
    os.makedirs(calib, exist_ok=True)
    os.makedirs(image_dir, exist_ok=True)

    used = sorted({images[n][3] for n in names})
    with open(os.path.join(calib, "cameras.txt"), "w") as f:
        f.write("# CAMERA_ID, MODEL, WIDTH, HEIGHT, fx, fy, cx, cy\n")
        for camera_id in used:
            name, width, height, params = cameras[camera_id]
            fx, fy, cx, cy = pinhole(name, params)
            first = next(n for n in names if images[n][3] == camera_id)
            h, w = cv2.imread(os.path.join(args.src, "images", first)).shape[:2]
            if (w, h) != (width, height):  # COLMAP pixel centres are at +0.5: scale exactly
                sx, sy = w / width, h / height
                fx, cx, fy, cy = fx * sx, cx * sx, fy * sy, cy * sy
                print(f"camera {camera_id}: {width}x{height} -> images are {w}x{h}, K rescaled")
                width, height = w, h
            f.write(f"{camera_id} PINHOLE {width} {height} {fx!r} {fy!r} {cx!r} {cy!r}\n")
    with open(os.path.join(calib, "images.txt"), "w") as f:
        f.write("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n# (no 2D points)\n")
        for name in names:
            image_id, q, t, camera_id = images[name]
            f.write(" ".join(map(repr, (image_id, *q, *t, camera_id))) + f" {name}\n\n")
    for name in names:
        link = os.path.join(image_dir, name)
        if not os.path.lexists(link):
            os.symlink(os.path.abspath(os.path.join(args.src, "images", name)), link)
    print(f"{len(names)} of {len(images)} images, cameras {used} -> {args.dst}")


if __name__ == "__main__":
    main()
