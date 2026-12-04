"""Show a reconstruction in Open3D: coloured points, camera frustums, and optionally the
reference cameras, a second run, and the laser scan.

Reads the results folder written by run_pipeline.py (points.ply and cameras.json).

    python view_open3d.py results/courtyard
    python view_open3d.py results/courtyard_ba_end --compare results/courtyard
    python view_open3d.py results/courtyard --scan-dir ../data/eth3d/courtyard/dslr_scan_eval

What is drawn
    points          the reconstruction, in the colour of the images
    orange frustums registered cameras (blue: the seed pair)
    green spheres   reference camera centres (ground truth / COLMAP), mapped into this
                    reconstruction's frame; a red line joins each camera to its reference
    grey points     second run (--compare), aligned to this one through the reference
    light points    laser scan (--scan-dir), voxel-downsampled, in this frame

Keys (Open3D window): mouse drag rotates, scroll zooms, shift+drag pans,
+/- point size, R resets the view, H lists all keys, Q quits.

--save FILE.png renders one picture without opening a window (needs an OpenGL context;
on a headless server run it with xvfb-run). --export DIR writes the scene as PLY files
to open in MeshLab or CloudCompare instead.
"""

import argparse
import json
import os

import numpy as np
import open3d as o3d

ORANGE, BLUE, GREEN, RED, GREY = (1.0, 0.5, 0.05), (0.1, 0.35, 1.0), (0.1, 0.75, 0.2), \
    (0.9, 0.1, 0.1), (0.55, 0.55, 0.55)


def load_run(folder):
    cloud = o3d.io.read_point_cloud(os.path.join(folder, "points.ply"))
    with open(os.path.join(folder, "cameras.json")) as f:
        cams = json.load(f)
    poses = {int(i): (np.array(p["R"]), np.array(p["t"])) for i, p in cams["poses"].items()}
    K = {int(i): np.array(k) for i, k in cams["K"].items()}
    ref = cams.get("reference_centers")
    ref = {int(i): np.array(c) for i, c in ref.items()} if ref else {}
    sim3 = cams.get("sim3_to_reference")
    if sim3:
        sim3 = (float(sim3["s"]), np.array(sim3["R"]), np.array(sim3["t"]))
    return cloud, poses, K, ref, sim3, tuple(cams.get("seed_pair") or ())


def scene_size(poses):
    centers = np.array([-R.T @ t for R, t in poses.values()])
    return float(np.linalg.norm(centers.max(0) - centers.min(0))) or 1.0


def frustum(R, t, K, depth, color):
    """Pyramid from the camera centre to the image corners at the given depth."""
    w, h = 2 * K[0, 2], 2 * K[1, 2]
    corners_px = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float)
    rays = (np.linalg.inv(K) @ corners_px.T).T * depth
    center = -R.T @ t
    world = rays @ R + center  # camera -> world: R^T (x - t) = R^T x + center
    points = np.vstack([center, world])
    lines = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]
    lineset = o3d.geometry.LineSet(o3d.utility.Vector3dVector(points),
                                   o3d.utility.Vector2iVector(lines))
    lineset.paint_uniform_color(color)
    return lineset


def reference_geometry(poses, ref, radius):
    geoms = []
    pairs = [(-poses[i][0].T @ poses[i][1], ref[i]) for i in poses if i in ref]
    for _, c in pairs:
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=8)
        sphere.translate(c)
        sphere.paint_uniform_color(GREEN)
        geoms.append(sphere)
    if pairs:
        pts = np.array([p for pair in pairs for p in pair])
        lines = [[2 * k, 2 * k + 1] for k in range(len(pairs))]
        error = o3d.geometry.LineSet(o3d.utility.Vector3dVector(pts),
                                     o3d.utility.Vector2iVector(lines))
        error.paint_uniform_color(RED)
        geoms.append(error)
    return geoms


def to_this_frame(points, sim3):
    """Reference frame -> this reconstruction's frame (inverse of sim3)."""
    s, R, t = sim3
    return (np.asarray(points) - t) @ R / s


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", help="results folder of one run (points.ply, cameras.json)")
    parser.add_argument("--compare", help="results folder of a second run to overlay in grey")
    parser.add_argument("--scan-dir", help="ETH3D scan folder (with scan_alignment.mlp)")
    parser.add_argument("--scan-voxel", type=float, default=0.05,
                        help="scan voxel size, in reference units (default 5 cm)")
    parser.add_argument("--no-reference", action="store_true", help="hide reference cameras")
    parser.add_argument("--frustum", type=float, default=0.03,
                        help="frustum depth as a fraction of the camera spread")
    parser.add_argument("--point-size", type=float, default=2.0)
    parser.add_argument("--save", help="render to this PNG instead of opening a window")
    parser.add_argument("--export", help="write the scene as PLY files into this folder")
    args = parser.parse_args()

    cloud, poses, K, ref, sim3, seed = load_run(args.results)
    size = scene_size(poses)
    geoms = [cloud]
    for i, (R, t) in poses.items():
        geoms.append(frustum(R, t, K[i], args.frustum * size, BLUE if i in seed else ORANGE))
    if ref and not args.no_reference:
        geoms += reference_geometry(poses, ref, 0.004 * size)

    if args.compare:
        other, _, _, _, other_sim3, _ = load_run(args.compare)
        if sim3 is None or other_sim3 is None:
            raise SystemExit("--compare needs both runs to have been aligned to a reference")
        s, R, t = other_sim3  # other -> reference, then reference -> this frame
        moved = to_this_frame(s * np.asarray(other.points) @ R.T + t, sim3)
        other.points = o3d.utility.Vector3dVector(moved)
        other.paint_uniform_color(GREY)
        geoms.append(other)

    if args.scan_dir:
        if sim3 is None:
            raise SystemExit("--scan-dir needs the run to have been aligned to a reference")
        from eth3d_check import read_aligned_scans
        scan = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(read_aligned_scans(args.scan_dir)))
        scan = scan.voxel_down_sample(args.scan_voxel)
        scan.points = o3d.utility.Vector3dVector(to_this_frame(np.asarray(scan.points), sim3))
        scan.paint_uniform_color((0.8, 0.8, 0.85))
        geoms.append(scan)
        print(f"scan: {len(scan.points):,} points after voxel downsampling")

    print(f"{len(cloud.points):,} points, {len(poses)} cameras (seed {seed}), "
          f"{len(ref)} reference cameras")

    if args.export:
        os.makedirs(args.export, exist_ok=True)
        lines = o3d.geometry.LineSet()
        for g in geoms:
            if isinstance(g, o3d.geometry.LineSet):
                lines += g
            elif isinstance(g, o3d.geometry.PointCloud):
                name = "points.ply" if g is cloud else f"cloud_{len(os.listdir(args.export))}.ply"
                o3d.io.write_point_cloud(os.path.join(args.export, name), g)
        o3d.io.write_line_set(os.path.join(args.export, "cameras.ply"), lines)
        print(f"wrote PLY files to {args.export}")
        return

    if args.save:
        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False, width=1600, height=1000)
        for g in geoms:
            vis.add_geometry(g)
        vis.get_render_option().point_size = args.point_size
        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(args.save, do_render=True)
        vis.destroy_window()
        print(f"saved {args.save}")
        return

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=os.path.basename(os.path.normpath(args.results)),
                      width=1600, height=1000)
    for g in geoms:
        vis.add_geometry(g)
    opt = vis.get_render_option()
    opt.point_size = args.point_size
    opt.background_color = np.array([1.0, 1.0, 1.0])
    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    main()
