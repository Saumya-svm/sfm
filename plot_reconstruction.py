"""Figures and point-cloud export for the incremental reconstruction (for the report)."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from incremental_sfm import camera_center  # noqa: E402

POINT_COLOR = "#2a78d6"
CAMERA_COLOR = "#eb6834"
GT_COLOR = "#2e9e44"
SEED_COLOR = "#8b2fc9"


def _frustum_lines(R, t, size):
    """Line segments of a small camera pyramid in world coordinates."""
    center = camera_center(R, t)
    corners_cam = np.array([[-1, -0.75, 1.5], [1, -0.75, 1.5], [1, 0.75, 1.5], [-1, 0.75, 1.5]])
    corners = (corners_cam * size) @ R + center  # R^T applied to row vectors
    lines = [(center, c) for c in corners]
    lines += [(corners[k], corners[(k + 1) % 4]) for k in range(4)]
    return lines


def _clip_points(points, percentile=98):
    """Drop far outliers so the plot is not squashed by a few distant points."""
    if len(points) < 10:
        return points
    center = np.median(points, axis=0)
    distance = np.linalg.norm(points - center, axis=1)
    return points[distance <= np.percentile(distance, percentile)]


def plot_reconstruction(camera_poses, points3d, path, gt_centers=None, seed_pair=None,
                        title="Reconstruction"):
    """3D view and top view of the points and cameras.

    gt_centers: optional dict image ID -> ground-truth centre already mapped into
    the reconstruction frame (or the reconstruction mapped into GT), drawn in green.
    """
    points = np.array(list(points3d.values())) if points3d else np.zeros((0, 3))
    points = _clip_points(points)
    ids = sorted(camera_poses)
    centers = np.array([camera_center(*camera_poses[i]) for i in ids])
    extent = np.linalg.norm(np.ptp(centers, axis=0)) if len(centers) > 1 else 0.0
    if extent == 0.0 and len(points):
        extent = np.linalg.norm(np.ptp(points, axis=0))
    size = 0.03 * max(extent, 1e-6)

    fig = plt.figure(figsize=(14, 6.5))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax_top = fig.add_subplot(1, 2, 2)

    if len(points):
        ax3d.scatter(points[:, 0], points[:, 1], points[:, 2], s=0.3, c=POINT_COLOR, alpha=0.5)
        ax_top.scatter(points[:, 0], points[:, 2], s=0.3, c=POINT_COLOR, alpha=0.4,
                       label=f"{len(points3d)} points")
    for i in ids:
        color = SEED_COLOR if seed_pair and i in seed_pair else CAMERA_COLOR
        for a, b in _frustum_lines(*camera_poses[i], size):
            ax3d.plot(*zip(a, b), color=color, linewidth=0.8)
            ax_top.plot([a[0], b[0]], [a[2], b[2]], color=color, linewidth=0.8)
    ax3d.plot(centers[:, 0], centers[:, 1], centers[:, 2], color=CAMERA_COLOR, linewidth=0.6)
    ax_top.plot(centers[:, 0], centers[:, 2], "o", color=CAMERA_COLOR, markersize=3,
                label=f"{len(ids)} estimated cameras")
    for k, i in enumerate(ids):
        ax_top.annotate(str(i), centers[k, [0, 2]], fontsize=6, color=CAMERA_COLOR)

    if gt_centers:
        gt = np.array([gt_centers[i] for i in ids if i in gt_centers])
        ax3d.scatter(gt[:, 0], gt[:, 1], gt[:, 2], c=GT_COLOR, marker="x", s=20)
        ax_top.plot(gt[:, 0], gt[:, 2], "x", color=GT_COLOR, markersize=5,
                    label="ground-truth cameras (Sim(3) aligned)")

    ax3d.set_title(f"{title}: 3D view")
    ax3d.set_xlabel("x")
    ax3d.set_ylabel("y")
    ax3d.set_zlabel("z")
    ax3d.view_init(elev=-60, azim=-90)  # camera y points down
    ax_top.set_title(f"{title}: top view (x-z)")
    ax_top.set_xlabel("x")
    ax_top.set_ylabel("z")
    ax_top.set_aspect("equal", adjustable="datalim")
    ax_top.legend(loc="best", fontsize=8)
    fig.tight_layout()
    _save(fig, path)


def plot_growth(logs, path):
    """Registered cameras and 3D points after each step."""
    steps = logs["steps"]
    x = [s["step"] for s in steps]
    fig, ax_cams = plt.subplots(figsize=(8, 4.5))
    ax_cams.plot(x, [s["n_registered"] for s in steps], "o-", color=CAMERA_COLOR, markersize=3)
    ax_cams.set_xlabel("step (0 = seed)")
    ax_cams.set_ylabel("registered cameras", color=CAMERA_COLOR)
    ax_points = ax_cams.twinx()
    ax_points.plot(x, [s["n_points"] for s in steps], "s-", color=POINT_COLOR, markersize=3)
    ax_points.set_ylabel("3D points", color=POINT_COLOR)
    ax_cams.set_title("Growth of the reconstruction")
    ax_cams.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, path)


def plot_reprojection_hist(errors, path, threshold=None):
    errors = np.asarray(errors)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(errors, bins=80, color=POINT_COLOR)
    if threshold is not None:
        ax.axvline(threshold, color="k", linestyle="--", linewidth=1,
                   label=f"threshold {threshold:g} px")
        ax.legend()
    ax.set_xlabel("reprojection error (px)")
    ax.set_ylabel("observations")
    if len(errors):
        ax.set_title(f"Final reprojection error: mean {errors.mean():.3f}, "
                     f"median {np.median(errors):.3f} px, n={len(errors)}")
    fig.tight_layout()
    _save(fig, path)


def plot_pnp_stats(logs, path):
    """PnP correspondences, inliers and inlier ratio of each registered image."""
    steps = logs["steps"][1:]
    if not steps:
        return
    labels = [str(s["image"]) for s in steps]
    x = np.arange(len(steps))
    fig, (ax_count, ax_ratio) = plt.subplots(2, 1, figsize=(max(8, 0.3 * len(steps)), 6),
                                             sharex=True)
    ax_count.bar(x - 0.2, [s["n_correspondences"] for s in steps], 0.4, label="2D-3D matches",
                 color="#9db9e0")
    ax_count.bar(x + 0.2, [s["n_inliers"] for s in steps], 0.4, label="PnP inliers",
                 color=POINT_COLOR)
    ax_count.set_ylabel("count")
    ax_count.legend(fontsize=8)
    ax_count.set_title("PnP registration of each image (in registration order)")
    ax_ratio.plot(x, [s["inlier_ratio"] for s in steps], "o-", color=CAMERA_COLOR)
    ax_ratio.set_ylim(0, 1.05)
    ax_ratio.set_ylabel("inlier ratio")
    ax_ratio.set_xticks(x)
    ax_ratio.set_xticklabels(labels, fontsize=7)
    ax_ratio.set_xlabel("image ID")
    fig.tight_layout()
    _save(fig, path)


def plot_camera_errors(evaluation, path):
    """Per-camera position and rotation error against the ground truth."""
    per_camera = evaluation["per_camera"]
    ids = sorted(per_camera)
    x = np.arange(len(ids))
    fig, (ax_pos, ax_rot) = plt.subplots(2, 1, figsize=(max(8, 0.3 * len(ids)), 6), sharex=True)
    ax_pos.bar(x, [per_camera[i]["position_error"] for i in ids], color=CAMERA_COLOR)
    ax_pos.set_ylabel("position error (m)")
    ax_pos.set_title("Camera error after Sim(3) alignment to ground truth")
    ax_rot.bar(x, [per_camera[i]["rotation_error_deg"] for i in ids], color=POINT_COLOR)
    ax_rot.set_ylabel("rotation error (deg)")
    ax_rot.set_xticks(x)
    ax_rot.set_xticklabels([str(i) for i in ids], fontsize=7)
    ax_rot.set_xlabel("image ID")
    fig.tight_layout()
    _save(fig, path)


def plot_scan_distances(distances, path):
    distances = np.asarray(distances)
    fig, ax = plt.subplots(figsize=(7, 4))
    clipped = distances[distances <= np.percentile(distances, 99)]
    ax.hist(clipped, bins=80, color=POINT_COLOR)
    ax.set_xlabel("distance to laser scan (m)")
    ax.set_ylabel("points")
    ax.set_title(f"Point accuracy: median {np.median(distances):.4f} m, "
                 f"{100 * np.mean(distances <= 0.05):.0f}% within 5 cm")
    fig.tight_layout()
    _save(fig, path)


def save_ply(points3d, path, colors=None):
    """Write an ASCII PLY (opens in MeshLab / Open3D). colors: track ID -> RGB 0..255."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    track_ids = list(points3d)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(track_ids)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if colors is not None:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for tid in track_ids:
            x, y, z = points3d[tid]
            if colors is not None:
                r, g, b = colors.get(tid, (128, 128, 128))
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")
            else:
                f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")


_VIEWER_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
  html, body { margin: 0; height: 100%; background: #0d1117; color: #e6e9ee; font: 13px Arial, sans-serif; overflow: hidden; }
  #scene { display: block; width: 100%; height: 100%; }
  #info { position: fixed; top: 12px; left: 12px; background: rgba(20,25,33,.85); border: 1px solid #2a3340;
          border-radius: 8px; padding: 10px 12px; line-height: 1.5; max-width: 320px; }
  #info b { font-size: 15px; }
  .k { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; }
</style></head>
<body>
<canvas id="scene"></canvas>
<div id="info"><b>__TITLE__</b><br>__NPTS__ points, __NCAMS__ cameras<br>
<span class="k" style="background:#ff8a3d"></span>cameras
<span class="k" style="background:#4fa3ff;margin-left:8px"></span>seed pair<br>
Drag to orbit, scroll to zoom, right-drag to pan.<br>Units: seed baseline (scale unknown).</div>
<script type="application/json" id="data">__DATA__</script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const canvas = document.getElementById('scene');
const renderer = new THREE.WebGLRenderer({canvas, antialias: true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setClearColor(0x0d1117);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 1000);
camera.up.set(0, -1, 0);  // world frame = first seed camera: x right, y down, z forward
const controls = new THREE.OrbitControls(camera, canvas);
controls.enableDamping = true;
const g = new THREE.BufferGeometry();
g.setAttribute('position', new THREE.Float32BufferAttribute(D.points, 3));
g.setAttribute('color', new THREE.Float32BufferAttribute(D.colors, 3));
scene.add(new THREE.Points(g, new THREE.PointsMaterial({size: D.point_size, vertexColors: true})));
for (const c of D.cameras) {
  const geo = new THREE.BufferGeometry().setFromPoints(c.lines.map(p => new THREE.Vector3(p[0], p[1], p[2])));
  scene.add(new THREE.LineSegments(geo, new THREE.LineBasicMaterial({color: c.seed ? 0x4fa3ff : 0xff8a3d})));
}
const t = new THREE.Vector3(...D.center);
camera.position.set(t.x, t.y - D.radius * 0.8, t.z - D.radius * 1.6);
controls.target.copy(t);
function resize() { renderer.setSize(innerWidth, innerHeight, false); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); }
addEventListener('resize', resize); resize();
(function loop() { controls.update(); renderer.render(scene, camera); requestAnimationFrame(loop); })();
</script></body></html>
"""


def save_3d_viewer(camera_poses, points3d, path, colors=None, seed_pair=None, title="Reconstruction"):
    """Write an interactive 3D page (three.js) of the points and cameras; open it in a browser.

    colors: track ID -> RGB 0..255. Coordinates stay in the reconstruction's own frame and
    scale (the first seed camera's frame, seed baseline = 1). Far outliers are dropped.
    """
    import json

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    track_ids = list(points3d)
    points = np.array([points3d[tid] for tid in track_ids], dtype=float).reshape(-1, 3)
    rgb = np.array([colors.get(tid, (180, 180, 180)) if colors else (180, 180, 180)
                    for tid in track_ids], dtype=float).reshape(-1, 3) / 255.0
    center = np.median(points, axis=0) if len(points) else np.zeros(3)
    if len(points) >= 10:
        distance = np.linalg.norm(points - center, axis=1)
        keep = distance <= np.percentile(distance, 99)
        points, rgb = points[keep], rgb[keep]
    radius = float(np.percentile(np.linalg.norm(points - center, axis=1), 90)) if len(points) else 1.0
    size = max(radius * 0.02, 1e-3)
    seed = set(seed_pair or ())
    cameras = []
    for image_id, (R, t) in camera_poses.items():
        lines = [p for segment in _frustum_lines(R, t, size * 1.5) for p in segment]
        cameras.append({"seed": image_id in seed, "lines": np.round(lines, 5).tolist()})
    data = {"points": np.round(points, 5).ravel().tolist(), "colors": np.round(rgb, 3).ravel().tolist(),
            "cameras": cameras, "center": center.tolist(), "radius": radius, "point_size": size * 0.15}
    html = (_VIEWER_HTML.replace("__TITLE__", title)
            .replace("__NPTS__", f"{len(points):,}").replace("__NCAMS__", str(len(camera_poses)))
            .replace("__DATA__", json.dumps(data)))
    with open(path, "w") as f:
        f.write(html)


def _save(fig, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
