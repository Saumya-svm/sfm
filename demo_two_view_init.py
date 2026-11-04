"""Run two-view initialization on a synthetic scene and save a figure.

Usage: python3 demo_two_view_init.py [output.png]
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from synthetic_data import make_scene
from two_view_init import format_report, initialize_seed

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
MUTED = "#52514e"
POINT_COLOR = "#2a78d6"
CAMERA_COLOR = "#eb6834"


def plot_initial_reconstruction(camera_poses, points3d, diagnostics, path):
    """Save top and side views of the seed, plus its reprojection errors."""
    points = np.array(list(points3d.values()))
    centers = {i: -R.T @ t for i, (R, t) in camera_poses.items()}
    center_array = np.array(list(centers.values()))

    plt.rcParams.update(
        {
            "axes.edgecolor": MUTED,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.size": 10,
        }
    )
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.6), facecolor=SURFACE)
    views = [
        (axes[0], 0, 2, "Top view", "X", "Z (depth)"),
        (axes[1], 2, 1, "Side view", "Z (depth)", "Y (points down)"),
    ]
    for axis, u, v, title, x_label, y_label in views:
        axis.scatter(points[:, u], points[:, v], s=9, color=POINT_COLOR, label="3D points")
        axis.scatter(
            center_array[:, u],
            center_array[:, v],
            s=70,
            marker="^",
            color=CAMERA_COLOR,
            edgecolors=SURFACE,
            linewidths=1.5,
            label="Cameras",
        )
        # Alternate above and below, as cameras can coincide in a projection.
        for index, (image_id, center) in enumerate(centers.items()):
            axis.annotate(
                f"image {image_id}",
                (center[u], center[v]),
                xytext=(0, 10 if index % 2 == 0 else -18),
                textcoords="offset points",
                ha="center",
                color=TEXT,
            )
        axis.set(title=title, xlabel=x_label, ylabel=y_label, facecolor=SURFACE)
        axis.set_aspect("equal", adjustable="datalim")
        axis.margins(0.15)
    axes[1].invert_yaxis()

    histogram = axes[2]
    histogram.hist(
        diagnostics["reprojection_errors_px"], bins=30, color=POINT_COLOR, edgecolor=SURFACE
    )
    histogram.set(
        title="Reprojection error, both views",
        xlabel="Error (px)",
        ylabel="Observations",
        facecolor=SURFACE,
    )
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)

    figure.suptitle(
        f"Seed pair {diagnostics['seed_pair']}: {diagnostics['n_points']} points "
        "(scale is relative to the seed baseline)",
        color=TEXT,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, frameon=False, labelcolor=MUTED, ncol=2, loc="lower left"
    )
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(figure)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "two_view_init_demo.png"
    scene = make_scene(noise_px=0.5, outlier_fraction=0.2)
    camera_poses, points3d, _, diagnostics = initialize_seed(
        scene.K, scene.keypoints, scene.matches, scene.tracks
    )
    print(format_report(diagnostics))
    plot_initial_reconstruction(camera_poses, points3d, diagnostics, path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
