"""Feature stage: images -> SIFT features -> verified matches -> multiview tracks.

Produces the handoff for the seed and incremental stages, using the conventions in
incremental_sfm_team_responsibilities.md:

    * Image IDs are 0..n-1 = position in the sorted list of image names.
    * keypoints[i][k] is keypoint k of image i, in undistorted pixels of the
      RESIZED image. Keypoint IDs are row numbers and are never reordered.
    * matches[(i, j)], i < j, rows are (keypoint_id_in_i, keypoint_id_in_j).
    * tracks[track_id] = {image_id: keypoint_id}, at most one keypoint per image.
    * Ground-truth poses are world-to-camera, X_cam = R @ X_world + t, and are
      saved in a SEPARATE file, for evaluation only.

Usage:
    python features.py SCENE_DIR [--scale 0.25] [--out DIR] [--no-figures]

SCENE_DIR holds dslr_calibration_undistorted/ and images/, e.g. ../data/eth3d/pipes.
Writes DIR/<scene>_scale<scale>.pkl, DIR/<scene>_scale<scale>_gt_EVAL_ONLY.pkl
and figures in DIR/figures/<scene>/.
"""

import argparse
import itertools
import os
import pickle
import time

import cv2
import numpy as np

N_FEATURES = 8000  # max SIFT keypoints per image
RATIO = 0.8  # Lowe's ratio-test threshold
RANSAC_THRESH_PX = 1.0  # epipolar inlier threshold, in resized pixels
MIN_INLIERS = 30  # a pair with fewer verified matches is dropped

# Shift added to every SIFT keypoint. In theory COLMAP's K puts pixel centres at +0.5
# while OpenCV puts them at 0, which suggests 0.5 (the seed stage's temporary stand-in uses
# 0.5). Measured against the ETH3D ground truth, though, 0.0 together with K scaled by
# exactly `scale` gives the smallest epipolar error (inlier median: courtyard 0.101 px
# vs 0.119 px, pipes 0.180 px vs 0.200 px), so we use 0.0. The difference is tiny; what
# matters is that the later stages use keypoints as given and don't add their own offset.
PIXEL_CENTER_OFFSET = 0.0


# --------------------------------------------------------------------------------------
# Step 1: read the calibration files
# --------------------------------------------------------------------------------------
def quaternion_to_rotation_matrix(qw, qx, qy, qz):
    """Convert a quaternion (w first, as in COLMAP) to a (3, 3) rotation matrix."""
    q = np.array([qw, qx, qy, qz], dtype=float)
    qw, qx, qy, qz = q / np.linalg.norm(q)  # the file rounds values, so renormalise
    return np.array([
        [1 - 2*qy**2 - 2*qz**2, 2*qx*qy - 2*qz*qw, 2*qx*qz + 2*qy*qw],
        [2*qx*qy + 2*qz*qw, 1 - 2*qx**2 - 2*qz**2, 2*qy*qz - 2*qx*qw],
        [2*qx*qz - 2*qy*qw, 2*qy*qz + 2*qx*qw, 1 - 2*qx**2 - 2*qy**2],
    ])


def read_images_data(path):
    """Parse COLMAP images.txt.

    Returns
    -------
    image_names : list of str, the filenames sorted. Position in this list = our image_id.
    images      : dict filename (str) -> dict with keys
                  "camera_id" (int), "colmap_id" (int), "R" (3, 3), "t" (3,), "points2D" (N, 3)
    "colmap_id" is COLMAP's IMAGE_ID (starts at 1). It is NOT our image_id.
    """
    with open(path, "r") as f:
        # Remove only comment lines. Empty lines are kept: an image with no points
        # has an empty points line, and dropping it would break the 2-line pattern.
        lines = [l for l in f.readlines() if not l.startswith("#")]
    images = {}
    for i in range(0, len(lines), 2):
        line = lines[i].strip()
        if not line:
            continue
        elems = line.split()
        qw, qx, qy, qz = map(float, elems[1:5])
        tx, ty, tz = map(float, elems[5:8])
        name = elems[9]
        point_line = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if point_line:
            points2D = np.array(point_line.split(), dtype=float).reshape(-1, 3)
        else:
            points2D = np.zeros((0, 3))
        images[name] = {
            "camera_id": int(elems[8]),
            "colmap_id": int(elems[0]),
            "R": quaternion_to_rotation_matrix(qw, qx, qy, qz),
            "t": np.array([tx, ty, tz]),
            "points2D": points2D,
        }
    image_names = sorted(images)  # zero-padded names, so a string sort is the right order
    return image_names, images


def make_camera_matrix(params):
    """Create a camera intrinsic matrix from fx, fy, cx, cy."""
    fx, fy, cx, cy = params
    return np.array([[fx, 0, cx],
                     [0, fy, cy],
                     [0, 0, 1]], dtype=float)


def read_cameras(path):
    """Parse COLMAP cameras.txt.

    Returns
    -------
    cameras : dict camera_id (int) -> dict with keys
              "model" (str), "width" (int), "height" (int), "params" (4 floats), "K" (3, 3)
    """
    cameras = {}
    with open(path, "r") as f:
        lines = f.readlines()
    for line in lines:
        if line.startswith("#") or not line.strip():
            continue
        elems = line.split()
        camera_id, model = int(elems[0]), elems[1]
        assert model == "PINHOLE", f"camera {camera_id}: expected PINHOLE, got {model}"
        params = list(map(float, elems[4:]))
        cameras[camera_id] = {"model": model, "width": int(elems[2]), "height": int(elems[3]),
                              "params": params, "K": make_camera_matrix(params)}
    return cameras


# --------------------------------------------------------------------------------------
# Step 1 (cont.): load, shrink and give every image its ID
# --------------------------------------------------------------------------------------
def load_and_shrink_images(scene_dir, scale):
    """Returns images, K, image_names, gt_poses, all keyed by image_id 0..n-1."""
    calib = os.path.join(scene_dir, "dslr_calibration_undistorted")
    cams = read_cameras(os.path.join(calib, "cameras.txt"))
    image_names, gt = read_images_data(os.path.join(calib, "images.txt"))

    images, K, gt_poses = {}, {}, {}
    for i, name in enumerate(image_names):
        cam = cams[gt[name]["camera_id"]]
        img = cv2.imread(os.path.join(scene_dir, "images", name))
        assert img is not None, f"could not read {name}"
        assert (img.shape[1], img.shape[0]) == (cam["width"], cam["height"]), \
            f"{name}: image size != calibration size"

        small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        # fx, fy, cx, cy all scale with the image; the last row stays [0, 0, 1].
        # cv2.resize maps coordinates by exactly `scale` even when the output size is
        # rounded (4141 * 0.25 -> 1035), so scale K by `scale`, not by the size ratio.
        K_i = cam["K"].copy()
        K_i[:2] *= scale

        images[i] = small
        K[i] = K_i
        gt_poses[i] = (gt[name]["R"], gt[name]["t"])
    return images, K, image_names, gt_poses


# --------------------------------------------------------------------------------------
# Step 2: SIFT
# --------------------------------------------------------------------------------------
def extract_features(img_bgr, n_features):
    """SIFT on one image.

    Returns
    -------
    kp_xy : (N, 2) float32 pixel coordinates (x, y), plus PIXEL_CENTER_OFFSET
    desc  : (N, 128) float32 descriptors; desc[k] belongs to kp_xy[k]
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=n_features)
    kps, desc = sift.detectAndCompute(gray, None)
    if desc is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    kp_xy = np.array([kp.pt for kp in kps], dtype=np.float32) + PIXEL_CENTER_OFFSET
    return kp_xy, desc.astype(np.float32)


# --------------------------------------------------------------------------------------
# Step 3: ratio test + mutual check
# --------------------------------------------------------------------------------------
BF = cv2.BFMatcher(cv2.NORM_L2)


def match_ratio(desc_i, desc_j, ratio, mutual=True):
    """Putative matches: (M, 2) int64, m[k] = [keypoint_id_in_i, keypoint_id_in_j]."""
    if len(desc_i) < 2 or len(desc_j) < 2:
        return np.zeros((0, 2), np.int64)
    knn = BF.knnMatch(desc_i, desc_j, k=2)
    pairs = [(best.queryIdx, best.trainIdx)
             for best, second in (p for p in knn if len(p) == 2)
             if best.distance < ratio * second.distance]  # multiply: no 0/0 when second == 0
    m = np.array(pairs, dtype=np.int64).reshape(-1, 2)

    if mutual and len(m):
        best_i_for_j = np.full(len(desc_j), -1, dtype=np.int64)
        for d in BF.match(desc_j, desc_i):
            best_i_for_j[d.queryIdx] = d.trainIdx
        m = m[best_i_for_j[m[:, 1]] == m[:, 0]]
    return m


# --------------------------------------------------------------------------------------
# Step 4: RANSAC on the essential matrix
# --------------------------------------------------------------------------------------
def to_normalized(pts, K_):
    """(N, 2) pixel coords -> (N, 2) normalised coords K^-1 [u, v, 1]^T."""
    ph = np.hstack([pts, np.ones((len(pts), 1))]) @ np.linalg.inv(K_).T
    return ph[:, :2] / ph[:, 2:3]


def verify_pair(kp_i, kp_j, m, K_i, K_j, thresh_px):
    """Inlier mask (M,) bool of the putative matches m."""
    inlier = np.zeros(len(m), bool)
    if len(m) < 8:
        return inlier
    xi = to_normalized(kp_i[m[:, 0]].astype(np.float64), K_i)
    xj = to_normalized(kp_j[m[:, 1]].astype(np.float64), K_j)
    f = (K_i[0, 0] + K_i[1, 1] + K_j[0, 0] + K_j[1, 1]) / 4  # pixel threshold -> normalised
    E, mask = cv2.findEssentialMat(xi, xj, cameraMatrix=np.eye(3), method=cv2.RANSAC,
                                   prob=0.999, threshold=thresh_px / f)
    if E is None or mask is None:
        return inlier
    return mask.ravel().astype(bool)


# --------------------------------------------------------------------------------------
# Step 5: all pairs
# --------------------------------------------------------------------------------------
def match_all_pairs(keypoints, descriptors, K, ratio, thresh_px, min_inliers):
    """Returns
    matches  : {(i, j): (M, 2)} verified inliers, only pairs with >= min_inliers
    putative : {(i, j): (M', 2)} ratio + mutual matches for ALL pairs
    stats    : {(i, j): {'putative': int, 'inliers': int}} for ALL pairs
    """
    matches, putative, stats = {}, {}, {}
    pairs = list(itertools.combinations(range(len(keypoints)), 2))
    t0 = time.time()
    for n, (i, j) in enumerate(pairs):
        cand = match_ratio(descriptors[i], descriptors[j], ratio)
        inl = verify_pair(keypoints[i], keypoints[j], cand, K[i], K[j], thresh_px)
        putative[(i, j)] = cand
        stats[(i, j)] = {"putative": len(cand), "inliers": int(inl.sum())}
        if inl.sum() >= min_inliers:
            matches[(i, j)] = cand[inl]
        if (n + 1) % 20 == 0 or n + 1 == len(pairs):
            print(f"\r  {n + 1}/{len(pairs)} pairs, {time.time() - t0:.0f}s", end="", flush=True)
    print()
    return matches, putative, stats


# --------------------------------------------------------------------------------------
# Step 6: tracks
# --------------------------------------------------------------------------------------
class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        """Root of x. Adds x as its own root if new. Uses path compression."""
        if x not in self.parent:
            self.parent[x] = x
            return x
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_tracks(matches, min_len=2):
    """Returns
    tracks      : {track_id: {image_id: keypoint_id}}, track_id = 0..T-1
    n_conflicts : number of components discarded because an image appeared twice
    """
    uf = UnionFind()
    for (i, j), m in matches.items():
        for a, b in m:
            uf.union((int(i), int(a)), (int(j), int(b)))

    groups = {}
    for node in list(uf.parent):
        groups.setdefault(uf.find(node), []).append(node)

    tracks, n_conflicts = {}, 0
    for nodes in sorted(groups.values(), key=min):  # sorted -> same IDs every run
        imgs = [img for img, _ in nodes]
        if len(set(imgs)) != len(imgs):
            n_conflicts += 1
            continue
        if len(nodes) < min_len:
            continue
        tracks[len(tracks)] = dict(sorted(nodes))
    return tracks, n_conflicts


# --------------------------------------------------------------------------------------
# Step 7: grade the matches with the ground-truth poses (report only)
# --------------------------------------------------------------------------------------
def skew(v):
    """[v]_x such that skew(v) @ w == np.cross(v, w)."""
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])


def gt_fundamental(i, j, gt_poses, K):
    """Ground-truth F mapping pixel points of image i to epipolar lines in image j."""
    R_i, t_i = gt_poses[i]
    R_j, t_j = gt_poses[j]
    R_ij = R_j @ R_i.T
    t_ij = t_j - R_ij @ t_i
    E = skew(t_ij) @ R_ij
    return np.linalg.inv(K[j]).T @ E @ np.linalg.inv(K[i])


def epipolar_distance(F, pts_i, pts_j):
    """(N,) symmetric epipolar distance in pixels for (N, 2) point arrays."""
    xi = np.hstack([pts_i, np.ones((len(pts_i), 1))])
    xj = np.hstack([pts_j, np.ones((len(pts_j), 1))])
    l_j = xi @ F.T  # rows: F x_i   (epipolar lines in image j)
    l_i = xj @ F    # rows: F^T x_j (epipolar lines in image i)
    num = np.abs(np.sum(xj * l_j, axis=1))
    return 0.5 * (num / np.linalg.norm(l_j[:, :2], axis=1) + num / np.linalg.norm(l_i[:, :2], axis=1))


def check_epipolar_distance(gt_poses, K, pair):
    """Self-test: perfect synthetic correspondences must have distance ~0."""
    ti, tj = pair
    R_i, t_i = gt_poses[ti]
    rng = np.random.default_rng(0)
    Xc = np.c_[rng.uniform(-1, 1, (50, 2)), rng.uniform(2, 6, 50)]  # in front of camera ti
    Xw = (Xc - t_i) @ R_i

    def project(Xw, R, t, K_):
        x = (Xw @ R.T + t) @ K_.T
        return x[:, :2] / x[:, 2:3]

    d = epipolar_distance(gt_fundamental(ti, tj, gt_poses, K),
                          project(Xw, *gt_poses[ti], K[ti]), project(Xw, *gt_poses[tj], K[tj]))
    assert d.max() < 1e-4, f"perfect correspondences should give ~0 px, got {d.max():.3g}"


def evaluate_against_gt(keypoints, matches, putative, gt_poses, K):
    """Distance of every putative and verified match to its true epipolar line."""
    d_put, d_inl, pair_median = [], [], {}
    for (i, j), m in matches.items():
        F = gt_fundamental(i, j, gt_poses, K)
        p = putative[(i, j)]
        d_put.append(epipolar_distance(F, keypoints[i][p[:, 0]], keypoints[j][p[:, 1]]))
        d = epipolar_distance(F, keypoints[i][m[:, 0]], keypoints[j][m[:, 1]])
        d_inl.append(d)
        pair_median[(i, j)] = float(np.median(d))
    return np.concatenate(d_put), np.concatenate(d_inl), pair_median


# --------------------------------------------------------------------------------------
# Step 8: validate the handoff
# --------------------------------------------------------------------------------------
def validate_handoff(d):
    """Check the format shared with the later stages. Raises AssertionError if wrong."""
    for key in ["K", "keypoints", "matches", "tracks", "image_names", "scale"]:
        assert key in d, f"missing {key}"
    n = len(d["image_names"])
    assert sorted(d["K"]) == sorted(d["keypoints"]) == list(range(n)), "image IDs must be 0..n-1 everywhere"
    for i in range(n):
        assert d["K"][i].shape == (3, 3) and np.allclose(d["K"][i][2], [0, 0, 1])
        assert d["keypoints"][i].ndim == 2 and d["keypoints"][i].shape[1] == 2
    for (i, j), m in d["matches"].items():
        assert 0 <= i < j < n and m.ndim == 2 and m.shape[1] == 2
        assert m[:, 0].max() < len(d["keypoints"][i]) and m[:, 1].max() < len(d["keypoints"][j])
        assert len(np.unique(m[:, 0])) == len(m) and len(np.unique(m[:, 1])) == len(m), \
            f"pair {(i, j)}: a keypoint is matched twice"
    seen = set()
    for tid, tr in d["tracks"].items():
        assert len(tr) >= 2, f"track {tid} has < 2 observations"
        for img, kp in tr.items():
            assert 0 <= img < n and 0 <= kp < len(d["keypoints"][img])
            assert (img, kp) not in seen, f"observation {(img, kp)} in two tracks"
            seen.add((img, kp))
    return True


# --------------------------------------------------------------------------------------
# Report figures
# --------------------------------------------------------------------------------------
def save_figures(fig_dir, images, image_names, keypoints, matches, putative, stats, tracks,
                 d_put=None, d_inl=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(fig_dir, exist_ok=True)
    rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    n = len(images)

    def save(name):
        plt.savefig(os.path.join(fig_dir, name), dpi=150, bbox_inches="tight")
        plt.close()

    # 01: all images
    ncols = 7
    nrows = int(np.ceil(n / ncols))
    _, axes = plt.subplots(nrows, ncols, figsize=(2.4 * ncols, 1.8 * nrows))
    for ax in np.ravel(axes):
        ax.axis("off")
    for i, ax in zip(range(n), np.ravel(axes)):
        ax.imshow(rgb(images[i]))
        ax.set_title(f"{i}: {os.path.basename(image_names[i])}", fontsize=7)
    plt.tight_layout()
    save("01_images.png")

    # 02: keypoints
    counts = [len(keypoints[i]) for i in range(n)]
    _, axes = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": [1, 1.4]})
    axes[0].bar(range(n), counts)
    axes[0].set_xlabel("image id"); axes[0].set_ylabel("# SIFT keypoints"); axes[0].set_title("Keypoints per image")
    axes[1].imshow(rgb(images[0]))
    axes[1].scatter(keypoints[0][:, 0], keypoints[0][:, 1], s=1, c="yellow")
    axes[1].set_title(f"image 0: {len(keypoints[0])} keypoints"); axes[1].axis("off")
    save("02_keypoints.png")

    # 03/04: putative and RANSAC matches on the best pair
    if matches:
        i, j = max(matches, key=lambda k: len(matches[k]))
        p = putative[(i, j)]
        inl_set = {tuple(r) for r in matches[(i, j)].tolist()}
        mask = np.array([tuple(r) in inl_set for r in p.tolist()])
        for name, m_show, msk, title in [("03_putative_matches.png", p, None, "ratio + mutual"),
                                         ("04_ransac_matches.png", p, mask, "RANSAC: green = inlier, red = rejected")]:
            h = max(images[i].shape[0], images[j].shape[0])
            pad = lambda im: np.pad(im, ((0, h - im.shape[0]), (0, 0), (0, 0)))
            canvas = np.hstack([pad(rgb(images[i])), pad(rgb(images[j]))])
            off = images[i].shape[1]
            msk = np.ones(len(m_show), bool) if msk is None else msk
            idx = np.random.default_rng(0).permutation(len(m_show))[:150]
            plt.figure(figsize=(14, 5)); plt.imshow(canvas)
            for k in idx:
                (x1, y1), (x2, y2) = keypoints[i][m_show[k, 0]], keypoints[j][m_show[k, 1]]
                plt.plot([x1, x2 + off], [y1, y2], "-", lw=0.6, color="lime" if msk[k] else "red")
            plt.title(f"{title}, pair ({i},{j}): {len(m_show)} matches, {int(msk.sum())} green")
            plt.axis("off")
            save(name)

    # 05: match graph
    M = np.zeros((n, n), int)
    for (i, j), m in matches.items():
        M[i, j] = M[j, i] = len(m)
    put = np.array([s["putative"] for s in stats.values()])
    inl = np.array([s["inliers"] for s in stats.values()])
    verified = np.array([k in matches for k in stats])
    _, axes = plt.subplots(1, 3, figsize=(18, 5))
    im = axes[0].imshow(M, cmap="viridis")
    plt.colorbar(im, ax=axes[0], fraction=0.046)
    axes[0].set_title("Verified inlier matches per pair"); axes[0].set_xlabel("image j"); axes[0].set_ylabel("image i")
    put1, inl1 = np.maximum(put, 1), np.maximum(inl, 1)
    axes[1].scatter(put1[~verified], inl1[~verified], s=8, c="gray", label="rejected pair")
    axes[1].scatter(put1[verified], inl1[verified], s=8, c="tab:blue", label="verified pair")
    axes[1].axhline(MIN_INLIERS, color="r", ls="--", lw=1, label="MIN_INLIERS")
    axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].legend()
    axes[1].set_xlabel("putative (ratio + mutual)"); axes[1].set_ylabel("RANSAC inliers"); axes[1].set_title("Filtering per pair")
    axes[2].hist(inl[put > 0] / put[put > 0], bins=30)
    axes[2].set_xlabel("inlier ratio"); axes[2].set_ylabel("# pairs"); axes[2].set_title("RANSAC inlier ratio")
    plt.tight_layout()
    save("05_match_graph.png")

    # 06: tracks
    if tracks:
        lengths = np.array([len(t) for t in tracks.values()])
        obs = np.zeros(n, int)
        for tr in tracks.values():
            for img in tr:
                obs[img] += 1
        _, axes = plt.subplots(1, 2, figsize=(14, 4))
        axes[0].hist(lengths, bins=np.arange(2, lengths.max() + 2) - 0.5)
        axes[0].set_yscale("log"); axes[0].set_xlabel("track length (# images)"); axes[0].set_ylabel("# tracks")
        axes[0].set_title("Track-length histogram")
        axes[1].bar(range(n), obs)
        axes[1].set_xlabel("image id"); axes[1].set_ylabel("# track observations"); axes[1].set_title("Track observations per image")
        plt.tight_layout()
        save("06_tracks.png")

        longest = max(tracks, key=lambda t: len(tracks[t]))
        items = list(tracks[longest].items())[:8]
        _, axes = plt.subplots(1, len(items), figsize=(2 * len(items), 2.4))
        half = 40
        for ax, (img, kp) in zip(np.atleast_1d(axes), items):
            x, y = np.round(keypoints[img][kp] - PIXEL_CENTER_OFFSET).astype(int)
            patch = images[img][max(y - half, 0):y + half, max(x - half, 0):x + half]
            ax.imshow(rgb(patch))
            ax.plot(x - max(x - half, 0), y - max(y - half, 0), "r+", ms=12)
            ax.set_title(f"img {img}\nkp {kp}", fontsize=8); ax.axis("off")
        save("06_longest_track.png")

    # 07: ground-truth epipolar distances
    if d_put is not None:
        bins = np.logspace(-3, 3, 60)
        plt.figure(figsize=(9, 4))
        plt.hist(d_put, bins=bins, alpha=0.6, label="putative (ratio + mutual)")
        plt.hist(d_inl, bins=bins, alpha=0.6, label="RANSAC inliers")
        plt.axvline(RANSAC_THRESH_PX, color="r", ls="--", lw=1, label="RANSAC threshold")
        plt.xscale("log"); plt.xlabel("distance to ground-truth epipolar line [px, resized]"); plt.ylabel("# matches")
        plt.legend(); plt.title("Matches vs ground-truth epipolar geometry")
        save("07_gt_epipolar.png")


# --------------------------------------------------------------------------------------
# The whole job
# --------------------------------------------------------------------------------------
def run_feature_stage(scene_dir, scale=0.25, out_dir="features_output", figures=True):
    """Run Steps 1-8 on one scene, save the handoff, and return it with a summary."""
    scene = os.path.basename(os.path.normpath(scene_dir))
    t_start = time.time()

    print(f"[1] Loading {scene} at scale {scale}")
    images, K, image_names, gt_poses = load_and_shrink_images(scene_dir, scale)
    n = len(images)
    print(f"    {n} images of {images[0].shape[1]}x{images[0].shape[0]}, K[0][0,0] = {K[0][0, 0]:.1f}")

    print("[2] SIFT")
    keypoints, descriptors = {}, {}
    for i in range(n):
        keypoints[i], descriptors[i] = extract_features(images[i], N_FEATURES)
    print(f"    keypoints per image: min {min(map(len, keypoints.values()))}, "
          f"max {max(map(len, keypoints.values()))}")

    print("[3-5] Matching all pairs (ratio + mutual, then RANSAC)")
    matches, putative, stats = match_all_pairs(keypoints, descriptors, K, RATIO, RANSAC_THRESH_PX, MIN_INLIERS)
    print(f"    {len(matches)} / {len(stats)} pairs verified")
    unconnected = sorted(set(range(n)) - {k for pair in matches for k in pair})
    if unconnected:
        print(f"    WARNING: images with no verified pair: {unconnected}")

    print("[6] Tracks")
    tracks, n_conflicts = build_tracks(matches)
    lengths = np.array([len(t) for t in tracks.values()]) if tracks else np.zeros(1)
    print(f"    {len(tracks):,} tracks, {n_conflicts:,} conflicting components discarded, "
          f"mean length {lengths.mean():.2f}, max {lengths.max()}")

    print("[7] Ground-truth check")
    d_put = d_inl = None
    bad_pairs = {}
    if matches:
        check_epipolar_distance(gt_poses, K, next(iter(matches)))
        d_put, d_inl, pair_median = evaluate_against_gt(keypoints, matches, putative, gt_poses, K)
        bad_pairs = {k: round(v, 1) for k, v in pair_median.items() if v > 2}
        print(f"    inliers: median {np.median(d_inl):.3f} px, <1 px {np.mean(d_inl < 1):.1%}; "
              f"pairs with median > 2 px: {len(bad_pairs)}")

    print("[8] Saving and validating the handoff")
    handoff = {
        "K": K, "keypoints": keypoints, "matches": matches, "tracks": tracks, "image_names": image_names,
        "scene": scene, "scale": scale,
        "params": dict(n_features=N_FEATURES, ratio=RATIO, ransac_thresh_px=RANSAC_THRESH_PX,
                       min_inliers=MIN_INLIERS, pixel_center_offset=PIXEL_CENTER_OFFSET),
        "convention": "keypoints in resized undistorted pixels (OpenCV SIFT positions, no offset), K scaled by `scale`; "
                      "poses (gt only) world-to-camera X_cam = R X_world + t",
    }
    os.makedirs(out_dir, exist_ok=True)
    handoff_path = os.path.join(out_dir, f"{scene}_scale{scale}.pkl")
    gt_path = os.path.join(out_dir, f"{scene}_scale{scale}_gt_EVAL_ONLY.pkl")
    with open(handoff_path, "wb") as f:
        pickle.dump(handoff, f)
    with open(gt_path, "wb") as f:
        pickle.dump({"gt_poses": gt_poses, "K": K, "image_names": image_names}, f)
    with open(handoff_path, "rb") as f:
        validate_handoff(pickle.load(f))
    print(f"    saved and validated {handoff_path}")
    print(f"    ground truth (evaluation only): {gt_path}")

    if figures:
        fig_dir = os.path.join(out_dir, "figures", scene)
        save_figures(fig_dir, images, image_names, keypoints, matches, putative, stats, tracks, d_put, d_inl)
        print(f"    figures in {fig_dir}")

    put = np.array([s["putative"] for s in stats.values()])
    summary = {
        "scene": scene, "images": n, "resized size": images[0].shape[1::-1],
        "keypoints / image (mean)": int(np.mean([len(k) for k in keypoints.values()])),
        "pairs total": len(stats), "pairs verified": len(matches),
        "putative matches (all pairs)": int(put.sum()),
        "verified matches": int(sum(len(m) for m in matches.values())),
        "tracks": len(tracks), "conflicts discarded": n_conflicts,
        "mean / max track length": (round(float(lengths.mean()), 2), int(lengths.max())),
        "tracks with >= 3 views": int((lengths >= 3).sum()),
    }
    if d_inl is not None:
        summary["GT epipolar median, inliers [px]"] = round(float(np.median(d_inl)), 3)
        summary["GT epipolar < 1 px, inliers"] = f"{np.mean(d_inl < 1):.1%}"
        summary["pairs with GT median > 2 px"] = bad_pairs
    summary["total time [s]"] = round(time.time() - t_start)
    print("\nSummary")
    for k, v in summary.items():
        print(f"  {k:36s} {v}")
    return handoff, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene_dir")
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--out", default="features_output")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    run_feature_stage(args.scene_dir, args.scale, args.out, figures=not args.no_figures)


if __name__ == "__main__":
    main()
