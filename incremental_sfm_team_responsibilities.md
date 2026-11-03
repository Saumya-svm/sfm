# Incremental SfM Project — Team Responsibilities and Handoffs

**Goal:** Reconstruct a scene's camera poses and sparse 3D structure from approximately 30–100 calibrated images using an incremental Structure-from-Motion (SfM) pipeline.

**Mid-evaluation scope:** Complete and integrate the core pipeline (features and tracks → two-view initialization → incremental reconstruction). Bundle adjustment and more comprehensive experiments can follow afterward.

## Overall Pipeline

```text
Input images + camera intrinsics
              |
              v
PERSON A — Dataset, features, matching, multiview tracks
              |
              | Provides: K, keypoints, pairwise matches, tracks
              v
PERSON B — Two-view initialization
              |
              | Provides: seed pair, two camera poses,
              |           initial 3D points keyed by track ID
              v
PERSON C — Incremental multiview reconstruction
              |
              | Also uses Person A's K, keypoints, and tracks
              v
Final output: Registered camera poses + sparse 3D point cloud
```

**Important:** Persons B and C can independently develop and test their functions using synthetic inputs before the preceding person's real-data output is ready.

---

## Person A — Dataset Preparation, Feature Matching, and Tracks

### Main question

**Which keypoints in different images represent the same physical 3D point?**

### What Person A receives

- A scene from **ETH3D** (initial target: around 30 images).
- Camera calibration / intrinsics supplied with the data.

### What Person A does — and why

| Task | Why it is necessary |
|---|---|
| 1. Load the selected images and camera intrinsics. | Calibrated cameras are required for geometric reconstruction. If images are resized, the intrinsics must be scaled accordingly. |
| 2. Extract SIFT keypoints and descriptors in each image. | Find repeatable visual locations across views. |
| 3. Perform pairwise feature matching. | Establish candidate observations of the same 3D scene points. |
| 4. Filter mismatches using Lowe's ratio test and epipolar-geometry RANSAC. | Incorrect correspondences can corrupt pose estimation and triangulation. |
| 5. Merge consistent pairwise matches into multiview feature tracks. | Identify observations of one physical scene point across more than two images. |

**Example:** If a building corner is detected as keypoint 125 in image 0, keypoint 87 in image 1, and keypoint 93 in image 2, these observations should be linked as one track.

Person A **does not recover 3D points or camera extrinsics**. Their responsibility is to establish reliable 2D correspondences.

### Output / handoff to Person B (also needed by Person C)

```python
# Intrinsics for each image (or shared K if calibration is identical)
K[image_id]                    # np.ndarray, shape (3, 3)

# Original 2D keypoint locations in undistorted pixel coordinates
keypoints[image_id]            # np.ndarray, shape (N, 2)

# Geometrically verified matches, stored as keypoint-ID pairs
matches[(image_i, image_j)]    # np.ndarray, shape (M, 2)

# Multiview observations of the same physical feature
tracks[track_id] = {
    image_id: keypoint_id,
    # ...
}
```

Example:

```python
tracks[42] = {0: 125, 1: 87, 2: 93, 5: 211}
```

This means track 42 has observations in images 0, 1, 2, and 5. Each track should have **at most one keypoint per image**; conflicting correspondences must be resolved or discarded.

### Completion criterion

- Images and calibrated intrinsics loaded correctly.
- Verified matching across selected image pairs.
- Consistent multiview tracks.
- Match counts/inlier ratios and a few visualizations for debugging and the report.

---

## Person B — Two-View Initialization and Initial 3D Reconstruction

### Main question

**Given corresponding features in two calibrated images, where are the two cameras relative to one another, and which 3D points can be reconstructed?**

### What Person B receives from Person A

- `K`: camera intrinsic matrices.
- `keypoints`: SIFT keypoint positions indexed by image ID and keypoint ID.
- `matches`: geometrically verified pairwise matches.
- `tracks`: multiview track IDs mapping each observation to a physical feature.

### What Person B does — and why

| Task | Why it is necessary |
|---|---|
| 1. Choose a suitable seed pair with enough reliable matches and camera baseline. | Good parallax makes initial triangulation well conditioned. |
| 2. Estimate the essential matrix with RANSAC. | Recover calibrated two-view epipolar geometry while rejecting outliers. |
| 3. Recover the relative rotation `R` and translation direction `t`. | Establish the first two camera poses. |
| 4. Triangulate corresponding features. | Obtain the initial sparse 3D point cloud. |
| 5. Filter 3D points by positive depth (cheirality), reprojection error, and triangulation angle. | Discard inconsistent or poorly constrained estimates. |
| 6. Store each accepted 3D point under Person A's **track ID**. | Enable Person C to match new 2D observations to existing 3D points. |

**Important geometric limitation:** Monocular two-view SfM recovers geometry **up to an unknown global scale**. Initialize the first camera as the world reference (`R = I`, `t = 0`) and normalize the relative translation length to 1. These are **estimated**, not exact, 3D points.

### Output / handoff to Person C

```python
seed_pair = (0, 4)

# World-to-camera convention: X_camera = R @ X_world + t
camera_poses = {
    0: (np.eye(3), np.zeros(3)),
    4: (R_04, t_04),
}

# Keys MUST be track IDs created by Person A
points3d = {
    42: np.array([1.2, 0.4, 3.5]),
    51: np.array([0.7, 1.1, 4.2]),
}
```

Person C additionally receives the original `K`, `keypoints`, and `tracks` directly from Person A. The 3D point IDs are **not** arbitrary new indices; they correspond to Person A's tracks.

Suggested function contract:

```python
def initialize_seed(K, keypoints, matches, tracks):
    """Return camera_poses, points3d, seed_pair, and diagnostics."""
```

### Completion criterion

- Valid initial seed pair.
- Two camera poses in one world frame.
- Initial filtered 3D points associated with track IDs.
- Reprojection-error statistics and a visualization of the initial reconstruction.

---

## Person C — Incremental Multiview Reconstruction

### Main question

**Given a two-camera reconstruction, how can we register additional images and reconstruct more 3D points in the same coordinate system?**

### What Person C receives

**From Person A:** `K`, `keypoints`, `tracks` (and optionally pairwise matches for diagnostics).

**From Person B:** `seed_pair`, `camera_poses` for two images, and `points3d` indexed by the same track IDs.

### What Person C does — and why

| Task | Why it is necessary |
|---|---|
| 1. Choose an unregistered image with enough observations of existing 3D tracks. | Select an image that can be reliably localized against the current map. |
| 2. Construct 2D–3D correspondences from track IDs. | Link features in the new image to 3D points already reconstructed. |
| 3. Estimate the new camera pose with PnP + RANSAC. | Register the new camera in the **existing world coordinate system**. |
| 4. Add the accepted camera and its observations to the reconstruction. | Grow the registered-camera set. |
| 5. Find not-yet-triangulated tracks visible in at least two registered cameras. | Identify candidate new scene points. |
| 6. Triangulate new tracks and apply geometric filtering. | Expand the sparse point cloud without admitting poor estimates. |
| 7. Repeat until the remaining images cannot be registered reliably. | Recover as many valid camera poses and 3D points as possible. |

**Crucial distinction:** Person C does **not** independently repeat essential-matrix estimation for every pair and combine arbitrary relative poses. Once the initial map exists, each new camera should be registered through **2D–3D PnP correspondences**, so all poses remain in a common coordinate frame.

### Output

```python
camera_poses = {
    image_id: (R, t),  # All successfully registered images
}

points3d = {
    track_id: np.array([X, Y, Z]),  # All valid reconstructed points
}

logs = {
    # Registration order, number of PnP correspondences/inliers,
    # reprojection errors, count of surviving 3D points, etc.
}
```

Suggested function contract:

```python
def incremental_sfm(K, keypoints, tracks, camera_poses, points3d):
    """Return updated camera_poses, points3d, and diagnostic logs."""
```

### Completion criterion

- Successful registration of additional cameras beyond the seed pair.
- Incremental growth of the sparse 3D point cloud.
- Reliable geometric filtering and failure handling for new registrations.
- Logs and visualization of the final camera trajectory and point cloud.

---

## Shared Conventions — Agree Before Coding

| Item | Required convention |
|---|---|
| Image IDs | Consistent integer IDs `0, 1, 2, ...` across all modules. |
| Keypoint IDs | Indices into `keypoints[image_id]`; do not silently reindex after matching. |
| Track IDs | Shared unique identifiers, preserved by B and C. |
| Camera pose | **World-to-camera:** `X_cam = R @ X_world + t`. |
| World origin | Seed camera 1: `R = I`, `t = 0`. |
| Scale | Normalize the seed-pair translation magnitude to 1; absolute metric scale is unknown. |
| 2D coordinate system | Undistorted pixel coordinates, with intrinsics scaled if images are resized. |
| 3D coordinate system | One common world coordinate frame established by Person B. |
| Track validity | No more than one observation per image in a track. |
| Point identity | `points3d[track_id]`; this key must refer to an existing track from A. |

## Who Depends on Whom?

| Person | Can start implementing immediately? | Requires for real-data integration |
|---|---|---|
| **A** | Yes | Dataset and camera intrinsics. |
| **B** | Yes, with synthetic two-view correspondences. | A's keypoints, matches, intrinsics, and tracks. |
| **C** | Yes, with synthetic 2D–3D correspondences and poses. | A's tracks/keypoints/intrinsics and B's initialized reconstruction. |

**Integration ownership:** Person C should coordinate the final integration, since their module consumes the outputs of both preceding modules. However, all three should jointly debug the first successful **three-camera reconstruction**.

## One-Line Summary of the Division

- **Person A — 2D → 2D:** Determine which observations in different images correspond to the same physical feature.
- **Person B — 2D → Initial 3D:** Use two calibrated views to estimate their relative poses and recover the initial 3D points.
- **Person C — Initial 3D → Expanded 3D:** Register more cameras and triangulate additional points using the existing reconstruction.

After integrating A + B + C, we will have the **core incremental SfM pipeline originally scheduled for Weeks 1–4**. **Bundle adjustment in Ceres**, further evaluation (including COLMAP comparison), and robustness experiments are subsequent stages.
