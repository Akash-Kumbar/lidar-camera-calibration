import argparse
import os


PC_DIR = "data/IDD-fresh/calib_border_reflective/rosbag2_2026_05_22-16_05_38_0/pointclouds"
np = None
PCA = None
cv2 = None
DBSCAN = None


def import_dependencies():
    global np, PCA, cv2, DBSCAN

    try:
        import numpy as _np
        import cv2 as _cv2
        from sklearn.decomposition import PCA as _PCA
        from sklearn.cluster import DBSCAN as _DBSCAN
    except ImportError as exc:
        raise SystemExit(
            "NumPy, OpenCV, and scikit-learn are required. "
            "Use the same environment you use for the calibration scripts."
        ) from exc

    np = _np
    PCA = _PCA
    cv2 = _cv2
    DBSCAN = _DBSCAN


def import_rerun():
    try:
        import rerun as rr
        import rerun.blueprint as rrb
    except ImportError as exc:
        raise SystemExit(
            "Rerun is not installed in this Python environment. "
            "Install it with: pip install rerun-sdk"
        ) from exc

    return rr, rrb


def parse_int_or_none(value):
    if value.lower() in ("none", "null"):
        return None
    return int(value)


def parse_args():
    parser = argparse.ArgumentParser("Remove outer border from board-local 2D LiDAR points")
    parser.add_argument("--pc_dir", default=PC_DIR)
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--stop", type=parse_int_or_none, default=-10)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--reflectivity_threshold", type=float, default=75.0)
    parser.add_argument("--border_width", type=float, default=0.04)
    parser.add_argument("--cluster_eps", type=float, default=0.05)
    parser.add_argument("--cluster_min_samples", type=int, default=4)
    parser.add_argument("--expected_diameter", type=float, default=0.24)
    parser.add_argument("--diameter_tol", type=float, default=0.08)
    parser.add_argument("--point_radius", type=float, default=0.01)
    parser.add_argument("--no_crop", action="store_true")
    return parser.parse_args()


def crop_points(points):
    x_min, x_max = -2, 3
    y_min, y_max = -5, -1
    z_min, z_max = -1.8, 2.1 

    mask = (
        (points[:, 0] >= x_min) & (points[:, 0] <= x_max) &
        (points[:, 1] >= y_min) & (points[:, 1] <= y_max) &
        (points[:, 2] >= z_min) & (points[:, 2] <= z_max)
    )
    return points[mask]


def get_board_points_2d(points_3d):
    """
    Input:
        points_3d: Nx3 array of retroreflective board points, in meters

    Output:
        points_2d: Nx2 board-local coordinates, in meters
        origin: board-local origin in LiDAR 3D coordinates
        axis_u: first board axis in LiDAR 3D coordinates
        axis_v: second board axis in LiDAR 3D coordinates
    """
    points_3d = np.asarray(points_3d, dtype=np.float64)
    if points_3d.ndim != 2 or points_3d.shape[1] != 3:
        raise ValueError(f"Expected points_3d with shape (N, 3), got {points_3d.shape}")
    if len(points_3d) < 3:
        raise ValueError(f"Need at least 3 points for PCA, got {len(points_3d)}")

    origin = points_3d.mean(axis=0)
    centered = points_3d - origin

    pca = PCA(n_components=3)
    pca.fit(centered)

    axis_u = pca.components_[0]
    axis_v = pca.components_[1]

    u = centered @ axis_u
    v = centered @ axis_v
    points_2d = np.column_stack([u, v])

    return points_2d, origin, axis_u, axis_v


def align_board_2d(points_2d):
    """
    Takes board-plane 2D points and rotates them so the board rectangle
    becomes approximately axis-aligned.

    Input:
        points_2d: Nx2 array in meters

    Output:
        aligned: Nx2 array in meters
        R: 2x2 rotation matrix
        center: 2D center used for alignment
    """

    pts = points_2d.astype(np.float32)

    rect = cv2.minAreaRect(pts)
    center, size, angle = rect

    center = np.array(center, dtype=float)

    theta = np.deg2rad(angle)

    R = np.array([
        [np.cos(theta),  np.sin(theta)],
        [-np.sin(theta), np.cos(theta)]
    ])

    aligned = (points_2d - center) @ R.T

    return aligned, R, center


def remove_outer_border(points_2d, border_width=0.04):
    """
    points_2d: Nx2 board-plane points in meters
    border_width: distance from board edge to remove.
                  0.04 = 4 cm
    """

    x = points_2d[:, 0]
    y = points_2d[:, 1]

    x_min = np.percentile(x, 1)
    x_max = np.percentile(x, 99)
    y_min = np.percentile(y, 1)
    y_max = np.percentile(y, 99)

    near_left   = np.abs(x - x_min) < border_width
    near_right  = np.abs(x - x_max) < border_width
    near_bottom = np.abs(y - y_min) < border_width
    near_top    = np.abs(y - y_max) < border_width

    border_mask = near_left | near_right | near_bottom | near_top

    border_pts = points_2d[border_mask]
    inner_pts = points_2d[~border_mask]

    return inner_pts, border_pts


def cluster_inner_points(inner_pts, eps=0.035, min_samples=4):
    """
    inner_pts: points after border removal, in board-aligned 2D coordinates.
    eps=0.035 means 3.5 cm.
    """
    if len(inner_pts) == 0:
        return np.empty((0,), dtype=np.int64)

    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(inner_pts)
    return labels


def get_circle_clusters(inner_pts, labels, expected_diameter=0.24, tol=0.08):
    circles = []

    for label in sorted(set(labels)):
        if label == -1:
            continue

        pts = inner_pts[labels == label]

        if len(pts) < 10:
            continue

        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)

        width = x_max - x_min
        height = y_max - y_min

        diameter_est = 0.5 * (width + height)

        if abs(diameter_est - expected_diameter) < tol:
            center = np.array([
                0.5 * (x_min + x_max),
                0.5 * (y_min + y_max)
            ])

            circles.append({
                "label": label,
                "points": pts,
                "center": center,
                "width": width,
                "height": height,
                "diameter_est": diameter_est,
                "num_points": len(pts)
            })

    circles = sorted(circles, key=lambda c: c["num_points"], reverse=True)
    return circles


def print_cluster_summary(labels):
    for label in sorted(set(labels)):
        print(label, np.sum(labels == label))


def print_circle_summary(circles):
    for i, c in enumerate(circles):
        print(
            f"circle {i}: center={c['center']}, "
            f"width={c['width']:.3f}, height={c['height']:.3f}, "
            f"diam={c['diameter_est']:.3f}, points={c['num_points']}"
        )


def colors_for_labels(labels):
    labels = np.asarray(labels)
    if len(labels) == 0:
        return np.empty((0, 3), dtype=np.uint8)

    colors = np.tile(np.array([0, 0, 0], dtype=np.uint8), (len(labels), 1))
    palette = np.array([
        [230, 25, 75],
        [60, 180, 75],
        [0, 130, 200],
        [245, 130, 48],
        [145, 30, 180],
        [70, 240, 240],
        [240, 50, 230],
        [210, 245, 60],
    ], dtype=np.uint8)

    cluster_labels = sorted(label for label in set(labels) if label != -1)
    for i, label in enumerate(cluster_labels):
        colors[labels == label] = palette[i % len(palette)]

    return colors


def circle_center_points(circles):
    if len(circles) == 0:
        return np.empty((0, 2), dtype=np.float64)
    return np.array([circle["center"] for circle in circles], dtype=np.float64)


def load_npz_points(path):
    with np.load(path) as dat:
        return np.column_stack((
            dat["x"],
            dat["y"],
            dat["z"],
            dat["intensity"],
            dat["reflectivity"],
        ))


def get_retroreflective_points(points, reflectivity_threshold, use_crop=True):
    if use_crop:
        points = crop_points(points)

    finite_mask = np.isfinite(points[:, :3]).all(axis=1) & np.isfinite(points[:, 4])
    points = points[finite_mask]
    return points[points[:, 4] > reflectivity_threshold]


def load_frames(
    pc_dir,
    start,
    stop,
    step,
    reflectivity_threshold,
    border_width,
    cluster_eps,
    cluster_min_samples,
    expected_diameter,
    diameter_tol,
    use_crop=True,
):
    pc_files = sorted(f for f in os.listdir(pc_dir) if f.endswith(".npz"))[start:stop:step]
    print("Number of point cloud files:", len(pc_files))

    frames = []
    for filename in pc_files:
        points = load_npz_points(os.path.join(pc_dir, filename))
        retro_points = get_retroreflective_points(
            points,
            reflectivity_threshold=reflectivity_threshold,
            use_crop=use_crop,
        )

        frame = {
            "filename": filename,
            "points": retro_points,
            "points_2d": np.empty((0, 2), dtype=np.float64),
            "points_2d_aligned": np.empty((0, 2), dtype=np.float64),
            "inner_pts": np.empty((0, 2), dtype=np.float64),
            "border_pts": np.empty((0, 2), dtype=np.float64),
            "inner_labels": np.empty((0,), dtype=np.int64),
            "circle_clusters": [],
            "R2d": None,
            "center2d": None,
        }

        if len(retro_points) >= 3:
            points_2d, _, _, _ = get_board_points_2d(retro_points[:, :3])
            points_2d_aligned, R2d, center2d = align_board_2d(points_2d)
            inner_pts, border_pts = remove_outer_border(points_2d_aligned, border_width=border_width)
            inner_labels = cluster_inner_points(
                inner_pts,
                eps=cluster_eps,
                min_samples=cluster_min_samples,
            )
            circle_clusters = get_circle_clusters(
                inner_pts,
                inner_labels,
                expected_diameter=expected_diameter,
                tol=diameter_tol,
            )

            frame.update({
                "points_2d": points_2d,
                "points_2d_aligned": points_2d_aligned,
                "inner_pts": inner_pts,
                "border_pts": border_pts,
                "inner_labels": inner_labels,
                "circle_clusters": circle_clusters,
                "R2d": R2d,
                "center2d": center2d,
            })

        print(
            f"{filename}: retro={len(retro_points)}, "
            f"removed_border={len(frame['border_pts'])}, "
            f"remaining_inner={len(frame['inner_pts'])}, "
            f"circle_clusters={len(frame['circle_clusters'])}"
        )
        print_cluster_summary(frame["inner_labels"])
        print_circle_summary(frame["circle_clusters"])
        frames.append(frame)

    return frames


def send_blueprint(rr, rrb):
    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial2DView(name="All 2D points", origin="board_2d/all_points"),
            rrb.Spatial2DView(name="Aligned 2D points", origin="board_2d/aligned_points"),
            rrb.Spatial2DView(name="Border removal", origin="board_2d/border_removal"),
            rrb.Spatial2DView(name="Inner circle clusters", origin="board_2d/inner_clusters"),
        ),
        auto_views=False,
    )
    rr.send_blueprint(blueprint)


def log_axes(rr, root, axis_size=0.35):
    rr.log(
        f"{root}/axes",
        rr.LineStrips2D(
            [
                [[0.0, 0.0], [axis_size, 0.0]],
                [[0.0, 0.0], [0.0, axis_size]],
            ],
            colors=[[255, 0, 0], [0, 180, 0]],
            radii=0.006,
        ),
        static=True,
    )


def log_frames(rr, frames, point_radius):
    log_axes(rr, "board_2d/all_points")
    log_axes(rr, "board_2d/aligned_points")
    log_axes(rr, "board_2d/border_removal")
    log_axes(rr, "board_2d/inner_clusters")

    for frame_idx, frame in enumerate(frames):
        rr.set_time("frame", sequence=frame_idx)

        points_2d = frame["points_2d"]
        points_2d_aligned = frame["points_2d_aligned"]
        inner_pts = frame["inner_pts"]
        border_pts = frame["border_pts"]
        inner_labels = frame["inner_labels"]
        circle_clusters = frame["circle_clusters"]
        circle_centers = circle_center_points(circle_clusters)

        rr.log(
            "board_2d/all_points/points",
            rr.Points2D(
                points_2d,
                colors=np.tile([160, 160, 160], (len(points_2d), 1)),
                radii=point_radius,
            ),
            rr.AnyValues(filename=frame["filename"]),
        )
        rr.log(
            "board_2d/aligned_points/points",
            rr.Points2D(
                points_2d_aligned,
                colors=np.tile([160, 160, 160], (len(points_2d_aligned), 1)),
                radii=point_radius,
            ),
            rr.AnyValues(filename=frame["filename"]),
        )
        rr.log(
            "board_2d/border_removal/removed_border",
            rr.Points2D(
                border_pts,
                colors=np.tile([230, 25, 75], (len(border_pts), 1)),
                radii=point_radius,
            ),
            rr.AnyValues(filename=frame["filename"]),
        )
        rr.log(
            "board_2d/border_removal/remaining_inner",
            rr.Points2D(
                inner_pts,
                colors=np.tile([60, 180, 75], (len(inner_pts), 1)),
                radii=point_radius,
            ),
            rr.AnyValues(filename=frame["filename"]),
        )
        rr.log(
            "board_2d/inner_clusters/points",
            rr.Points2D(
                inner_pts,
                colors=colors_for_labels(inner_labels),
                radii=point_radius,
            ),
            rr.AnyValues(filename=frame["filename"], cluster_label=inner_labels),
        )
        rr.log(
            "board_2d/inner_clusters/circle_centers",
            rr.Points2D(
                circle_centers,
                colors=np.tile([255, 255, 0], (len(circle_centers), 1)),
                radii=point_radius * 4.0,
            ),
            rr.AnyValues(
                filename=frame["filename"],
                diameter=np.array([circle["diameter_est"] for circle in circle_clusters]),
                num_points=np.array([circle["num_points"] for circle in circle_clusters]),
            ),
        )

        rr.log("stats/removed_border_points", rr.Scalars(len(border_pts)))
        rr.log("stats/remaining_inner_points", rr.Scalars(len(inner_pts)))
        rr.log("stats/inner_clusters", rr.Scalars(len(set(inner_labels)) - (1 if -1 in set(inner_labels) else 0)))
        rr.log("stats/circle_clusters", rr.Scalars(len(circle_clusters)))


def main():
    args = parse_args()
    import_dependencies()

    frames = load_frames(
        pc_dir=args.pc_dir,
        start=args.start,
        stop=args.stop,
        step=args.step,
        reflectivity_threshold=args.reflectivity_threshold,
        border_width=args.border_width,
        cluster_eps=args.cluster_eps,
        cluster_min_samples=args.cluster_min_samples,
        expected_diameter=args.expected_diameter,
        diameter_tol=args.diameter_tol,
        use_crop=not args.no_crop,
    )
    if len(frames) == 0:
        print("No .npz files found.")
        return

    rr, rrb = import_rerun()
    rr.init("Board_2D_Border_Removal", spawn=True)
    send_blueprint(rr, rrb)
    log_frames(rr, frames, args.point_radius)
    print("Logged border removal views to Rerun.")


if __name__ == "__main__":
    main()
