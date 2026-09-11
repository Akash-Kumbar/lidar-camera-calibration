import argparse
import os
from itertools import combinations


PC_DIR = "data/IDD-fresh/calib_border_reflective/rosbag2_2026_05_22-16_05_38_0/pointclouds"
np = None
o3d = None
DBSCAN = None
least_squares = None


def import_dependencies():
    global np, o3d, DBSCAN, least_squares

    try:
        import numpy as _np
        import open3d as _o3d
        from sklearn.cluster import DBSCAN as _DBSCAN
        from scipy.optimize import least_squares as _least_squares
    except ImportError as exc:
        raise SystemExit(
            "NumPy, Open3D, scikit-learn, and SciPy are required. "
            "Use the same environment you use for the calibration scripts."
        ) from exc

    np = _np
    o3d = _o3d
    DBSCAN = _DBSCAN
    least_squares = _least_squares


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
    parser = argparse.ArgumentParser("Plane + reflectivity board circle extraction")
    parser.add_argument("--pc_dir", default=PC_DIR)
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--stop", type=parse_int_or_none, default=120)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--reflectivity_threshold", type=float, default=75.0)
    parser.add_argument("--plane_distance", type=float, default=0.015)
    parser.add_argument("--cluster_eps", type=float, default=0.06)
    parser.add_argument("--cluster_min_samples", type=int, default=5)
    parser.add_argument("--point_radius_3d", type=float, default=0.025)
    parser.add_argument("--point_radius_2d", type=float, default=0.01)
    parser.add_argument("--circle_radius_guess", type=float, default=0.12)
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


def load_point_cloud(path):
    with np.load(path) as dat:
        return np.column_stack((
            dat["x"],
            dat["y"],
            dat["z"],
            dat["intensity"],
            dat["reflectivity"],
        ))


def get_board_features(points, reflectivity_threshold=75.0, plane_distance=0.015):
    """points shape: (N, 5) -> x, y, z, intensity, reflectivity"""

    cropped = crop_points(points)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(cropped[:, :3])
    plane_model, inliers = pcd.segment_plane(
        distance_threshold=plane_distance,
        ransac_n=5,
        num_iterations=1500,
    )
    inliers = np.asarray(inliers, dtype=np.int64)
    plane_points = cropped[inliers]

    retro_mask = plane_points[:, 4] >= reflectivity_threshold
    retro_points = plane_points[retro_mask]

    return {
        "cropped": cropped,
        "plane_model": np.asarray(plane_model, dtype=np.float64),
        "inliers": inliers,
        "plane_points": plane_points,
        "retro_points": retro_points,
    }


def project_to_board_frame(points_3d, plane_model):
    """
    Build a local 2D coordinate system on the board plane.
    Returns (points_2d, origin, x_axis, y_axis) for lifting back to 3D later.
    """
    a, b, c, d = plane_model
    normal = np.array([a, b, c])
    normal /= np.linalg.norm(normal)

    arbitrary = np.array([1, 0, 0]) if abs(normal[0]) < 0.9 else np.array([0, 1, 0])
    x_axis = np.cross(normal, arbitrary)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(normal, x_axis)
    y_axis /= np.linalg.norm(y_axis)

    centroid = points_3d.mean(axis=0)

    pts_centered = points_3d - centroid
    u = pts_centered @ x_axis
    v = pts_centered @ y_axis
    points_2d = np.stack([u, v], axis=1)

    return points_2d, centroid, x_axis, y_axis


def cluster_board_features(points_2d, eps=0.05, min_samples=5):
    """
    Expect 5 clusters: 1 border (large) + 4 circles (smaller).
    eps in meters -- tune based on your LiDAR point spacing.
    """
    if len(points_2d) == 0:
        return np.empty((0, 2)), {}, np.empty((0,), dtype=np.int64), None

    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(points_2d)

    clusters = {}
    for label in set(labels):
        if label == -1:
            continue
        mask = labels == label
        clusters[label] = points_2d[mask]

    if len(clusters) == 0:
        return np.empty((0, 2)), {}, labels, None

    cluster_sizes = {k: len(v) for k, v in clusters.items()}
    border_label = max(cluster_sizes, key=cluster_sizes.get)

    border_pts = clusters[border_label]
    circle_clusters = {k: v for k, v in clusters.items() if k != border_label}

    print(f"Found {len(circle_clusters)} circle candidates (expect 4)")
    return border_pts, circle_clusters, labels, border_label


def fit_circle_2d(pts, radius_guess=0.12):
    """Algebraic circle fit. Returns (cx, cy, radius, residual_rms)."""
    def residuals(params):
        cx, cy, r = params
        dist = np.sqrt((pts[:, 0] - cx)**2 + (pts[:, 1] - cy)**2)
        return dist - r

    x0 = [pts[:, 0].mean(), pts[:, 1].mean(), radius_guess]
    result = least_squares(residuals, x0, method="lm")
    cx, cy, r = result.x

    residual_rms = np.sqrt(np.mean(result.fun**2))
    return cx, cy, r, residual_rms


def get_circle_centers_3d(circle_clusters, centroid, x_axis, y_axis, radius_guess=0.12):
    """Lift 2D circle centers back to 3D LiDAR frame."""
    centers_3d = []
    circle_fits = {}

    for label, pts in circle_clusters.items():
        cx, cy, r, rms = fit_circle_2d(pts, radius_guess=radius_guess)
        print(
            f"  Circle {label}: center=({cx:.3f}, {cy:.3f}), "
            f"radius={r:.3f}m, fit_rms={rms*1000:.1f}mm"
        )

        center_3d = centroid + cx * x_axis + cy * y_axis
        centers_3d.append(center_3d)
        circle_fits[label] = {
            "center_2d": np.array([cx, cy], dtype=np.float64),
            "center_3d": center_3d,
            "radius": float(r),
            "rms": float(rms),
        }

    if len(centers_3d) == 0:
        return np.empty((0, 3), dtype=np.float64), circle_fits
    return np.array(centers_3d), circle_fits


def validate_circle_layout(centers_3d, expected_spacing_m=None):
    print("\nPairwise distances between circle centers:")
    for (i, ci), (j, cj) in combinations(enumerate(centers_3d), 2):
        dist = np.linalg.norm(ci - cj)
        print(f"  Circle {i} <-> Circle {j}: {dist*1000:.1f} mm")


def color_map(values):
    values = np.asarray(values, dtype=np.float64)
    colors = np.column_stack((
        np.clip(1.5 - np.abs(4.0 * values - 3.0), 0, 1),
        np.clip(1.5 - np.abs(4.0 * values - 2.0), 0, 1),
        np.clip(1.5 - np.abs(4.0 * values - 1.0), 0, 1),
    ))
    colors = 0.08 + 0.92 * colors
    return (colors * 255).astype(np.uint8)


def colors_for_reflectivity(points):
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.uint8)
    refl = points[:, 4]
    values = (refl - np.min(refl)) / (np.max(refl) - np.min(refl) + 1e-12)
    return color_map(values)


def plane_fit_colors(cropped, inliers):
    colors = np.tile(np.array([180, 30, 30], dtype=np.uint8), (len(cropped), 1))
    colors[inliers] = [30, 200, 60]
    return colors


def cluster_colors(labels, border_label):
    labels = np.asarray(labels)
    if len(labels) == 0:
        return np.empty((0, 3), dtype=np.uint8)

    colors = np.tile(np.array([40, 40, 40], dtype=np.uint8), (len(labels), 1))
    if border_label is not None:
        colors[labels == border_label] = [150, 150, 150]

    palette = np.array([
        [230, 25, 75],
        [60, 180, 75],
        [0, 130, 200],
        [245, 130, 48],
        [145, 30, 180],
        [70, 240, 240],
    ], dtype=np.uint8)

    circle_labels = sorted(label for label in set(labels) if label not in (-1, border_label))
    for i, label in enumerate(circle_labels):
        colors[labels == label] = palette[i % len(palette)]

    return colors


def circle_line_strips(circle_fits, num_points=200):
    theta = np.linspace(0, 2*np.pi, num_points)
    strips = []
    colors = []
    palette = np.array([
        [230, 25, 75],
        [60, 180, 75],
        [0, 130, 200],
        [245, 130, 48],
        [145, 30, 180],
        [70, 240, 240],
    ], dtype=np.uint8)

    for i, label in enumerate(sorted(circle_fits)):
        fit = circle_fits[label]
        cx, cy = fit["center_2d"]
        r = fit["radius"]
        strips.append(np.column_stack((cx + r*np.cos(theta), cy + r*np.sin(theta))))
        colors.append(palette[i % len(palette)])

    if len(colors) == 0:
        return strips, np.empty((0, 3), dtype=np.uint8)
    return strips, np.array(colors, dtype=np.uint8)


def load_frames(args):
    pc_files = sorted(f for f in os.listdir(args.pc_dir) if f.endswith(".npz"))[
        args.start:args.stop:args.step
    ]
    print("Number of point cloud files:", len(pc_files))

    frames = []
    for filename in pc_files:
        print(f"\n{filename}")
        points = load_point_cloud(os.path.join(args.pc_dir, filename))
        board = get_board_features(
            points,
            reflectivity_threshold=args.reflectivity_threshold,
            plane_distance=args.plane_distance,
        )

        retro_points = board["retro_points"]
        points_2d = np.empty((0, 2), dtype=np.float64)
        border_pts = np.empty((0, 2), dtype=np.float64)
        circle_clusters = {}
        labels = np.empty((0,), dtype=np.int64)
        border_label = None
        centers_3d = np.empty((0, 3), dtype=np.float64)
        circle_fits = {}
        centroid = None
        x_axis = None
        y_axis = None

        print(f"Retro-reflective points on plane: {len(retro_points)}")
        if len(retro_points) >= 3:
            points_2d, centroid, x_axis, y_axis = project_to_board_frame(
                retro_points[:, :3],
                board["plane_model"],
            )
            border_pts, circle_clusters, labels, border_label = cluster_board_features(
                points_2d,
                eps=args.cluster_eps,
                min_samples=args.cluster_min_samples,
            )

            if len(circle_clusters) != 4:
                print("WARNING: Did not find exactly 4 circles -- tune DBSCAN eps")
            else:
                centers_3d, circle_fits = get_circle_centers_3d(
                    circle_clusters,
                    centroid,
                    x_axis,
                    y_axis,
                    radius_guess=args.circle_radius_guess,
                )
                validate_circle_layout(centers_3d)

        frames.append({
            "filename": filename,
            "cropped": board["cropped"],
            "inliers": board["inliers"],
            "plane_points": board["plane_points"],
            "retro_points": retro_points,
            "plane_model": board["plane_model"],
            "points_2d": points_2d,
            "labels": labels,
            "border_label": border_label,
            "border_pts": border_pts,
            "circle_clusters": circle_clusters,
            "centers_3d": centers_3d,
            "circle_fits": circle_fits,
            "centroid": centroid,
            "x_axis": x_axis,
            "y_axis": y_axis,
        })

    return frames


def send_blueprint(rr, rrb):
    blueprint = rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial3DView(name="Plane fit on cropped points", origin="world/plane_fit"),
                rrb.Spatial3DView(name="Plane reflectivity >= threshold", origin="world/retro_plane"),
            ),
            rrb.Horizontal(
                rrb.Spatial2DView(name="Board 2D clusters", origin="board_2d/clusters"),
                rrb.TimeSeriesView(name="Counts", origin="stats"),
            ),
        ),
        auto_views=False,
    )
    rr.send_blueprint(blueprint)


def log_axes_3d(rr, root, origin, x_axis, y_axis, normal, size=0.35):
    if origin is None:
        rr.log(f"{root}/axes", rr.LineStrips3D([]))
        return

    rr.log(
        f"{root}/axes",
        rr.LineStrips3D(
            [
                [origin, origin + size * x_axis],
                [origin, origin + size * y_axis],
                [origin, origin + size * normal],
            ],
            colors=[[255, 0, 0], [0, 200, 0], [0, 80, 255]],
            radii=0.01,
        ),
    )


def log_axes_2d(rr, root, size=0.35):
    rr.log(
        f"{root}/axes",
        rr.LineStrips2D(
            [
                [[0.0, 0.0], [size, 0.0]],
                [[0.0, 0.0], [0.0, size]],
            ],
            colors=[[255, 0, 0], [0, 200, 0]],
            radii=0.006,
        ),
        static=True,
    )


def log_frames(rr, frames, point_radius_3d, point_radius_2d):
    log_axes_2d(rr, "board_2d/clusters")

    for frame_idx, frame in enumerate(frames):
        rr.set_time("frame", sequence=frame_idx)

        cropped = frame["cropped"]
        inliers = frame["inliers"]
        retro_points = frame["retro_points"]
        points_2d = frame["points_2d"]
        labels = frame["labels"]
        centers_3d = frame["centers_3d"]
        circle_fits = frame["circle_fits"]

        rr.log(
            "world/plane_fit/points",
            rr.Points3D(
                cropped[:, :3],
                colors=plane_fit_colors(cropped, inliers),
                radii=point_radius_3d,
            ),
            rr.AnyValues(filename=frame["filename"]),
        )

        rr.log(
            "world/retro_plane/points",
            rr.Points3D(
                retro_points[:, :3],
                colors=colors_for_reflectivity(retro_points),
                radii=point_radius_3d,
            ),
            rr.AnyValues(
                filename=frame["filename"],
                reflectivity=retro_points[:, 4] if len(retro_points) else np.array([]),
            ),
        )

        if len(centers_3d) > 0:
            rr.log(
                "world/retro_plane/circle_centers",
                rr.Points3D(centers_3d, colors=[[255, 255, 0]], radii=point_radius_3d * 3.0),
            )
        else:
            rr.log("world/retro_plane/circle_centers", rr.Points3D(np.empty((0, 3))))

        if frame["centroid"] is not None:
            a, b, c, d = frame["plane_model"]
            normal = np.array([a, b, c], dtype=np.float64)
            normal /= np.linalg.norm(normal) + 1e-12
            log_axes_3d(
                rr,
                "world/retro_plane",
                frame["centroid"],
                frame["x_axis"],
                frame["y_axis"],
                normal,
            )

        rr.log(
            "board_2d/clusters/points",
            rr.Points2D(
                points_2d,
                colors=cluster_colors(labels, frame["border_label"]),
                radii=point_radius_2d,
            ),
            rr.AnyValues(filename=frame["filename"], cluster_label=labels),
        )

        strips, strip_colors = circle_line_strips(circle_fits)
        rr.log(
            "board_2d/clusters/circle_fits",
            rr.LineStrips2D(strips, colors=strip_colors, radii=0.005),
        )
        if len(circle_fits) > 0:
            centers_2d = np.array([circle_fits[label]["center_2d"] for label in sorted(circle_fits)])
            rr.log(
                "board_2d/clusters/circle_centers",
                rr.Points2D(centers_2d, colors=strip_colors, radii=point_radius_2d * 4.0),
            )
        else:
            rr.log("board_2d/clusters/circle_centers", rr.Points2D(np.empty((0, 2))))

        rr.log("stats/cropped_points", rr.Scalars(len(cropped)))
        rr.log("stats/plane_points", rr.Scalars(len(frame["plane_points"])))
        rr.log("stats/retro_plane_points", rr.Scalars(len(retro_points)))
        rr.log("stats/circle_clusters", rr.Scalars(len(frame["circle_clusters"])))
        rr.log("stats/circle_centers_3d", rr.Scalars(len(centers_3d)))


def main():
    args = parse_args()
    import_dependencies()
    rr, rrb = import_rerun()

    frames = load_frames(args)
    if len(frames) == 0:
        print("No .npz files found.")
        return

    rr.init("Claude_Flow_Board_Features", spawn=True)
    send_blueprint(rr, rrb)
    log_frames(rr, frames, args.point_radius_3d, args.point_radius_2d)
    print("Logged board feature extraction pipeline to Rerun.")


if __name__ == "__main__":
    main()
