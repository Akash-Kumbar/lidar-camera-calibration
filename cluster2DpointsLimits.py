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
    parser = argparse.ArgumentParser("Inspect robust limits for 2D circle clusters")
    parser.add_argument("--pc_dir", default=PC_DIR)
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--stop", type=parse_int_or_none, default=-10)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--reflectivity_threshold", type=float, default=75.0)
    parser.add_argument("--border_width", type=float, default=0.04)
    parser.add_argument("--cluster_eps", type=float, default=0.06)
    parser.add_argument("--cluster_min_samples", type=int, default=4)
    parser.add_argument("--known_radius", type=float, default=0.12)
    parser.add_argument("--accept_radius", type=float, default=0.16)
    parser.add_argument("--min_cluster_points", type=int, default=10)
    parser.add_argument("--min_extent", type=float, default=0.04)
    parser.add_argument("--max_aspect_ratio", type=float, default=4.0)
    parser.add_argument("--point_radius", type=float, default=0.01)
    parser.add_argument("--point_radius_3d", type=float, default=0.025)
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


def crop_points_with_indices(points):
    x_min, x_max = -2, 3
    y_min, y_max = -5, -1
    z_min, z_max = -1.8, 2.1

    mask = (
        (points[:, 0] >= x_min) & (points[:, 0] <= x_max) &
        (points[:, 1] >= y_min) & (points[:, 1] <= y_max) &
        (points[:, 2] >= z_min) & (points[:, 2] <= z_max)
    )
    return points[mask], np.flatnonzero(mask)


def get_board_points_2d(points_3d):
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


def aligned_axes_3d(axis_u, axis_v, R2d):
    return np.array([
        R2d[0, 0] * axis_u + R2d[0, 1] * axis_v,
        R2d[1, 0] * axis_u + R2d[1, 1] * axis_v,
    ])


def orient_aligned_board(points_2d_aligned, R2d, axis_u, axis_v):
    axes_3d = aligned_axes_3d(axis_u, axis_v, R2d)
    world_up = np.array([0.0, 0.0, 1.0])

    vertical_idx = int(np.argmax(np.abs(axes_3d @ world_up)))
    horizontal_idx = 1 - vertical_idx

    vertical_sign = 1.0
    if np.dot(axes_3d[vertical_idx], world_up) < 0.0:
        vertical_sign = -1.0

    horizontal_axis = axes_3d[horizontal_idx].copy()
    horizontal_axis[2] = 0.0
    horizontal_sign = 1.0
    if np.linalg.norm(horizontal_axis) > 1e-12:
        dominant_xy = int(np.argmax(np.abs(horizontal_axis[:2])))
        if horizontal_axis[dominant_xy] < 0.0:
            horizontal_sign = -1.0

    # Signed permutation: new x is stable horizontal, new y is stable up.
    canonical = np.zeros((2, 2), dtype=np.float64)
    canonical[0, horizontal_idx] = horizontal_sign
    canonical[1, vertical_idx] = vertical_sign

    return points_2d_aligned @ canonical.T, canonical @ R2d


def remove_outer_border(points_2d, border_width=0.04):
    x = points_2d[:, 0]
    y = points_2d[:, 1]

    x_min = np.percentile(x, 1)
    x_max = np.percentile(x, 99)
    y_min = np.percentile(y, 1)
    y_max = np.percentile(y, 99)

    near_left = np.abs(x - x_min) < border_width
    near_right = np.abs(x - x_max) < border_width
    near_bottom = np.abs(y - y_min) < border_width
    near_top = np.abs(y - y_max) < border_width

    border_mask = near_left | near_right | near_bottom | near_top
    inner_mask = ~border_mask
    return points_2d[inner_mask], points_2d[border_mask], inner_mask, border_mask


def cluster_inner_points(inner_pts, eps=0.06, min_samples=4):
    if len(inner_pts) == 0:
        return np.empty((0,), dtype=np.int64)
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(inner_pts)


def analyze_cluster(label, pts, indices, known_radius, accept_radius, min_cluster_points, min_extent, max_aspect_ratio):
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    width = x_max - x_min
    height = y_max - y_min
    small_extent = max(min(width, height), 1e-12)
    aspect_ratio = max(width, height) / small_extent

    median_center = np.median(pts, axis=0)
    first_dist = np.linalg.norm(pts - median_center, axis=1)
    first_inliers = first_dist <= accept_radius

    if np.sum(first_inliers) >= 3:
        refined_center = np.median(pts[first_inliers], axis=0)
    else:
        refined_center = median_center

    final_dist = np.linalg.norm(pts - refined_center, axis=1)
    inlier_mask = final_dist <= accept_radius
    inlier_pts = pts[inlier_mask]
    outlier_pts = pts[~inlier_mask]
    inlier_indices = indices[inlier_mask]
    outlier_indices = indices[~inlier_mask]

    reject_reasons = []
    if len(pts) < min_cluster_points:
        reject_reasons.append("few")
    if min(width, height) < min_extent:
        reject_reasons.append("skinny")
    if aspect_ratio > max_aspect_ratio:
        reject_reasons.append("line")
    if len(inlier_pts) < min_cluster_points:
        reject_reasons.append("few_inliers")

    accepted = len(reject_reasons) == 0

    return {
        "label": int(label),
        "points": pts,
        "center": refined_center,
        "median_center": median_center,
        "inlier_pts": inlier_pts,
        "outlier_pts": outlier_pts,
        "indices": indices,
        "inlier_indices": inlier_indices,
        "outlier_indices": outlier_indices,
        "width": float(width),
        "height": float(height),
        "aspect_ratio": float(aspect_ratio),
        "num_points": int(len(pts)),
        "num_inliers": int(len(inlier_pts)),
        "known_radius": float(known_radius),
        "accept_radius": float(accept_radius),
        "accepted": accepted,
        "reject_reasons": reject_reasons,
    }


def analyze_inner_clusters(
    inner_pts,
    inner_indices,
    labels,
    known_radius,
    accept_radius,
    min_cluster_points,
    min_extent,
    max_aspect_ratio,
):
    diagnostics = []
    for label in sorted(set(labels)):
        if label == -1:
            continue
        mask = labels == label
        pts = inner_pts[mask]
        indices = inner_indices[mask]
        diagnostics.append(
            analyze_cluster(
                label,
                pts,
                indices,
                known_radius,
                accept_radius,
                min_cluster_points,
                min_extent,
                max_aspect_ratio,
            )
        )
    diagnostics = sorted(diagnostics, key=lambda item: item["num_inliers"], reverse=True)
    return diagnostics


def assign_layout_labels(diagnostics):
    accepted = [diag for diag in diagnostics if diag["accepted"]]
    selected = sorted(accepted, key=lambda item: item["num_inliers"], reverse=True)[:4]
    if len(selected) == 0:
        return {}

    role_to_diag = {}
    role_to_diag["L"] = max(selected, key=lambda item: item["center"][0])
    role_to_diag["R"] = min(selected, key=lambda item: item["center"][0])
    role_to_diag["B"] = min(selected, key=lambda item: item["center"][1])
    role_to_diag["T"] = max(selected, key=lambda item: item["center"][1])

    label_to_role = {}
    for role, diag in role_to_diag.items():
        label_to_role.setdefault(diag["label"], []).append(role)
    return label_to_role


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
    indices = np.arange(len(points))

    if use_crop:
        points, indices = crop_points_with_indices(points)

    finite_mask = np.isfinite(points[:, :3]).all(axis=1) & np.isfinite(points[:, 4])
    points = points[finite_mask]
    indices = indices[finite_mask]

    retro_mask = points[:, 4] > reflectivity_threshold
    return points[retro_mask], indices[retro_mask]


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


def color_for_cluster(label):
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
    return palette[int(label) % len(palette)]


def circle_strip(center, radius, num_points=160):
    theta = np.linspace(0, 2*np.pi, num_points)
    return np.column_stack((
        center[0] + radius * np.cos(theta),
        center[1] + radius * np.sin(theta),
    ))


def aligned_to_board_uv(points_2d_aligned, R2d, center2d):
    points_2d_aligned = np.asarray(points_2d_aligned, dtype=np.float64).reshape(-1, 2)
    return points_2d_aligned @ R2d + center2d


def lift_aligned_points_to_3d(points_2d_aligned, origin, axis_u, axis_v, R2d, center2d):
    uv = aligned_to_board_uv(points_2d_aligned, R2d, center2d)
    return (
        origin[None, :] +
        uv[:, 0:1] * axis_u[None, :] +
        uv[:, 1:2] * axis_v[None, :]
    )


def collect_points(diagnostics, key):
    chunks = [diag[key] for diag in diagnostics if len(diag[key]) > 0]
    if len(chunks) == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 3), dtype=np.uint8)

    points = np.concatenate(chunks, axis=0)
    colors = []
    for diag in diagnostics:
        if len(diag[key]) == 0:
            continue
        colors.append(np.tile(color_for_cluster(diag["label"]), (len(diag[key]), 1)))
    return points, np.concatenate(colors, axis=0).astype(np.uint8)


def collect_original_points(full_points, diagnostics, index_key):
    chunks = []
    colors = []
    labels = []
    for diag in diagnostics:
        if not diag["accepted"]:
            continue

        indices = diag[index_key]
        if len(indices) == 0:
            continue

        chunks.append(full_points[indices, :3])
        colors.append(np.tile(color_for_cluster(diag["label"]), (len(indices), 1)))
        labels.extend([diag["label"]] * len(indices))

    if len(chunks) == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.uint8),
            np.empty((0,), dtype=np.int64),
        )

    return (
        np.concatenate(chunks, axis=0),
        np.concatenate(colors, axis=0).astype(np.uint8),
        np.array(labels, dtype=np.int64),
    )


def circle_strips_3d(frame, radius_key):
    strips = []
    colors = []
    if frame["origin"] is None:
        return strips, np.empty((0, 3), dtype=np.uint8)

    for diag in frame["diagnostics"]:
        if not diag["accepted"]:
            continue

        strip_2d = circle_strip(diag["center"], diag[radius_key])
        strip_3d = lift_aligned_points_to_3d(
            strip_2d,
            frame["origin"],
            frame["axis_u"],
            frame["axis_v"],
            frame["R2d"],
            frame["center2d"],
        )
        strips.append(strip_3d)
        colors.append(color_for_cluster(diag["label"]))

    if len(colors) == 0:
        return strips, np.empty((0, 3), dtype=np.uint8)
    return strips, np.asarray(colors, dtype=np.uint8)


def accepted_centers_3d(diagnostics, layout_roles):
    accepted = [diag for diag in diagnostics if diag["accepted"] and "center_3d" in diag]
    if len(accepted) == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.uint8), []

    points = np.array([diag["center_3d"] for diag in accepted], dtype=np.float64)
    colors = np.array([color_for_cluster(diag["label"]) for diag in accepted], dtype=np.uint8)
    labels = []
    for diag in accepted:
        roles = "".join(layout_roles.get(diag["label"], []))
        prefix = roles if roles else f"c{diag['label']}"
        labels.append(f"{prefix} c{diag['label']}")
    return points, colors, labels


def load_frames(args):
    pc_files = sorted(f for f in os.listdir(args.pc_dir) if f.endswith(".npz"))[
        args.start:args.stop:args.step
    ]
    print("Number of point cloud files:", len(pc_files))

    frames = []
    for filename in pc_files:
        points = load_npz_points(os.path.join(args.pc_dir, filename))
        retro_points, retro_indices = get_retroreflective_points(
            points,
            reflectivity_threshold=args.reflectivity_threshold,
            use_crop=not args.no_crop,
        )

        frame = {
            "filename": filename,
            "full_points": points,
            "points_2d": np.empty((0, 2), dtype=np.float64),
            "points_2d_aligned": np.empty((0, 2), dtype=np.float64),
            "inner_pts": np.empty((0, 2), dtype=np.float64),
            "inner_indices": np.empty((0,), dtype=np.int64),
            "border_pts": np.empty((0, 2), dtype=np.float64),
            "border_indices": np.empty((0,), dtype=np.int64),
            "inner_labels": np.empty((0,), dtype=np.int64),
            "diagnostics": [],
            "layout_roles": {},
            "origin": None,
            "axis_u": None,
            "axis_v": None,
            "R2d": None,
            "center2d": None,
        }

        if len(retro_points) >= 3:
            points_2d, origin, axis_u, axis_v = get_board_points_2d(retro_points[:, :3])
            points_2d_aligned, R2d, center2d = align_board_2d(points_2d)
            points_2d_aligned, R2d = orient_aligned_board(
                points_2d_aligned,
                R2d,
                axis_u,
                axis_v,
            )
            inner_pts, border_pts, inner_mask, border_mask = remove_outer_border(
                points_2d_aligned,
                border_width=args.border_width,
            )
            inner_indices = retro_indices[inner_mask]
            border_indices = retro_indices[border_mask]
            inner_labels = cluster_inner_points(
                inner_pts,
                eps=args.cluster_eps,
                min_samples=args.cluster_min_samples,
            )
            diagnostics = analyze_inner_clusters(
                inner_pts,
                inner_indices,
                inner_labels,
                known_radius=args.known_radius,
                accept_radius=args.accept_radius,
                min_cluster_points=args.min_cluster_points,
                min_extent=args.min_extent,
                max_aspect_ratio=args.max_aspect_ratio,
            )
            for diag in diagnostics:
                diag["center_3d"] = lift_aligned_points_to_3d(
                    diag["center"][None, :],
                    origin,
                    axis_u,
                    axis_v,
                    R2d,
                    center2d,
                )[0]
            layout_roles = assign_layout_labels(diagnostics)

            frame.update({
                "points_2d": points_2d,
                "points_2d_aligned": points_2d_aligned,
                "inner_pts": inner_pts,
                "inner_indices": inner_indices,
                "border_pts": border_pts,
                "border_indices": border_indices,
                "inner_labels": inner_labels,
                "diagnostics": diagnostics,
                "layout_roles": layout_roles,
                "origin": origin,
                "axis_u": axis_u,
                "axis_v": axis_v,
                "R2d": R2d,
                "center2d": center2d,
            })

        print(
            f"{filename}: retro={len(retro_points)}, "
            f"border={len(frame['border_pts'])}, inner={len(frame['inner_pts'])}, "
            f"clusters={len(frame['diagnostics'])}"
        )
        for diag in frame["diagnostics"]:
            roles = "".join(frame["layout_roles"].get(diag["label"], []))
            status = "ok" if diag["accepted"] else ",".join(diag["reject_reasons"])
            print(
                f"  label {diag['label']}: n={diag['num_points']} "
                f"inliers={diag['num_inliers']} width={diag['width']:.3f} "
                f"height={diag['height']:.3f} aspect={diag['aspect_ratio']:.2f} "
                f"center={diag['center']} status={status} roles={roles}"
            )

        frames.append(frame)

    return frames


def send_blueprint(rr, rrb):
    blueprint = rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial2DView(name="Aligned 2D points", origin="board_2d/aligned"),
                rrb.Spatial2DView(name="Border removal", origin="board_2d/border"),
                rrb.Spatial2DView(name="Raw inner DBSCAN", origin="board_2d/dbscan"),
            ),
            rrb.Horizontal(
                rrb.Spatial2DView(name="Radius limits", origin="board_2d/limits"),
                rrb.Spatial2DView(name="Layout labels", origin="board_2d/layout"),
                rrb.TimeSeriesView(name="Counts", origin="stats"),
            ),
            rrb.Horizontal(
                rrb.Spatial3DView(name="Original 3D cluster transfer", origin="world/original_clusters"),
            ),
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


def log_axes_3d(rr, root, origin, axis_u, axis_v, R2d, size=0.35):
    if origin is None:
        rr.log(f"{root}/axes", rr.LineStrips3D([]))
        return

    axis_x, axis_y = aligned_axes_3d(axis_u, axis_v, R2d)
    normal = np.cross(axis_x, axis_y)
    normal /= np.linalg.norm(normal) + 1e-12

    rr.log(
        f"{root}/axes",
        rr.LineStrips3D(
            [
                [origin, origin + size * axis_x],
                [origin, origin + size * axis_y],
                [origin, origin + size * normal],
            ],
            colors=[[255, 0, 0], [0, 180, 0], [0, 80, 255]],
            radii=0.01,
        ),
    )


def log_labeled_centers(rr, root, diagnostics, layout_roles, point_radius):
    accepted = [diag for diag in diagnostics if diag["accepted"]]
    if len(accepted) == 0:
        rr.log(f"{root}/centers", rr.Points2D(np.empty((0, 2))))
        return

    centers = np.array([diag["center"] for diag in accepted], dtype=np.float64)
    colors = np.array([color_for_cluster(diag["label"]) for diag in accepted], dtype=np.uint8)
    labels = []
    for diag in accepted:
        roles = "".join(layout_roles.get(diag["label"], []))
        prefix = roles if roles else f"c{diag['label']}"
        labels.append(f"{prefix} c{diag['label']} n={diag['num_inliers']}")

    rr.log(
        f"{root}/centers",
        rr.Points2D(centers, colors=colors, radii=point_radius * 4.0, labels=labels),
    )


def log_frames(rr, frames, point_radius, point_radius_3d):
    for root in [
        "board_2d/aligned",
        "board_2d/border",
        "board_2d/dbscan",
        "board_2d/limits",
        "board_2d/layout",
    ]:
        log_axes(rr, root)

    for frame_idx, frame in enumerate(frames):
        rr.set_time("frame", sequence=frame_idx)

        aligned = frame["points_2d_aligned"]
        inner_pts = frame["inner_pts"]
        border_pts = frame["border_pts"]
        labels = frame["inner_labels"]
        diagnostics = frame["diagnostics"]
        layout_roles = frame["layout_roles"]
        full_points = frame["full_points"]

        rr.log(
            "board_2d/aligned/points",
            rr.Points2D(
                aligned,
                colors=np.tile([160, 160, 160], (len(aligned), 1)),
                radii=point_radius,
            ),
            rr.AnyValues(filename=frame["filename"]),
        )
        rr.log(
            "board_2d/border/removed_border",
            rr.Points2D(
                border_pts,
                colors=np.tile([230, 25, 75], (len(border_pts), 1)),
                radii=point_radius,
            ),
            rr.AnyValues(filename=frame["filename"]),
        )
        rr.log(
            "board_2d/border/remaining_inner",
            rr.Points2D(
                inner_pts,
                colors=np.tile([60, 180, 75], (len(inner_pts), 1)),
                radii=point_radius,
            ),
            rr.AnyValues(filename=frame["filename"]),
        )
        rr.log(
            "board_2d/dbscan/points",
            rr.Points2D(
                inner_pts,
                colors=colors_for_labels(labels),
                radii=point_radius,
            ),
            rr.AnyValues(filename=frame["filename"], cluster_label=labels),
        )

        inlier_pts, inlier_colors = collect_points(diagnostics, "inlier_pts")
        outlier_pts, _ = collect_points(diagnostics, "outlier_pts")
        rr.log(
            "board_2d/limits/inliers",
            rr.Points2D(inlier_pts, colors=inlier_colors, radii=point_radius),
            rr.AnyValues(filename=frame["filename"]),
        )
        rr.log(
            "board_2d/limits/rejected_outliers",
            rr.Points2D(
                outlier_pts,
                colors=np.tile([255, 0, 0], (len(outlier_pts), 1)),
                radii=point_radius,
            ),
            rr.AnyValues(filename=frame["filename"]),
        )

        strips_known = []
        strips_accept = []
        strip_colors = []
        for diag in diagnostics:
            if not diag["accepted"]:
                continue
            strips_known.append(circle_strip(diag["center"], diag["known_radius"]))
            strips_accept.append(circle_strip(diag["center"], diag["accept_radius"]))
            strip_colors.append(color_for_cluster(diag["label"]))
        strip_colors = np.asarray(strip_colors, dtype=np.uint8).reshape(-1, 3)
        rr.log(
            "board_2d/limits/known_radius",
            rr.LineStrips2D(strips_known, colors=strip_colors, radii=0.003),
        )
        rr.log(
            "board_2d/limits/accept_radius",
            rr.LineStrips2D(strips_accept, colors=strip_colors, radii=0.006),
        )
        log_labeled_centers(rr, "board_2d/limits", diagnostics, layout_roles, point_radius)

        accepted_inliers = [diag["inlier_pts"] for diag in diagnostics if diag["accepted"] and len(diag["inlier_pts"]) > 0]
        if len(accepted_inliers) > 0:
            layout_points = np.concatenate(accepted_inliers, axis=0)
        else:
            layout_points = np.empty((0, 2), dtype=np.float64)
        rr.log(
            "board_2d/layout/accepted_points",
            rr.Points2D(
                layout_points,
                colors=np.tile([150, 150, 150], (len(layout_points), 1)),
                radii=point_radius,
            ),
            rr.AnyValues(filename=frame["filename"]),
        )
        log_labeled_centers(rr, "board_2d/layout", diagnostics, layout_roles, point_radius)

        num_clusters = len(set(labels)) - (1 if -1 in set(labels) else 0)
        num_accepted = sum(1 for diag in diagnostics if diag["accepted"])
        rr.log("stats/inner_points", rr.Scalars(len(inner_pts)))
        rr.log("stats/dbscan_clusters", rr.Scalars(num_clusters))
        rr.log("stats/accepted_clusters", rr.Scalars(num_accepted))

        rr.log(
            "world/original_clusters/full_points",
            rr.Points3D(
                full_points[:, :3],
                colors=np.tile([70, 70, 70], (len(full_points), 1)),
                radii=point_radius_3d,
            ),
            rr.AnyValues(filename=frame["filename"]),
        )

        raw_cluster_indices = frame["inner_indices"]
        rr.log(
            "world/original_clusters/raw_cluster_points",
            rr.Points3D(
                full_points[raw_cluster_indices, :3],
                colors=colors_for_labels(frame["inner_labels"]),
                radii=point_radius_3d * 1.25,
            ),
            rr.AnyValues(
                filename=frame["filename"],
                cluster_label=frame["inner_labels"],
            ),
        )

        original_inliers, original_inlier_colors, original_inlier_labels = collect_original_points(
            full_points,
            diagnostics,
            "inlier_indices",
        )
        rr.log(
            "world/original_clusters/cluster_inliers",
            rr.Points3D(
                original_inliers,
                colors=original_inlier_colors,
                radii=point_radius_3d * 1.5,
            ),
            rr.AnyValues(
                filename=frame["filename"],
                cluster_label=original_inlier_labels,
            ),
        )

        original_outliers, _, original_outlier_labels = collect_original_points(
            full_points,
            diagnostics,
            "outlier_indices",
        )
        rr.log(
            "world/original_clusters/rejected_cluster_outliers",
            rr.Points3D(
                original_outliers,
                colors=np.tile([255, 0, 0], (len(original_outliers), 1)),
                radii=point_radius_3d * 1.5,
            ),
            rr.AnyValues(
                filename=frame["filename"],
                cluster_label=original_outlier_labels,
            ),
        )

        centers_3d, center_colors, center_labels = accepted_centers_3d(diagnostics, layout_roles)
        rr.log(
            "world/original_clusters/centers",
            rr.Points3D(
                centers_3d,
                colors=center_colors,
                radii=point_radius_3d * 4.0,
                labels=center_labels,
            ),
            rr.AnyValues(filename=frame["filename"]),
        )

        known_strips_3d, known_strip_colors = circle_strips_3d(frame, "known_radius")
        accept_strips_3d, accept_strip_colors = circle_strips_3d(frame, "accept_radius")
        rr.log(
            "world/original_clusters/known_radius_circles",
            rr.LineStrips3D(known_strips_3d, colors=known_strip_colors, radii=0.008),
        )
        rr.log(
            "world/original_clusters/accept_radius_circles",
            rr.LineStrips3D(accept_strips_3d, colors=accept_strip_colors, radii=0.004),
        )
        log_axes_3d(
            rr,
            "world/original_clusters",
            frame["origin"],
            frame["axis_u"],
            frame["axis_v"],
            frame["R2d"],
        )


def main():
    args = parse_args()
    import_dependencies()

    frames = load_frames(args)
    if len(frames) == 0:
        print("No .npz files found.")
        return

    rr, rrb = import_rerun()
    rr.init("Board_2D_Cluster_Limits", spawn=True)
    send_blueprint(rr, rrb)
    log_frames(rr, frames, args.point_radius, args.point_radius_3d)
    print("Logged cluster limits and layout labels to Rerun.")


if __name__ == "__main__":
    main()
