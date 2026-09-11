import argparse
import os

try:
    import cluster2DpointsLimits as cluster_limits
except ImportError:
    from calibration_pipeline import cluster2DpointsLimits as cluster_limits


np = None
ROLE_ORDER = ("L", "R", "T", "B")
ROLE_COLORS = {
    "L": [255, 80, 80],
    "R": [80, 180, 255],
    "T": [80, 255, 120],
    "B": [255, 180, 60],
}


def import_dependencies():
    global np

    cluster_limits.import_dependencies()
    np = cluster_limits.np


def parse_int_or_none(value):
    if value is None:
        return None
    if value.lower() in ("none", "null"):
        return None
    return int(value)


def parse_float_or_none(value):
    if value is None:
        return None
    if value.lower() in ("none", "null"):
        return None
    return float(value)


def parse_args():
    parser = argparse.ArgumentParser(
        "Fit board pose in the LiDAR frame from labeled 3D circle centers"
    )
    parser.add_argument("--pc_dir", default=cluster_limits.PC_DIR)
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--stop", type=parse_int_or_none, default=-10)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--reflectivity_threshold", type=float, default=75.0)
    parser.add_argument("--border_width", type=float, default=0.04)
    parser.add_argument("--cluster_eps", type=float, default=0.05)
    parser.add_argument("--cluster_min_samples", type=int, default=4)
    parser.add_argument("--known_radius", type=float, default=0.12)
    parser.add_argument("--accept_radius", type=float, default=0.16)
    parser.add_argument("--min_cluster_points", type=int, default=10)
    parser.add_argument("--min_extent", type=float, default=0.04)
    parser.add_argument("--max_aspect_ratio", type=float, default=4.0)
    parser.add_argument("--horizontal_spacing", type=parse_float_or_none, default=0.6)
    parser.add_argument("--vertical_spacing", type=parse_float_or_none, default=0.6)
    parser.add_argument("--horizontal_offset", type=parse_float_or_none, default=None)
    parser.add_argument("--vertical_offset", type=parse_float_or_none, default=None)
    parser.add_argument("--rmse_tolerance", type=float, default=0.05)
    parser.add_argument("--distance_tolerance", type=float, default=0.05)
    parser.add_argument("--point_radius_3d", type=float, default=0.025)
    parser.add_argument("--center_radius_3d", type=float, default=0.08)
    parser.add_argument("--axis_size", type=float, default=0.45)
    parser.add_argument("--no_crop", action="store_true")
    parser.add_argument("--no_rerun", action="store_true")
    return parser.parse_args()


def make_extraction_args(args):
    return argparse.Namespace(
        pc_dir=args.pc_dir,
        start=args.start,
        stop=args.stop,
        step=args.step,
        reflectivity_threshold=args.reflectivity_threshold,
        border_width=args.border_width,
        cluster_eps=args.cluster_eps,
        cluster_min_samples=args.cluster_min_samples,
        known_radius=args.known_radius,
        accept_radius=args.accept_radius,
        min_cluster_points=args.min_cluster_points,
        min_extent=args.min_extent,
        max_aspect_ratio=args.max_aspect_ratio,
        point_radius=0.01,
        point_radius_3d=args.point_radius_3d,
        no_crop=args.no_crop,
    )


def extract_lrtb_centers(frame):
    diagnostics_by_label = {
        diag["label"]: diag
        for diag in frame["diagnostics"]
        if diag["accepted"] and "center_3d" in diag
    }

    role_to_diag = {}
    duplicate_roles = []
    for label, roles in frame["layout_roles"].items():
        diag = diagnostics_by_label.get(label)
        if diag is None:
            continue
        for role in roles:
            if role not in ROLE_ORDER:
                continue
            if role in role_to_diag:
                duplicate_roles.append(role)
            role_to_diag[role] = diag

    missing_roles = [role for role in ROLE_ORDER if role not in role_to_diag]
    if missing_roles:
        return None, {
            "ok": False,
            "reason": "missing_roles",
            "missing_roles": missing_roles,
        }
    if duplicate_roles:
        return None, {
            "ok": False,
            "reason": "duplicate_roles",
            "duplicate_roles": duplicate_roles,
        }

    labels = [role_to_diag[role]["label"] for role in ROLE_ORDER]
    if len(set(labels)) != len(labels):
        return None, {
            "ok": False,
            "reason": "same_cluster_has_multiple_roles",
            "labels": labels,
        }

    centers = np.array([role_to_diag[role]["center_3d"] for role in ROLE_ORDER])
    return {
        "roles": ROLE_ORDER,
        "centers": centers,
        "role_to_diag": role_to_diag,
        "labels": labels,
    }, {"ok": True}


def estimate_offsets_from_frames(frames, horizontal_offset, vertical_offset):
    lr_offsets = []
    tb_offsets = []

    for frame in frames:
        extracted, status = extract_lrtb_centers(frame)
        if not status["ok"]:
            continue

        centers = extracted["centers"]
        lr_offsets.append(0.5 * np.linalg.norm(centers[1] - centers[0]))
        tb_offsets.append(0.5 * np.linalg.norm(centers[2] - centers[3]))

    if horizontal_offset is None:
        if len(lr_offsets) == 0:
            raise SystemExit("Could not auto-estimate horizontal_offset from any valid frame.")
        horizontal_offset = float(np.median(lr_offsets))
        print(
            f"Auto horizontal_offset={horizontal_offset:.4f} m "
            "from median detected L-R spacing. Use measured board geometry for final validation."
        )

    if vertical_offset is None:
        if len(tb_offsets) == 0:
            raise SystemExit("Could not auto-estimate vertical_offset from any valid frame.")
        vertical_offset = float(np.median(tb_offsets))
        print(
            f"Auto vertical_offset={vertical_offset:.4f} m "
            "from median detected T-B spacing. Use measured board geometry for final validation."
        )

    return horizontal_offset, vertical_offset


def resolve_geometry_args(args):
    horizontal_offset = args.horizontal_offset
    vertical_offset = args.vertical_offset

    if args.horizontal_spacing is not None:
        if horizontal_offset is not None:
            raise SystemExit("Use only one of --horizontal_spacing or --horizontal_offset.")
        horizontal_offset = 0.5 * args.horizontal_spacing

    if args.vertical_spacing is not None:
        if vertical_offset is not None:
            raise SystemExit("Use only one of --vertical_spacing or --vertical_offset.")
        vertical_offset = 0.5 * args.vertical_spacing

    return horizontal_offset, vertical_offset


def make_board_model(horizontal_offset, vertical_offset):
    return np.array([
        [-horizontal_offset, 0.0, 0.0],
        [horizontal_offset, 0.0, 0.0],
        [0.0, vertical_offset, 0.0],
        [0.0, -vertical_offset, 0.0],
    ], dtype=np.float64)


def make_transform(R, t):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def estimate_rigid_transform_3d(src_points, dst_points):
    src = np.asarray(src_points, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst_points, dtype=np.float64).reshape(-1, 3)
    if src.shape != dst.shape:
        raise ValueError(f"Point shape mismatch: {src.shape} vs {dst.shape}")
    if len(src) < 3:
        raise ValueError("Need at least 3 point correspondences.")

    src_mean = np.mean(src, axis=0)
    dst_mean = np.mean(dst, axis=0)
    src_centered = src - src_mean
    dst_centered = dst - dst_mean

    H = src_centered.T @ dst_centered
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T

    t = dst_mean - R @ src_mean
    predicted = src @ R.T + t
    residual_vectors = predicted - dst
    residuals = np.linalg.norm(residual_vectors, axis=1)
    rmse = float(np.sqrt(np.mean(residuals ** 2)))

    return {
        "R": R,
        "t": t,
        "T": make_transform(R, t),
        "predicted_centers": predicted,
        "residual_vectors": residual_vectors,
        "residuals": residuals,
        "rmse": rmse,
    }


def pairwise_distance_checks(model_points, detected_points):
    checks = []
    pairs = [
        ("L-R", 0, 1),
        ("T-B", 2, 3),
        ("L-T", 0, 2),
        ("L-B", 0, 3),
        ("R-T", 1, 2),
        ("R-B", 1, 3),
    ]

    for name, i, j in pairs:
        model_distance = float(np.linalg.norm(model_points[j] - model_points[i]))
        detected_distance = float(np.linalg.norm(detected_points[j] - detected_points[i]))
        checks.append({
            "name": name,
            "model_m": model_distance,
            "detected_m": detected_distance,
            "error_m": detected_distance - model_distance,
            "abs_error_m": abs(detected_distance - model_distance),
        })

    return checks


def transform_points(points, R, t):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return points @ R.T + t


def circle_strip_model(center, radius, num_points=160):
    theta = np.linspace(0.0, 2.0 * np.pi, num_points)
    return np.column_stack([
        center[0] + radius * np.cos(theta),
        center[1] + radius * np.sin(theta),
        np.zeros_like(theta),
    ])


def model_circle_strips_lidar(model_points, pose, radius):
    strips = []
    for center in model_points:
        circle_B = circle_strip_model(center, radius)
        strips.append(transform_points(circle_B, pose["R"], pose["t"]))
    return strips


def board_axes_lidar(pose, axis_size):
    origin = pose["t"]
    R = pose["R"]
    return [
        [origin, origin + axis_size * R[:, 0]],
        [origin, origin + axis_size * R[:, 1]],
        [origin, origin + axis_size * R[:, 2]],
    ]


def summarize_pose(filename, result):
    if not result["valid_detection"]:
        print(f"{filename}: INVALID detection={result['reason']}")
        return

    status = "OK" if result["accepted"] else "CHECK"
    errors = ", ".join(
        f"{check['name']}={check['error_m'] * 1000.0:+.1f}mm"
        for check in result["distance_checks"]
    )
    print(
        f"{filename}: {status} rmse={result['rmse'] * 1000.0:.1f}mm "
        f"max_dist_err={result['max_distance_error'] * 1000.0:.1f}mm "
        f"t=[{result['t'][0]:.3f}, {result['t'][1]:.3f}, {result['t'][2]:.3f}] "
        f"{errors}"
    )


def fit_frame_pose(frame, model_points, args):
    extracted, status = extract_lrtb_centers(frame)
    if not status["ok"]:
        return {
            "valid_detection": False,
            "reason": status["reason"],
            "status": status,
        }

    detected_points = extracted["centers"]
    pose = estimate_rigid_transform_3d(model_points, detected_points)
    distance_checks = pairwise_distance_checks(model_points, detected_points)
    max_distance_error = max(check["abs_error_m"] for check in distance_checks)
    accepted = (
        pose["rmse"] <= args.rmse_tolerance and
        max_distance_error <= args.distance_tolerance
    )

    return {
        "valid_detection": True,
        "accepted": accepted,
        "roles": extracted["roles"],
        "labels": extracted["labels"],
        "role_to_diag": extracted["role_to_diag"],
        "detected_centers": detected_points,
        "model_points": model_points,
        "predicted_centers": pose["predicted_centers"],
        "R": pose["R"],
        "t": pose["t"],
        "T": pose["T"],
        "rmse": pose["rmse"],
        "residuals": pose["residuals"],
        "residual_vectors": pose["residual_vectors"],
        "distance_checks": distance_checks,
        "max_distance_error": max_distance_error,
    }


def fit_all_frames(frames, model_points, args):
    results = []
    for frame in frames:
        result = fit_frame_pose(frame, model_points, args)
        frame["pose_result"] = result
        results.append(result)
        summarize_pose(frame["filename"], result)
    return results


def send_blueprint(rr, rrb):
    blueprint = rrb.Blueprint(
        rrb.Vertical(
            rrb.Spatial3DView(name="Board pose fit", origin="world/board_pose"),
            rrb.Horizontal(
                rrb.TimeSeriesView(name="Pose RMSE", origin="stats/rmse_m"),
                rrb.TimeSeriesView(name="Max distance error", origin="stats/max_distance_error_m"),
                rrb.TimeSeriesView(name="Accepted frames", origin="stats/accepted"),
            ),
        ),
        auto_views=False,
    )
    rr.send_blueprint(blueprint)


def role_colors():
    return np.array([ROLE_COLORS[role] for role in ROLE_ORDER], dtype=np.uint8)


def log_empty_pose(rr):
    root = "world/board_pose"
    rr.log(f"{root}/detected_centers", rr.Points3D(np.empty((0, 3))))
    rr.log(f"{root}/fitted_model_centers", rr.Points3D(np.empty((0, 3))))
    rr.log(f"{root}/residuals", rr.LineStrips3D([]))
    rr.log(f"{root}/model_cross", rr.LineStrips3D([]))
    rr.log(f"{root}/model_circle_outlines", rr.LineStrips3D([]))
    rr.log(f"{root}/board_axes", rr.LineStrips3D([]))


def log_pose_frame(rr, frame, args):
    root = "world/board_pose"
    result = frame["pose_result"]
    full_points = frame["full_points"]
    diagnostics = frame["diagnostics"]

    rr.log(
        f"{root}/full_points",
        rr.Points3D(
            full_points[:, :3],
            colors=np.tile([70, 70, 70], (len(full_points), 1)),
            radii=args.point_radius_3d,
        ),
        rr.AnyValues(filename=frame["filename"]),
    )

    inliers, colors, labels = cluster_limits.collect_original_points(
        full_points,
        diagnostics,
        "inlier_indices",
    )
    rr.log(
        f"{root}/cluster_inliers",
        rr.Points3D(
            inliers,
            colors=colors,
            radii=args.point_radius_3d * 1.5,
            labels=[f"c{label}" for label in labels],
        ),
    )

    if not result["valid_detection"]:
        log_empty_pose(rr)
        rr.log("stats/rmse_m", rr.Scalars(float("nan")))
        rr.log("stats/max_distance_error_m", rr.Scalars(float("nan")))
        rr.log("stats/accepted", rr.Scalars(0.0))
        return

    detected = result["detected_centers"]
    predicted = result["predicted_centers"]
    labels = [
        f"{role} det res={residual * 1000.0:.1f}mm"
        for role, residual in zip(ROLE_ORDER, result["residuals"])
    ]

    rr.log(
        f"{root}/detected_centers",
        rr.Points3D(
            detected,
            colors=role_colors(),
            radii=args.center_radius_3d,
            labels=labels,
        ),
        rr.AnyValues(filename=frame["filename"]),
    )
    rr.log(
        f"{root}/fitted_model_centers",
        rr.Points3D(
            predicted,
            colors=np.tile([255, 255, 0], (len(predicted), 1)),
            radii=args.center_radius_3d * 0.65,
            labels=[f"{role} fit" for role in ROLE_ORDER],
        ),
    )

    residual_lines = [[predicted[i], detected[i]] for i in range(len(predicted))]
    residual_color = [0, 255, 0] if result["accepted"] else [255, 0, 0]
    rr.log(
        f"{root}/residuals",
        rr.LineStrips3D(
            residual_lines,
            colors=np.tile(residual_color, (len(residual_lines), 1)),
            radii=0.006,
        ),
    )
    rr.log(
        f"{root}/model_cross",
        rr.LineStrips3D(
            [[predicted[0], predicted[1]], [predicted[2], predicted[3]]],
            colors=[[255, 255, 255], [255, 255, 255]],
            radii=0.01,
        ),
    )
    rr.log(
        f"{root}/model_circle_outlines",
        rr.LineStrips3D(
            model_circle_strips_lidar(result["model_points"], result, args.known_radius),
            colors=role_colors(),
            radii=0.008,
        ),
    )
    rr.log(
        f"{root}/board_axes",
        rr.LineStrips3D(
            board_axes_lidar(result, args.axis_size),
            colors=[[255, 0, 0], [0, 220, 0], [0, 80, 255]],
            radii=0.012,
        ),
    )

    rr.log("stats/rmse_m", rr.Scalars(result["rmse"]))
    rr.log("stats/max_distance_error_m", rr.Scalars(result["max_distance_error"]))
    rr.log("stats/accepted", rr.Scalars(1.0 if result["accepted"] else 0.0))
    for check in result["distance_checks"]:
        key = check["name"].lower().replace("-", "_")
        rr.log(f"stats/{key}_distance_error_m", rr.Scalars(check["error_m"]))


def log_rerun(frames, args):
    rr, rrb = cluster_limits.import_rerun()
    rr.init("Fit_Board_Pose_3D", spawn=True)
    send_blueprint(rr, rrb)

    for frame_idx, frame in enumerate(frames):
        rr.set_time("frame", sequence=frame_idx)
        log_pose_frame(rr, frame, args)

    print("Logged board pose fits to Rerun.")


def print_final_summary(results, horizontal_offset, vertical_offset):
    valid = [result for result in results if result.get("valid_detection")]
    accepted = [result for result in valid if result.get("accepted")]
    print("")
    print("Board model:")
    print(f"  horizontal_offset={horizontal_offset:.4f} m, L-R spacing={2.0 * horizontal_offset:.4f} m")
    print(f"  vertical_offset={vertical_offset:.4f} m, T-B spacing={2.0 * vertical_offset:.4f} m")
    print("")
    print(f"Frames with valid L/R/T/B detections: {len(valid)} / {len(results)}")
    print(f"Frames passing tolerances: {len(accepted)} / {len(results)}")

    if accepted:
        rmses = np.array([result["rmse"] for result in accepted])
        max_errors = np.array([result["max_distance_error"] for result in accepted])
        print(
            f"Accepted RMSE median={np.median(rmses) * 1000.0:.1f}mm, "
            f"max={np.max(rmses) * 1000.0:.1f}mm"
        )
        print(
            f"Accepted max distance error median={np.median(max_errors) * 1000.0:.1f}mm, "
            f"max={np.max(max_errors) * 1000.0:.1f}mm"
        )


def main():
    args = parse_args()
    import_dependencies()

    frames = cluster_limits.load_frames(make_extraction_args(args))
    if len(frames) == 0:
        print("No .npz files found.")
        return

    horizontal_offset, vertical_offset = resolve_geometry_args(args)
    horizontal_offset, vertical_offset = estimate_offsets_from_frames(
        frames,
        horizontal_offset,
        vertical_offset,
    )
    model_points = make_board_model(horizontal_offset, vertical_offset)

    results = fit_all_frames(frames, model_points, args)
    print_final_summary(results, horizontal_offset, vertical_offset)

    if not args.no_rerun:
        log_rerun(frames, args)


if __name__ == "__main__":
    main()
