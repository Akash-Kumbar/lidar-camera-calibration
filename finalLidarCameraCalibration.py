import argparse
import json
import os

try:
    import cluster2DpointsLimits as cluster_limits
    import fitBoardPose3D as lidar_stage
    import imageStuff as image_stage
except ImportError:
    from calibration_pipeline import cluster2DpointsLimits as cluster_limits
    from calibration_pipeline import fitBoardPose3D as lidar_stage
    from calibration_pipeline import imageStuff as image_stage


np = None
cv2 = None
least_squares = None
Rotation = None

ROLE_ORDER = ("L", "R", "T", "B")
ROLE_COLORS = {
    "L": [255, 80, 80],
    "R": [80, 180, 255],
    "T": [80, 255, 120],
    "B": [255, 180, 60],
}


def import_dependencies():
    global np, cv2, least_squares, Rotation

    try:
        import numpy as _np
        import cv2 as _cv2
        from scipy.optimize import least_squares as _least_squares
        from scipy.spatial.transform import Rotation as _Rotation
    except ImportError as exc:
        raise SystemExit(
            "NumPy, OpenCV, scikit-learn, and SciPy are required. "
            "Use the same calibration environment as the previous scripts."
        ) from exc

    np = _np
    cv2 = _cv2
    least_squares = _least_squares
    Rotation = _Rotation

    lidar_stage.import_dependencies()
    image_stage.import_dependencies()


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
    parser = argparse.ArgumentParser("Final LiDAR-camera extrinsic calibration")
    parser.add_argument("--pc_dir", default=cluster_limits.PC_DIR)
    parser.add_argument("--image_dir", default=image_stage.IMAGE_DIR)
    parser.add_argument("--intrinsics_json", default=image_stage.INTRINSICS_JSON)
    parser.add_argument("--camera", default="forward")
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--stop", type=parse_int_or_none, default=-10)
    parser.add_argument("--step", type=int, default=1)

    parser.add_argument("--board_size", type=float, default=0.96)
    parser.add_argument("--horizontal_spacing", type=parse_float_or_none, default=0.6)
    parser.add_argument("--vertical_spacing", type=parse_float_or_none, default=0.6)
    parser.add_argument("--reflective_center_x", type=parse_float_or_none, default=None)
    parser.add_argument("--reflective_center_y", type=parse_float_or_none, default=None)

    parser.add_argument("--reflectivity_threshold", type=float, default=75.0)
    parser.add_argument("--border_width", type=float, default=0.04)
    parser.add_argument("--cluster_eps", type=float, default=0.05)
    parser.add_argument("--cluster_min_samples", type=int, default=4)
    parser.add_argument("--known_radius", type=float, default=0.12)
    parser.add_argument("--accept_radius", type=float, default=0.16)
    parser.add_argument("--min_cluster_points", type=int, default=10)
    parser.add_argument("--min_extent", type=float, default=0.04)
    parser.add_argument("--max_aspect_ratio", type=float, default=4.0)
    parser.add_argument("--no_crop", action="store_true")

    parser.add_argument("--min_charuco_corners", type=int, default=8)
    parser.add_argument("--lidar_rmse_tolerance", type=float, default=0.02)
    parser.add_argument("--lidar_distance_tolerance", type=float, default=0.04)
    parser.add_argument("--image_rmse_tolerance", type=float, default=1.5)
    parser.add_argument("--ransac_reprojection_error", type=float, default=8.0)
    parser.add_argument("--ransac_iterations", type=int, default=2000)
    parser.add_argument("--final_inlier_threshold", type=float, default=6.0)
    parser.add_argument("--robust_f_scale", type=float, default=3.0)
    parser.add_argument("--max_nfev", type=int, default=200)
    parser.add_argument("--quiet_optimizer", action="store_true")

    parser.add_argument("--axis_length", type=float, default=0.25)
    parser.add_argument("--point_radius", type=float, default=5.0)
    parser.add_argument("--line_radius", type=float, default=2.0)
    parser.add_argument(
        "--residual_vector_scale",
        type=float,
        default=8.0,
        help="Scale factor for residual arrows in the diagnostic vector-field views.",
    )
    parser.add_argument("--no_rerun", action="store_true")
    parser.add_argument("--output_json", default=None)
    parser.add_argument("--output_npz", default="calibrated_outs/camera_lidar_extrinsics_fresh.npz")
    return parser.parse_args()


def make_lidar_args(args):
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
        horizontal_spacing=args.horizontal_spacing,
        vertical_spacing=args.vertical_spacing,
        horizontal_offset=None,
        vertical_offset=None,
        rmse_tolerance=args.lidar_rmse_tolerance,
        distance_tolerance=args.lidar_distance_tolerance,
        point_radius_3d=0.025,
        center_radius_3d=0.08,
        axis_size=0.45,
        no_crop=args.no_crop,
        no_rerun=True,
    )


def list_files_by_stem(directory, exts):
    files = {}
    for filename in sorted(os.listdir(directory)):
        stem, ext = os.path.splitext(filename)
        if ext.lower() in exts:
            files[stem] = os.path.join(directory, filename)
    return files


def selected_stems(args):
    pc_files = list_files_by_stem(args.pc_dir, {".npz"})
    image_files = list_files_by_stem(args.image_dir, {".png", ".jpg", ".jpeg"})
    common = sorted(set(pc_files) & set(image_files))
    return common[args.start:args.stop:args.step], pc_files, image_files


def make_reflective_model_lidar(args):
    hx = 0.5 * args.horizontal_spacing
    vy = 0.5 * args.vertical_spacing
    return np.array([
        [-hx, 0.0, 0.0],
        [hx, 0.0, 0.0],
        [0.0, vy, 0.0],
        [0.0, -vy, 0.0],
    ], dtype=np.float64)


def make_reflective_points_charuco(args, square_length, board_size, board_grid_size):
    printed_width = board_grid_size[0] * square_length
    printed_height = board_grid_size[1] * square_length
    margin_x = 0.5 * (board_size - printed_width)
    margin_y = 0.5 * (board_size - printed_height)

    center_x = args.reflective_center_x
    center_y = args.reflective_center_y
    if center_x is None:
        center_x = 0.5 * board_size - margin_x
    if center_y is None:
        center_y = 0.5 * board_size - margin_y

    hx = 0.5 * args.horizontal_spacing
    vy = 0.5 * args.vertical_spacing

    points = np.array([
        [center_x - hx, center_y, 0.0],
        [center_x + hx, center_y, 0.0],
        [center_x, center_y - vy, 0.0],
        [center_x, center_y + vy, 0.0],
    ], dtype=np.float64)

    return points, {
        "printed_width_m": printed_width,
        "printed_height_m": printed_height,
        "margin_x_m": margin_x,
        "margin_y_m": margin_y,
        "center_x_m": center_x,
        "center_y_m": center_y,
    }


def make_T_charuco_reflective(args, square_length, board_size, board_grid_size):
    _, meta = make_reflective_points_charuco(args, square_length, board_size, board_grid_size)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [meta["center_x_m"], meta["center_y_m"], 0.0]
    return T


def invert_transform(T):
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    out = np.eye(4, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def transform_points(points, R, t):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return points @ R.T + t


def project_points(points_lidar, rvec, tvec, camera_matrix, dist_coeffs):
    projected, _ = cv2.projectPoints(
        np.asarray(points_lidar, dtype=np.float64).reshape(-1, 3),
        np.asarray(rvec, dtype=np.float64).reshape(3, 1),
        np.asarray(tvec, dtype=np.float64).reshape(3, 1),
        camera_matrix,
        dist_coeffs,
    )
    return projected.reshape(-1, 2)


def params_to_rt(params):
    params = np.asarray(params, dtype=np.float64).reshape(6)
    rvec = params[:3]
    tvec = params[3:6]
    R, _ = cv2.Rodrigues(rvec)
    return rvec, tvec, R


def rt_to_params(R, t):
    rvec, _ = cv2.Rodrigues(np.asarray(R, dtype=np.float64).reshape(3, 3))
    return np.r_[rvec.reshape(3), np.asarray(t, dtype=np.float64).reshape(3)]


def params_to_transform(params):
    rvec, tvec, R = params_to_rt(params)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = tvec
    return T


def reprojection_errors(params, points_lidar, target_pixels, camera_matrix, dist_coeffs):
    rvec, tvec, _ = params_to_rt(params)
    projected = project_points(points_lidar, rvec, tvec, camera_matrix, dist_coeffs)
    residuals = projected - target_pixels
    errors = np.linalg.norm(residuals, axis=1)
    return projected, residuals, errors


def residual_vector(params, points_lidar, target_pixels, camera_matrix, dist_coeffs):
    _, residuals, _ = reprojection_errors(
        params,
        points_lidar,
        target_pixels,
        camera_matrix,
        dist_coeffs,
    )
    return residuals.reshape(-1)


def error_stats(errors):
    errors = np.asarray(errors, dtype=np.float64)
    if len(errors) == 0:
        return {"rmse": float("nan"), "mean": float("nan"), "median": float("nan"), "max": float("nan")}
    return {
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "mean": float(np.mean(errors)),
        "median": float(np.median(errors)),
        "max": float(np.max(errors)),
    }


def print_stats(name, errors, mask=None):
    if mask is not None:
        errors = errors[mask]
    stats = error_stats(errors)
    print(
        f"{name:<28} n={len(errors):4d} "
        f"rmse={stats['rmse']:7.3f}px mean={stats['mean']:7.3f}px "
        f"median={stats['median']:7.3f}px max={stats['max']:7.3f}px"
    )


def print_matrix(name, T):
    print(name)
    for row in T:
        print("  " + " ".join(f"{value: .9f}" for value in row))


def load_lidar_frames(args, stems):
    lidar_args = make_lidar_args(args)
    all_frames = cluster_limits.load_frames(lidar_stage.make_extraction_args(lidar_args))
    wanted = set(stems)
    return {
        os.path.splitext(frame["filename"])[0]: frame
        for frame in all_frames
        if os.path.splitext(frame["filename"])[0] in wanted
    }


def detect_images(args, stems, image_files, board, detector, camera_matrix, dist_coeffs):
    detections = {}
    for stem in stems:
        path = image_files[stem]
        detection = image_stage.detect_pose_for_image(
            path,
            board,
            detector,
            camera_matrix,
            dist_coeffs,
            args.min_charuco_corners,
        )
        detections[stem] = detection
        image_stage.print_detection_summary(path, detection)
    return detections


def fit_lidar_poses(args, lidar_frames, model_points):
    lidar_args = make_lidar_args(args)
    results = {}
    for stem, frame in lidar_frames.items():
        result = lidar_stage.fit_frame_pose(frame, model_points, lidar_args)
        frame["pose_result"] = result
        lidar_stage.summarize_pose(frame["filename"], result)
        results[stem] = result
    return results


def target_pixels_from_charuco_pose(reflective_points_charuco, detection, camera_matrix, dist_coeffs):
    pixels, _ = cv2.projectPoints(
        reflective_points_charuco,
        detection["rvec"].reshape(3, 1),
        detection["tvec"].reshape(3, 1),
        camera_matrix,
        dist_coeffs,
    )
    return pixels.reshape(-1, 2)


def target_points_camera_from_charuco_pose(reflective_points_charuco, detection):
    R = detection["T_camera_charuco"][:3, :3]
    t = detection["T_camera_charuco"][:3, 3]
    return transform_points(reflective_points_charuco, R, t)


def collect_correspondences(
    args,
    stems,
    image_files,
    lidar_frames,
    lidar_results,
    image_detections,
    reflective_points_charuco,
    camera_matrix,
    dist_coeffs,
):
    pairs = []
    points_lidar = []
    target_pixels = []
    frame_indices = []
    roles = []

    print("")
    print("=== Frame acceptance ===")
    for stem in stems:
        lidar_result = lidar_results.get(stem)
        image_detection = image_detections.get(stem)
        reasons = []

        if lidar_result is None or not lidar_result.get("valid_detection"):
            reasons.append("lidar_missing")
        elif not lidar_result.get("accepted"):
            reasons.append(
                f"lidar_rmse={lidar_result['rmse'] * 1000.0:.1f}mm "
                f"max_dist={lidar_result['max_distance_error'] * 1000.0:.1f}mm"
            )

        if image_detection is None or not image_detection.get("pose_success"):
            reasons.append("image_missing")
        elif image_detection["reprojection_rmse_px"] > args.image_rmse_tolerance:
            reasons.append(f"image_rmse={image_detection['reprojection_rmse_px']:.2f}px")

        if reasons:
            print(f"{stem}: SKIP " + "; ".join(reasons))
            continue

        pixels = target_pixels_from_charuco_pose(
            reflective_points_charuco,
            image_detection,
            camera_matrix,
            dist_coeffs,
        )
        target_cam = target_points_camera_from_charuco_pose(
            reflective_points_charuco,
            image_detection,
        )

        pair = {
            "stem": stem,
            "image_path": image_files[stem],
            "lidar_frame": lidar_frames[stem],
            "lidar_result": lidar_result,
            "image_detection": image_detection,
            "lidar_centers": lidar_result["detected_centers"],
            "target_pixels": pixels,
            "target_centers_camera": target_cam,
            "frame_index": len(pairs),
        }
        pairs.append(pair)

        points_lidar.append(pair["lidar_centers"])
        target_pixels.append(pixels)
        frame_indices.extend([pair["frame_index"]] * len(ROLE_ORDER))
        roles.extend(ROLE_ORDER)

        print(
            f"{stem}: USE lidar_rmse={lidar_result['rmse'] * 1000.0:.1f}mm "
            f"lidar_max_dist={lidar_result['max_distance_error'] * 1000.0:.1f}mm "
            f"image_rmse={image_detection['reprojection_rmse_px']:.3f}px"
        )

    if not pairs:
        raise SystemExit("No paired frames survived the LiDAR/image quality filters.")

    return {
        "pairs": pairs,
        "points_lidar": np.concatenate(points_lidar, axis=0),
        "target_pixels": np.concatenate(target_pixels, axis=0),
        "frame_indices": np.asarray(frame_indices, dtype=np.int64),
        "roles": roles,
    }


def solve_pnp_initial(points_lidar, target_pixels, camera_matrix, dist_coeffs, args):
    print("")
    print("=== Initial estimate: solvePnPRansac ===")
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        objectPoints=points_lidar.reshape(-1, 1, 3),
        imagePoints=target_pixels.reshape(-1, 1, 2),
        cameraMatrix=camera_matrix,
        distCoeffs=dist_coeffs,
        iterationsCount=args.ransac_iterations,
        reprojectionError=args.ransac_reprojection_error,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )

    if not success:
        print("solvePnPRansac failed; trying plain solvePnP(EPNP).")
        success, rvec, tvec = cv2.solvePnP(
            points_lidar.reshape(-1, 1, 3),
            target_pixels.reshape(-1, 1, 2),
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_EPNP,
        )
        inliers = None

    if not success:
        raise SystemExit("Could not initialize LiDAR-camera extrinsic with solvePnP.")

    params = np.r_[rvec.reshape(3), tvec.reshape(3)]
    _, _, errors = reprojection_errors(params, points_lidar, target_pixels, camera_matrix, dist_coeffs)
    print_stats("PnP all points", errors)
    if inliers is not None:
        mask = np.zeros(len(points_lidar), dtype=bool)
        mask[inliers.flatten()] = True
        print_stats("PnP RANSAC inliers", errors, mask=mask)
        print(f"RANSAC inliers: {np.sum(mask)} / {len(mask)}")
    else:
        mask = np.ones(len(points_lidar), dtype=bool)

    return {
        "name": "pnp_ransac",
        "params": params,
        "inlier_mask": mask,
    }


def pose_pair_initial(pairs, T_charuco_reflective):
    rotations = []
    translations = []
    candidates = []

    for pair in pairs:
        T_camera_charuco = pair["image_detection"]["T_camera_charuco"]
        T_camera_reflective = T_camera_charuco @ T_charuco_reflective
        T_lidar_reflective = pair["lidar_result"]["T"]
        T_camera_lidar = T_camera_reflective @ invert_transform(T_lidar_reflective)
        candidates.append(T_camera_lidar)
        rotations.append(T_camera_lidar[:3, :3])
        translations.append(T_camera_lidar[:3, 3])

    if len(candidates) == 0:
        return None

    R_mean = Rotation.from_matrix(np.asarray(rotations)).mean().as_matrix()
    t_median = np.median(np.asarray(translations), axis=0)
    return {
        "name": "pose_pair_mean",
        "params": rt_to_params(R_mean, t_median),
        "candidate_transforms": candidates,
    }


def optimize_from_initial(name, params0, points_lidar, target_pixels, camera_matrix, dist_coeffs, args):
    print("")
    print(f"=== Robust optimization from {name} ===")
    _, _, start_errors = reprojection_errors(
        params0,
        points_lidar,
        target_pixels,
        camera_matrix,
        dist_coeffs,
    )
    print_stats("start", start_errors)

    verbose = 0 if args.quiet_optimizer else 2
    robust = least_squares(
        residual_vector,
        params0,
        args=(points_lidar, target_pixels, camera_matrix, dist_coeffs),
        loss="soft_l1",
        f_scale=args.robust_f_scale,
        max_nfev=args.max_nfev,
        verbose=verbose,
    )
    _, _, robust_errors = reprojection_errors(
        robust.x,
        points_lidar,
        target_pixels,
        camera_matrix,
        dist_coeffs,
    )
    print_stats("robust all", robust_errors)

    inlier_mask = robust_errors <= args.final_inlier_threshold
    if np.sum(inlier_mask) < max(8, len(ROLE_ORDER)):
        print("Too few final inliers after thresholding; keeping all points for final refinement.")
        inlier_mask = np.ones(len(points_lidar), dtype=bool)
    else:
        print(f"Final inliers after {args.final_inlier_threshold:.1f}px cut: {np.sum(inlier_mask)} / {len(inlier_mask)}")

    final = least_squares(
        residual_vector,
        robust.x,
        args=(
            points_lidar[inlier_mask],
            target_pixels[inlier_mask],
            camera_matrix,
            dist_coeffs,
        ),
        loss="linear",
        max_nfev=args.max_nfev,
        verbose=verbose,
    )
    _, _, all_errors = reprojection_errors(
        final.x,
        points_lidar,
        target_pixels,
        camera_matrix,
        dist_coeffs,
    )
    print_stats("final all", all_errors)
    print_stats("final inliers", all_errors, mask=inlier_mask)

    return {
        "name": name,
        "params": final.x,
        "inlier_mask": inlier_mask,
        "all_errors": all_errors,
        "inlier_stats": error_stats(all_errors[inlier_mask]),
        "all_stats": error_stats(all_errors),
        "robust_result": robust,
        "final_result": final,
    }


def optimize_extrinsic(correspondences, camera_matrix, dist_coeffs, pairs, T_charuco_reflective, args):
    points_lidar = correspondences["points_lidar"]
    target_pixels = correspondences["target_pixels"]

    initializers = [solve_pnp_initial(points_lidar, target_pixels, camera_matrix, dist_coeffs, args)]
    pose_init = pose_pair_initial(pairs, T_charuco_reflective)
    if pose_init is not None:
        _, _, pose_errors = reprojection_errors(
            pose_init["params"],
            points_lidar,
            target_pixels,
            camera_matrix,
            dist_coeffs,
        )
        print("")
        print("=== Initial estimate: pose-pair mean ===")
        print_stats("pose-pair all points", pose_errors)
        initializers.append(pose_init)

    optimized = []
    for initializer in initializers:
        optimized.append(
            optimize_from_initial(
                initializer["name"],
                initializer["params"],
                points_lidar,
                target_pixels,
                camera_matrix,
                dist_coeffs,
                args,
            )
        )

    best = min(optimized, key=lambda item: item["inlier_stats"]["rmse"])
    print("")
    print(f"=== Selected solution: {best['name']} ===")
    print_stats("selected all", best["all_errors"])
    print_stats("selected inliers", best["all_errors"], mask=best["inlier_mask"])
    print_matrix("T_camera_lidar:", params_to_transform(best["params"]))
    return best, optimized


def per_frame_error_table(correspondences, solution):
    print("")
    print("=== Per-frame reprojection error ===")
    errors = solution["all_errors"]
    inliers = solution["inlier_mask"]
    frame_indices = correspondences["frame_indices"]
    pairs = correspondences["pairs"]

    for pair in pairs:
        mask = frame_indices == pair["frame_index"]
        stats = error_stats(errors[mask])
        used = int(np.sum(inliers[mask]))
        print(
            f"{pair['stem']}: rmse={stats['rmse']:6.3f}px "
            f"median={stats['median']:6.3f}px max={stats['max']:6.3f}px "
            f"used={used}/{np.sum(mask)}"
        )


def pose_pair_sanity(pairs, T_charuco_reflective, solution):
    print("")
    print("=== Pose-pair sanity check against final T_camera_lidar ===")
    T_final = params_to_transform(solution["params"])
    rotation_errors = []
    translation_errors = []

    for pair in pairs:
        T_camera_reflective = pair["image_detection"]["T_camera_charuco"] @ T_charuco_reflective
        T_frame = T_camera_reflective @ invert_transform(pair["lidar_result"]["T"])
        R_delta = T_frame[:3, :3] @ T_final[:3, :3].T
        angle = Rotation.from_matrix(R_delta).magnitude()
        translation = np.linalg.norm(T_frame[:3, 3] - T_final[:3, 3])
        rotation_errors.append(angle)
        translation_errors.append(translation)
        print(
            f"{pair['stem']}: rot_delta={np.rad2deg(angle):6.2f}deg "
            f"trans_delta={translation * 1000.0:7.1f}mm"
        )

    if rotation_errors:
        print(
            f"Pose-pair median delta: rot={np.rad2deg(np.median(rotation_errors)):.2f}deg, "
            f"trans={np.median(translation_errors) * 1000.0:.1f}mm"
        )


def role_colors():
    return np.asarray([ROLE_COLORS[role] for role in ROLE_ORDER], dtype=np.uint8)


def make_overlay_image(image_rgb, target_pixels, projected_pixels, errors):
    overlay = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    colors = role_colors()

    for i, role in enumerate(ROLE_ORDER):
        target = tuple(np.round(target_pixels[i]).astype(int))
        projected = tuple(np.round(projected_pixels[i]).astype(int))
        color = tuple(int(v) for v in colors[i][::-1])
        cv2.circle(overlay, target, 8, color, 2)
        cv2.circle(overlay, projected, 5, (0, 255, 255), -1)
        cv2.line(overlay, target, projected, (255, 255, 255), 2)
        cv2.putText(
            overlay,
            f"{role}:{errors[i]:.1f}px",
            (target[0] + 8, target[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)


def residual_magnitude_colors(errors, inlier_mask=None):
    errors = np.asarray(errors, dtype=np.float64).reshape(-1)
    if len(errors) == 0:
        return np.empty((0, 3), dtype=np.uint8)

    hi = np.percentile(errors, 95)
    if not np.isfinite(hi) or hi <= 1e-9:
        hi = max(float(np.max(errors)), 1.0)

    value = np.clip(errors / hi, 0.0, 1.0)
    colors = np.column_stack([
        255.0 * value,
        255.0 * (1.0 - value),
        60.0 * (1.0 - value),
    ]).astype(np.uint8)

    if inlier_mask is not None:
        inlier_mask = np.asarray(inlier_mask, dtype=bool).reshape(-1)
        if len(inlier_mask) == len(colors):
            colors[~inlier_mask] = np.array([255, 70, 70], dtype=np.uint8)

    return colors


def make_residual_vector_image(
    image_shape,
    target_pixels,
    projected_pixels,
    errors,
    inlier_mask,
    vector_scale,
    title,
):
    height, width = image_shape[:2]
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)

    for x in range(0, width, 256):
        cv2.line(canvas, (x, 0), (x, height - 1), (45, 45, 45), 1)
    for y in range(0, height, 256):
        cv2.line(canvas, (0, y), (width - 1, y), (45, 45, 45), 1)
    cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), (90, 90, 90), 2)

    colors_rgb = residual_magnitude_colors(errors, inlier_mask)
    colors_bgr = colors_rgb[:, ::-1] if len(colors_rgb) else colors_rgb
    target_pixels = np.asarray(target_pixels, dtype=np.float64).reshape(-1, 2)
    projected_pixels = np.asarray(projected_pixels, dtype=np.float64).reshape(-1, 2)

    for target, projected, color_bgr in zip(target_pixels, projected_pixels, colors_bgr):
        if not np.isfinite(target).all() or not np.isfinite(projected).all():
            continue

        arrow_end = target + vector_scale * (projected - target)
        target_i = tuple(np.round(target).astype(int))
        arrow_end_i = tuple(np.round(arrow_end).astype(int))
        color = tuple(int(v) for v in color_bgr)

        cv2.arrowedLine(
            canvas,
            target_i,
            arrow_end_i,
            color,
            2,
            cv2.LINE_AA,
            tipLength=0.25,
        )
        cv2.circle(canvas, target_i, 4, (245, 245, 245), -1, cv2.LINE_AA)

    cv2.putText(
        canvas,
        f"{title} | arrows: target -> projected | scale={vector_scale:.1f}x",
        (24, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (235, 235, 235),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "green=lower error, red=higher/outlier",
        (24, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (190, 190, 190),
        2,
        cv2.LINE_AA,
    )

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def scaled_residual_segments(target_pixels, projected_pixels, vector_scale):
    target_pixels = np.asarray(target_pixels, dtype=np.float64).reshape(-1, 2)
    projected_pixels = np.asarray(projected_pixels, dtype=np.float64).reshape(-1, 2)
    scaled_projected = target_pixels + vector_scale * (projected_pixels - target_pixels)
    return [
        [target, scaled]
        for target, scaled in zip(target_pixels, scaled_projected)
        if np.isfinite(target).all() and np.isfinite(scaled).all()
    ]


def scaled_residual_heads(target_pixels, projected_pixels, vector_scale):
    target_pixels = np.asarray(target_pixels, dtype=np.float64).reshape(-1, 2)
    projected_pixels = np.asarray(projected_pixels, dtype=np.float64).reshape(-1, 2)
    scaled_projected = target_pixels + vector_scale * (projected_pixels - target_pixels)
    return scaled_projected[np.isfinite(scaled_projected).all(axis=1)]


def send_blueprint(rr, rrb):
    blueprint = rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial2DView(name="Projected LiDAR centers", origin="camera/final"),
                rrb.Spatial2DView(name="Frame residual vectors", origin="diagnostics/frame_residual_vectors"),
            ),
            rrb.Horizontal(
                rrb.Spatial2DView(name="All residual vectors", origin="diagnostics/all_residual_vectors"),
                rrb.Spatial3DView(name="Centers in camera frame", origin="world/camera_frame"),
            ),
            rrb.Horizontal(
                rrb.TimeSeriesView(name="Frame reprojection RMSE", origin="stats/frame_rmse_px"),
                rrb.TimeSeriesView(name="Frame max error", origin="stats/frame_max_px"),
                rrb.TimeSeriesView(name="Used points", origin="stats/used_points"),
                rrb.TimeSeriesView(name="Mean residual dx", origin="stats/frame_mean_dx_px"),
                rrb.TimeSeriesView(name="Mean residual dy", origin="stats/frame_mean_dy_px"),
            ),
        ),
        auto_views=False,
    )
    rr.send_blueprint(blueprint)


def log_rerun(correspondences, solution, camera_matrix, dist_coeffs, args):
    rr, rrb = image_stage.import_rerun()
    rr.init("Final_Lidar_Camera_Calibration", spawn=True)
    send_blueprint(rr, rrb)

    params = solution["params"]
    rvec, tvec, R = params_to_rt(params)
    errors = solution["all_errors"]
    inliers = solution["inlier_mask"]
    frame_indices = correspondences["frame_indices"]
    residual_colors = residual_magnitude_colors(errors, inliers)

    image_shape = correspondences["pairs"][0]["image_detection"]["image_rgb"].shape
    frame_residual_canvas = make_residual_vector_image(
        image_shape,
        np.empty((0, 2), dtype=np.float64),
        np.empty((0, 2), dtype=np.float64),
        np.empty((0,), dtype=np.float64),
        None,
        args.residual_vector_scale,
        "Frame residual vectors",
    )
    rr.log(
        "diagnostics/frame_residual_vectors/image",
        rr.Image(frame_residual_canvas),
    )

    all_projected = project_points(
        correspondences["points_lidar"],
        rvec,
        tvec,
        camera_matrix,
        dist_coeffs,
    )
    all_residual_image = make_residual_vector_image(
        image_shape,
        correspondences["target_pixels"],
        all_projected,
        errors,
        inliers,
        args.residual_vector_scale,
        "All residual vectors",
    )
    rr.log(
        "diagnostics/all_residual_vectors/image",
        rr.Image(all_residual_image),
        rr.AnyValues(num_points=len(errors), num_inliers=int(np.sum(inliers))),
    )
    rr.log(
        "diagnostics/all_residual_vectors/target_to_projected",
        rr.LineStrips2D(
            scaled_residual_segments(
                correspondences["target_pixels"],
                all_projected,
                args.residual_vector_scale,
            ),
            colors=residual_colors,
            radii=args.line_radius,
        ),
    )
    rr.log(
        "diagnostics/all_residual_vectors/scaled_residual_heads",
        rr.Points2D(
            scaled_residual_heads(
                correspondences["target_pixels"],
                all_projected,
                args.residual_vector_scale,
            ),
            colors=residual_colors,
            radii=args.point_radius * 0.5,
        ),
    )

    for pair in correspondences["pairs"]:
        frame_idx = pair["frame_index"]
        mask = frame_indices == frame_idx
        frame_errors = errors[mask]
        frame_inliers = inliers[mask]
        projected = project_points(
            pair["lidar_centers"],
            rvec,
            tvec,
            camera_matrix,
            dist_coeffs,
        )

        overlay = make_overlay_image(
            pair["image_detection"]["image_rgb"],
            pair["target_pixels"],
            projected,
            frame_errors,
        )
        frame_residuals = projected - pair["target_pixels"]
        frame_colors = residual_magnitude_colors(frame_errors, frame_inliers)

        rr.set_time("frame", sequence=frame_idx)
        rr.log(
            "camera/final/image",
            rr.Image(overlay),
            rr.AnyValues(stem=pair["stem"]),
        )
        rr.log(
            "camera/final/target_reflective_centers",
            rr.Points2D(
                pair["target_pixels"],
                colors=role_colors(),
                radii=args.point_radius,
                labels=[f"{role} target" for role in ROLE_ORDER],
            ),
        )
        rr.log(
            "camera/final/projected_lidar_centers",
            rr.Points2D(
                projected,
                colors=np.tile([255, 255, 0], (len(projected), 1)),
                radii=args.point_radius * 0.8,
                labels=[
                    f"{role} {error:.2f}px"
                    for role, error in zip(ROLE_ORDER, frame_errors)
                ],
            ),
        )
        rr.log(
            "camera/final/residuals",
            rr.LineStrips2D(
                [[target, proj] for target, proj in zip(pair["target_pixels"], projected)],
                colors=np.tile([255, 255, 255], (len(projected), 1)),
                radii=args.line_radius,
            ),
        )
        rr.log(
            "diagnostics/frame_residual_vectors/target_to_projected",
            rr.LineStrips2D(
                scaled_residual_segments(
                    pair["target_pixels"],
                    projected,
                    args.residual_vector_scale,
                ),
                colors=frame_colors,
                radii=args.line_radius,
            ),
        )
        rr.log(
            "diagnostics/frame_residual_vectors/scaled_residual_heads",
            rr.Points2D(
                scaled_residual_heads(
                    pair["target_pixels"],
                    projected,
                    args.residual_vector_scale,
                ),
                colors=frame_colors,
                radii=args.point_radius * 0.5,
            ),
        )
        rr.log(
            "diagnostics/frame_residual_vectors/target_points",
            rr.Points2D(
                pair["target_pixels"],
                colors=role_colors(),
                radii=args.point_radius,
                labels=[f"{role} target" for role in ROLE_ORDER],
            ),
        )
        rr.log(
            "diagnostics/frame_residual_vectors/projected_points",
            rr.Points2D(
                projected,
                colors=np.tile([255, 255, 0], (len(projected), 1)),
                radii=args.point_radius * 0.7,
                labels=[f"{role} projected" for role in ROLE_ORDER],
            ),
        )

        lidar_cam = transform_points(pair["lidar_centers"], R, tvec)
        target_cam = pair["target_centers_camera"]
        rr.log(
            "world/camera_frame/lidar_centers",
            rr.Points3D(
                lidar_cam,
                colors=np.tile([255, 255, 0], (len(lidar_cam), 1)),
                radii=0.04,
                labels=[f"{role} lidar" for role in ROLE_ORDER],
            ),
        )
        rr.log(
            "world/camera_frame/charuco_pose_targets",
            rr.Points3D(
                target_cam,
                colors=role_colors(),
                radii=0.045,
                labels=[f"{role} target" for role in ROLE_ORDER],
            ),
        )
        rr.log(
            "world/camera_frame/center_residuals_3d",
            rr.LineStrips3D(
                [[target, lidar] for target, lidar in zip(target_cam, lidar_cam)],
                colors=np.tile([255, 255, 255], (len(lidar_cam), 1)),
                radii=0.006,
            ),
        )

        stats = error_stats(frame_errors)
        rr.log("stats/frame_rmse_px", rr.Scalars(stats["rmse"]))
        rr.log("stats/frame_max_px", rr.Scalars(stats["max"]))
        rr.log("stats/used_points", rr.Scalars(int(np.sum(frame_inliers))))
        rr.log("stats/frame_mean_dx_px", rr.Scalars(float(np.mean(frame_residuals[:, 0]))))
        rr.log("stats/frame_mean_dy_px", rr.Scalars(float(np.mean(frame_residuals[:, 1]))))

    print("Logged final LiDAR-camera calibration views to Rerun.")


def save_output(path, solution, correspondences, args):
    if path is None:
        return

    T = params_to_transform(solution["params"])
    output = {
        "T_camera_lidar": T.tolist(),
        "rvec_camera_lidar": solution["params"][:3].tolist(),
        "tvec_camera_lidar_m": solution["params"][3:6].tolist(),
        "all_stats_px": solution["all_stats"],
        "inlier_stats_px": solution["inlier_stats"],
        "num_points": int(len(solution["all_errors"])),
        "num_inliers": int(np.sum(solution["inlier_mask"])),
        "args": vars(args),
        "frames": [
            {
                "stem": pair["stem"],
                "image_path": pair["image_path"],
                "lidar_file": pair["lidar_frame"]["filename"],
            }
            for pair in correspondences["pairs"]
        ],
    }
    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved final calibration to {path}")


def pose_pair_camera_lidar_transform(pair, T_charuco_reflective):
    T_camera_charuco = pair["image_detection"]["T_camera_charuco"]
    T_camera_reflective = T_camera_charuco @ T_charuco_reflective
    T_lidar_reflective = pair["lidar_result"]["T"]
    return T_camera_reflective @ invert_transform(T_lidar_reflective)


def save_npz_output(
    path,
    solution,
    correspondences,
    camera_matrix,
    dist_coeffs,
    T_charuco_reflective,
):
    if path is None or str(path).lower() in ("", "none", "null"):
        return

    T_CL = params_to_transform(solution["params"])
    T_LC = invert_transform(T_CL)
    rvec, tvec, _ = params_to_rt(solution["params"])

    pairs = correspondences["pairs"]
    frame_indices = correspondences["frame_indices"]
    point_errors = np.asarray(solution["all_errors"], dtype=np.float64)
    point_inlier_mask = np.asarray(solution["inlier_mask"], dtype=bool)

    per_frame_T_CL = []
    per_frame_T_LC = []
    frame_rmse_px = []
    frame_mean_px = []
    frame_median_px = []
    frame_max_px = []
    frame_mean_dx_px = []
    frame_mean_dy_px = []
    frame_inlier_count = []

    for pair in pairs:
        frame_mask = frame_indices == pair["frame_index"]
        frame_errors = point_errors[frame_mask]
        frame_inliers = point_inlier_mask[frame_mask]
        projected = project_points(
            pair["lidar_centers"],
            rvec,
            tvec,
            camera_matrix,
            dist_coeffs,
        )
        residuals = projected - pair["target_pixels"]

        stats = error_stats(frame_errors)
        frame_rmse_px.append(stats["rmse"])
        frame_mean_px.append(stats["mean"])
        frame_median_px.append(stats["median"])
        frame_max_px.append(stats["max"])
        frame_mean_dx_px.append(float(np.mean(residuals[:, 0])))
        frame_mean_dy_px.append(float(np.mean(residuals[:, 1])))
        frame_inlier_count.append(int(np.sum(frame_inliers)))

        frame_T_CL = pose_pair_camera_lidar_transform(pair, T_charuco_reflective)
        per_frame_T_CL.append(frame_T_CL)
        per_frame_T_LC.append(invert_transform(frame_T_CL))

    frame_rmse_px = np.asarray(frame_rmse_px, dtype=np.float64)
    best_frame_position = int(np.nanargmin(frame_rmse_px)) if len(frame_rmse_px) else -1
    best_frame_index = (
        int(pairs[best_frame_position]["frame_index"])
        if best_frame_position >= 0
        else -1
    )

    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    np.savez(
        path,
        camera_matrix=np.asarray(camera_matrix, dtype=np.float64),
        dist_coeffs=np.asarray(dist_coeffs, dtype=np.float64),
        T_CL=np.asarray(T_CL, dtype=np.float64),
        T_LC=np.asarray(T_LC, dtype=np.float64),
        rvec_camera_lidar=np.asarray(solution["params"][:3], dtype=np.float64),
        tvec_camera_lidar_m=np.asarray(solution["params"][3:6], dtype=np.float64),
        selected_frame_index=np.asarray(best_frame_index, dtype=np.int32),
        selected_symmetry_names=np.asarray(
            ["charuco_reflective_pose_pair"] * len(pairs)
        ),
        selected_normal_signs=np.full(len(pairs), np.nan, dtype=np.float64),
        selected_consistency_scores=frame_rmse_px,
        selected_T_CL=np.asarray(per_frame_T_CL, dtype=np.float64),
        selected_T_LC=np.asarray(per_frame_T_LC, dtype=np.float64),
        per_frame_T_CL=np.asarray(per_frame_T_CL, dtype=np.float64),
        per_frame_T_LC=np.asarray(per_frame_T_LC, dtype=np.float64),
        symmetry_names=np.asarray(["charuco_reflective_pose_pair"] * len(pairs)),
        normal_signs=np.full(len(pairs), np.nan, dtype=np.float64),
        lidar_board_rmse_m=np.asarray(
            [pair["lidar_result"].get("rmse", np.nan) for pair in pairs],
            dtype=np.float64,
        ),
        lidar_board_max_distance_error_m=np.asarray(
            [pair["lidar_result"].get("max_distance_error", np.nan) for pair in pairs],
            dtype=np.float64,
        ),
        image_reprojection_rmse_px=np.asarray(
            [
                pair["image_detection"].get("reprojection_rmse_px", np.nan)
                for pair in pairs
            ],
            dtype=np.float64,
        ),
        frame_indices=np.asarray(
            [pair["frame_index"] for pair in pairs],
            dtype=np.int32,
        ),
        failed_frame_indices=np.empty((0,), dtype=np.int32),
        frame_stems=np.asarray([pair["stem"] for pair in pairs]),
        frame_reprojection_rmse_px=frame_rmse_px,
        frame_reprojection_mean_px=np.asarray(frame_mean_px, dtype=np.float64),
        frame_reprojection_median_px=np.asarray(frame_median_px, dtype=np.float64),
        frame_reprojection_max_px=np.asarray(frame_max_px, dtype=np.float64),
        frame_mean_dx_px=np.asarray(frame_mean_dx_px, dtype=np.float64),
        frame_mean_dy_px=np.asarray(frame_mean_dy_px, dtype=np.float64),
        frame_inlier_count=np.asarray(frame_inlier_count, dtype=np.int32),
        point_frame_indices=np.asarray(frame_indices, dtype=np.int32),
        point_roles=np.asarray(correspondences["roles"]),
        point_errors_px=point_errors,
        point_inlier_mask=point_inlier_mask,
        all_rmse_px=np.asarray(solution["all_stats"]["rmse"], dtype=np.float64),
        inlier_rmse_px=np.asarray(solution["inlier_stats"]["rmse"], dtype=np.float64),
        opt_rmse_px=np.asarray(solution["inlier_stats"]["rmse"], dtype=np.float64),
        num_points=np.asarray(len(point_errors), dtype=np.int32),
        num_inliers=np.asarray(int(np.sum(point_inlier_mask)), dtype=np.int32),
    )
    print(f"Saved LiDAR-camera extrinsics NPZ to {path}")


def main():
    args = parse_args()
    import_dependencies()

    stems, pc_files, image_files = selected_stems(args)
    print("=== Dataset pairing ===")
    print(f"Common image/point-cloud frames selected: {len(stems)}")
    if not stems:
        print("No paired image/point-cloud frames found.")
        return

    intrinsics = image_stage.load_intrinsics(args.intrinsics_json, args.camera)
    board, _, square_length, marker_length = image_stage.make_charuco_board(intrinsics["board"])
    detector = cv2.aruco.ArucoDetector(board.getDictionary())

    reflective_lidar_model = make_reflective_model_lidar(args)
    board_grid_size = tuple(intrinsics["board"]["size"])
    reflective_charuco_points, reflective_meta = make_reflective_points_charuco(
        args,
        square_length,
        args.board_size,
        board_grid_size,
    )
    T_charuco_reflective = make_T_charuco_reflective(
        args,
        square_length,
        args.board_size,
        board_grid_size,
    )

    print("")
    print("=== Board geometry ===")
    print(f"overall board size: {args.board_size:.3f}m x {args.board_size:.3f}m")
    print(f"ChArUco square={square_length:.3f}m marker={marker_length:.3f}m")
    print(
        f"printed board size={reflective_meta['printed_width_m']:.3f}m, "
        f"margin=({reflective_meta['margin_x_m']:.3f}m, {reflective_meta['margin_y_m']:.3f}m)"
    )
    print(
        f"reflective center in ChArUco frame="
        f"({reflective_meta['center_x_m']:.3f}, {reflective_meta['center_y_m']:.3f})m"
    )
    for role, lidar_point, charuco_point in zip(ROLE_ORDER, reflective_lidar_model, reflective_charuco_points):
        print(f"  {role}: lidar_model={lidar_point} charuco_model={charuco_point}")

    print("")
    print("=== LiDAR extraction and board pose fitting ===")
    lidar_frames = load_lidar_frames(args, stems)
    lidar_results = fit_lidar_poses(args, lidar_frames, reflective_lidar_model)

    print("")
    print("=== Image ChArUco pose detection ===")
    image_detections = detect_images(
        args,
        stems,
        image_files,
        board,
        detector,
        intrinsics["camera_matrix"],
        intrinsics["dist_coeffs"],
    )

    correspondences = collect_correspondences(
        args,
        stems,
        image_files,
        lidar_frames,
        lidar_results,
        image_detections,
        reflective_charuco_points,
        intrinsics["camera_matrix"],
        intrinsics["dist_coeffs"],
    )

    print("")
    print("=== Correspondence set ===")
    print(f"paired frames used: {len(correspondences['pairs'])}")
    print(f"3D-2D points used before optimization: {len(correspondences['points_lidar'])}")

    solution, all_solutions = optimize_extrinsic(
        correspondences,
        intrinsics["camera_matrix"],
        intrinsics["dist_coeffs"],
        correspondences["pairs"],
        T_charuco_reflective,
        args,
    )
    per_frame_error_table(correspondences, solution)
    pose_pair_sanity(correspondences["pairs"], T_charuco_reflective, solution)

    if not args.no_rerun:
        log_rerun(
            correspondences,
            solution,
            intrinsics["camera_matrix"],
            intrinsics["dist_coeffs"],
            args,
        )

    save_output(args.output_json, solution, correspondences, args)
    save_npz_output(
        args.output_npz,
        solution,
        correspondences,
        intrinsics["camera_matrix"],
        intrinsics["dist_coeffs"],
        T_charuco_reflective,
    )


if __name__ == "__main__":
    main()
