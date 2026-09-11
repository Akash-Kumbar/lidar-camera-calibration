import argparse
import json
import os


IMAGE_DIR = "data/IDD-fresh/calib_border_reflective/rosbag2_2026_05_22-16_05_38_0/forward"
INTRINSICS_JSON = (
    "calibration_pipeline/threeCamOuts/"
    "rosbag2_2026_05_22-16_05_38_0_charuco_intrinsics.json"
)
np = None
cv2 = None


ID_MAP = {
    0: 0,
    2: 4,
    3: 5,
    6: 9,
    1: 3,
    4: 7,
    5: 8,
    7: 12,
    16: 15,
    17: 19,
    18: 20,
    19: 24,
    8: 27,
    10: 31,
    11: 32,
    14: 36,
    9: 30,
    12: 34,
    13: 35,
    15: 39,
}


def import_dependencies():
    global np, cv2

    try:
        import numpy as _np
        import cv2 as _cv2
    except ImportError as exc:
        raise SystemExit(
            "NumPy and OpenCV are required. "
            "Use the same environment you used for ChArUco calibration."
        ) from exc

    np = _np
    cv2 = _cv2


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
    if value is None:
        return None
    if value.lower() in ("none", "null"):
        return None
    return int(value)


def parse_args():
    parser = argparse.ArgumentParser("Detect ChArUco board and estimate image-side board poses")
    parser.add_argument("--image_dir", default=IMAGE_DIR)
    parser.add_argument("--intrinsics_json", default=INTRINSICS_JSON)
    parser.add_argument("--camera", default="forward")
    parser.add_argument("--output_json", default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=parse_int_or_none, default=None)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--min_charuco_corners", type=int, default=8)
    parser.add_argument("--axis_length", type=float, default=0.25)
    parser.add_argument("--point_radius", type=float, default=4.0)
    parser.add_argument("--line_radius", type=float, default=2.0)
    parser.add_argument("--no_rerun", action="store_true")
    return parser.parse_args()


def load_intrinsics(path, camera_name):
    with open(path, "r") as f:
        data = json.load(f)

    camera_data = data["cameras"][camera_name]
    camera_matrix = np.asarray(camera_data["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.asarray(camera_data["distortion_coefficients"], dtype=np.float64)
    board_data = data["board"]

    return {
        "raw": data,
        "camera": camera_data,
        "board": board_data,
        "camera_matrix": camera_matrix,
        "dist_coeffs": dist_coeffs,
    }


def length_to_meters(value):
    value = float(value)
    if value > 10.0:
        return value / 1000.0
    return value


def make_charuco_board(board_data):
    dictionary_name = board_data.get("dictionary", "DICT_5X5_1000")
    dictionary_id = getattr(cv2.aruco, dictionary_name)
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)

    square_length = length_to_meters(board_data["square_length"])
    marker_length = length_to_meters(board_data["marker_length"])
    size = tuple(board_data["size"])

    board = cv2.aruco.CharucoBoard(
        size=size,
        squareLength=square_length,
        markerLength=marker_length,
        dictionary=dictionary,
    )

    return board, dictionary, square_length, marker_length


def image_paths(image_dir, start, stop, step):
    exts = {".png", ".jpg", ".jpeg"}
    paths = [
        os.path.join(image_dir, filename)
        for filename in sorted(os.listdir(image_dir))
        if os.path.splitext(filename)[1].lower() in exts
    ]
    return paths[start:stop:step]


def load_bayer_rggb_as_rgb(path):
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        return None

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_BayerRGGB2RGB)
    if image.ndim == 3 and image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_BayerRGGB2RGB)
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)

    raise ValueError(f"Unsupported image shape for {path}: {image.shape}")


def remap_marker_ids(corners, ids):
    if ids is None:
        return [], None, [], []

    valid_corners = []
    mapped_ids = []
    physical_ids = []
    ignored_ids = []

    for corner, id_row in zip(corners, ids):
        physical_id = int(id_row[0])
        if physical_id not in ID_MAP:
            ignored_ids.append(physical_id)
            continue

        valid_corners.append(corner)
        mapped_ids.append([ID_MAP[physical_id]])
        physical_ids.append(physical_id)

    if len(mapped_ids) == 0:
        return valid_corners, None, physical_ids, ignored_ids

    return (
        valid_corners,
        np.asarray(mapped_ids, dtype=np.int32),
        physical_ids,
        ignored_ids,
    )


def make_transform(rvec, tvec):
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(tvec, dtype=np.float64).reshape(3)
    return T


def reprojection_stats(obj_points, img_points, rvec, tvec, camera_matrix, dist_coeffs):
    projected, _ = cv2.projectPoints(
        obj_points,
        rvec,
        tvec,
        camera_matrix,
        dist_coeffs,
    )
    observed = img_points.reshape(-1, 2)
    projected = projected.reshape(-1, 2)
    residuals = observed - projected
    per_point_error = np.linalg.norm(residuals, axis=1)
    rmse = float(np.sqrt(np.mean(per_point_error ** 2)))
    return projected, residuals, per_point_error, rmse


def draw_overlay(image_rgb, detection, camera_matrix, dist_coeffs, axis_length):
    overlay_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    if detection["mapped_ids"] is not None:
        cv2.aruco.drawDetectedMarkers(
            overlay_bgr,
            detection["valid_corners"],
            detection["mapped_ids"],
        )

    if detection["charuco_corners"] is not None:
        cv2.aruco.drawDetectedCornersCharuco(
            overlay_bgr,
            detection["charuco_corners"],
            detection["charuco_ids"],
            (0, 255, 255),
        )

    if detection["pose_success"]:
        cv2.drawFrameAxes(
            overlay_bgr,
            camera_matrix,
            dist_coeffs,
            detection["rvec"],
            detection["tvec"],
            axis_length,
            2,
        )

        for observed, projected in zip(detection["img_points"], detection["projected_points"]):
            observed_i = tuple(np.round(observed).astype(int))
            projected_i = tuple(np.round(projected).astype(int))
            cv2.circle(overlay_bgr, observed_i, 4, (0, 255, 0), -1)
            cv2.circle(overlay_bgr, projected_i, 3, (0, 0, 255), -1)
            cv2.line(overlay_bgr, observed_i, projected_i, (255, 255, 255), 1)

    return cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)


def detect_pose_for_image(path, board, detector, camera_matrix, dist_coeffs, min_charuco_corners):
    image_rgb = load_bayer_rggb_as_rgb(path)
    if image_rgb is None:
        return {
            "image_path": path,
            "image_rgb": None,
            "pose_success": False,
            "reason": "image_load_failed",
        }

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    valid_corners, mapped_ids, physical_ids, ignored_ids = remap_marker_ids(corners, ids)

    detection = {
        "image_path": path,
        "image_rgb": image_rgb,
        "raw_ids": [] if ids is None else [int(v) for v in ids.flatten()],
        "physical_ids": physical_ids,
        "ignored_ids": ignored_ids,
        "valid_corners": valid_corners,
        "mapped_ids": mapped_ids,
        "charuco_corners": None,
        "charuco_ids": None,
        "obj_points": np.empty((0, 3), dtype=np.float64),
        "img_points": np.empty((0, 2), dtype=np.float64),
        "projected_points": np.empty((0, 2), dtype=np.float64),
        "residuals": np.empty((0, 2), dtype=np.float64),
        "per_point_error": np.empty((0,), dtype=np.float64),
        "reprojection_rmse_px": None,
        "rvec": None,
        "tvec": None,
        "T_camera_charuco": None,
        "pose_success": False,
        "reason": "not_enough_valid_markers",
    }

    if mapped_ids is None or len(mapped_ids) == 0:
        return detection

    _, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
        valid_corners,
        mapped_ids,
        gray,
        board,
    )

    detection["charuco_corners"] = charuco_corners
    detection["charuco_ids"] = charuco_ids

    if charuco_corners is None or charuco_ids is None:
        detection["reason"] = "no_charuco_corners"
        return detection

    if len(charuco_corners) < min_charuco_corners:
        detection["reason"] = "not_enough_charuco_corners"
        return detection

    obj_points, img_points = cv2.aruco.getBoardObjectAndImagePoints(
        board,
        charuco_corners,
        charuco_ids,
    )
    obj_points = np.asarray(obj_points, dtype=np.float64).reshape(-1, 3)
    img_points = np.asarray(img_points, dtype=np.float64).reshape(-1, 2)

    success, rvec, tvec = cv2.solvePnP(
        objectPoints=obj_points,
        imagePoints=img_points,
        cameraMatrix=camera_matrix,
        distCoeffs=dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    detection["obj_points"] = obj_points
    detection["img_points"] = img_points

    if not success:
        detection["reason"] = "solvepnp_failed"
        return detection

    projected, residuals, per_point_error, rmse = reprojection_stats(
        obj_points,
        img_points,
        rvec,
        tvec,
        camera_matrix,
        dist_coeffs,
    )

    detection.update({
        "projected_points": projected,
        "residuals": residuals,
        "per_point_error": per_point_error,
        "reprojection_rmse_px": rmse,
        "rvec": rvec.reshape(3),
        "tvec": tvec.reshape(3),
        "T_camera_charuco": make_transform(rvec, tvec),
        "pose_success": True,
        "reason": "ok",
    })

    return detection


def result_to_json_record(detection):
    record = {
        "image_file": os.path.basename(detection["image_path"]),
        "image_path": detection["image_path"],
        "raw_ids": detection.get("raw_ids", []),
        "physical_ids": detection.get("physical_ids", []),
        "ignored_ids": detection.get("ignored_ids", []),
        "mapped_ids": (
            []
            if detection.get("mapped_ids") is None
            else [int(v) for v in detection["mapped_ids"].flatten()]
        ),
        "num_valid_markers": len(detection.get("physical_ids", [])),
        "num_charuco_corners": (
            0
            if detection.get("charuco_corners") is None
            else int(len(detection["charuco_corners"]))
        ),
        "pose_success": bool(detection["pose_success"]),
        "reason": detection["reason"],
    }

    if detection["pose_success"]:
        record.update({
            "reprojection_rmse_px": detection["reprojection_rmse_px"],
            "rvec": detection["rvec"].tolist(),
            "tvec_m": detection["tvec"].tolist(),
            "T_camera_charuco": detection["T_camera_charuco"].tolist(),
            "charuco_ids": [int(v) for v in detection["charuco_ids"].flatten()],
            "per_point_error_px": detection["per_point_error"].tolist(),
        })

    return record


def save_results(path, intrinsics, square_length, marker_length, detections):
    output = {
        "camera": intrinsics["camera"],
        "board": {
            "size": intrinsics["board"]["size"],
            "square_length_m": square_length,
            "marker_length_m": marker_length,
            "dictionary": intrinsics["board"].get("dictionary", "DICT_5X5_1000"),
        },
        "id_map": {str(k): int(v) for k, v in ID_MAP.items()},
        "results": [result_to_json_record(detection) for detection in detections],
    }

    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump(output, f, indent=2)


def send_blueprint(rr, rrb):
    blueprint = rrb.Blueprint(
        rrb.Vertical(
            rrb.Spatial2DView(name="Forward ChArUco pose", origin="camera/forward"),
            rrb.Horizontal(
                rrb.TimeSeriesView(name="ChArUco corners", origin="stats/charuco_corners"),
                rrb.TimeSeriesView(name="Reprojection RMSE", origin="stats/reprojection_rmse_px"),
                rrb.TimeSeriesView(name="Pose success", origin="stats/pose_success"),
            ),
        ),
        auto_views=False,
    )
    rr.send_blueprint(blueprint)


def log_detection(rr, detection, camera_matrix, dist_coeffs, args):
    image_rgb = detection["image_rgb"]
    if image_rgb is None:
        rr.log("stats/pose_success", rr.Scalars(0.0))
        return

    overlay = draw_overlay(
        image_rgb,
        detection,
        camera_matrix,
        dist_coeffs,
        args.axis_length,
    )

    rr.log(
        "camera/forward/image",
        rr.Image(overlay),
        rr.AnyValues(
            image_file=os.path.basename(detection["image_path"]),
            reason=detection["reason"],
            physical_ids=detection.get("physical_ids", []),
        ),
    )

    if detection["pose_success"]:
        errors = detection["per_point_error"]
        max_error = max(float(np.max(errors)), 1e-6)
        colors = np.column_stack([
            np.clip(errors / max_error, 0.0, 1.0),
            np.clip(1.0 - errors / max_error, 0.0, 1.0),
            np.zeros_like(errors),
        ])
        colors = (255.0 * colors).astype(np.uint8)

        rr.log(
            "camera/forward/observed_charuco_corners",
            rr.Points2D(
                detection["img_points"],
                colors=colors,
                radii=args.point_radius,
                labels=[str(int(v)) for v in detection["charuco_ids"].flatten()],
            ),
        )
        rr.log(
            "camera/forward/projected_charuco_corners",
            rr.Points2D(
                detection["projected_points"],
                colors=np.tile([255, 255, 0], (len(detection["projected_points"]), 1)),
                radii=args.point_radius * 0.7,
            ),
        )
        rr.log(
            "camera/forward/reprojection_residuals",
            rr.LineStrips2D(
                [
                    [observed, projected]
                    for observed, projected in zip(
                        detection["img_points"],
                        detection["projected_points"],
                    )
                ],
                colors=np.tile([255, 255, 255], (len(detection["img_points"]), 1)),
                radii=args.line_radius,
            ),
        )
        rr.log("stats/reprojection_rmse_px", rr.Scalars(detection["reprojection_rmse_px"]))
    else:
        rr.log("camera/forward/observed_charuco_corners", rr.Points2D(np.empty((0, 2))))
        rr.log("camera/forward/projected_charuco_corners", rr.Points2D(np.empty((0, 2))))
        rr.log("camera/forward/reprojection_residuals", rr.LineStrips2D([]))
        rr.log("stats/reprojection_rmse_px", rr.Scalars(float("nan")))

    num_corners = 0 if detection["charuco_corners"] is None else len(detection["charuco_corners"])
    rr.log("stats/charuco_corners", rr.Scalars(num_corners))
    rr.log("stats/pose_success", rr.Scalars(1.0 if detection["pose_success"] else 0.0))


def print_detection_summary(path, detection):
    num_corners = 0 if detection["charuco_corners"] is None else len(detection["charuco_corners"])
    if detection["pose_success"]:
        print(
            f"{os.path.basename(path)}: OK markers={len(detection['physical_ids'])} "
            f"charuco={num_corners} rmse={detection['reprojection_rmse_px']:.3f}px "
            f"t=[{detection['tvec'][0]:.3f}, {detection['tvec'][1]:.3f}, {detection['tvec'][2]:.3f}]"
        )
    else:
        print(
            f"{os.path.basename(path)}: INVALID markers={len(detection.get('physical_ids', []))} "
            f"charuco={num_corners} reason={detection['reason']}"
        )


def main():
    args = parse_args()
    import_dependencies()

    intrinsics = load_intrinsics(args.intrinsics_json, args.camera)
    board, _, square_length, marker_length = make_charuco_board(intrinsics["board"])
    detector = cv2.aruco.ArucoDetector(board.getDictionary())

    paths = image_paths(args.image_dir, args.start, args.stop, args.step)
    print(f"Number of images: {len(paths)}")
    print(f"Board square_length={square_length:.4f}m marker_length={marker_length:.4f}m")

    detections = []
    rr = None
    if not args.no_rerun:
        rr, rrb = import_rerun()
        rr.init("Image_ChArUco_Board_Poses", spawn=True)
        send_blueprint(rr, rrb)

    for frame_idx, path in enumerate(paths):
        detection = detect_pose_for_image(
            path,
            board,
            detector,
            intrinsics["camera_matrix"],
            intrinsics["dist_coeffs"],
            args.min_charuco_corners,
        )
        detections.append(detection)
        print_detection_summary(path, detection)

        if rr is not None:
            rr.set_time("frame", sequence=frame_idx)
            log_detection(
                rr,
                detection,
                intrinsics["camera_matrix"],
                intrinsics["dist_coeffs"],
                args,
            )

    valid = [detection for detection in detections if detection["pose_success"]]
    print("")
    print(f"Valid image poses: {len(valid)} / {len(detections)}")
    if valid:
        rmses = np.array([detection["reprojection_rmse_px"] for detection in valid])
        print(
            f"Reprojection RMSE median={np.median(rmses):.3f}px, "
            f"max={np.max(rmses):.3f}px"
        )
    if args.output_json:
        save_results(args.output_json, intrinsics, square_length, marker_length, detections)
        print(f"Saved image pose results to {args.output_json}")


if __name__ == "__main__":
    main()
