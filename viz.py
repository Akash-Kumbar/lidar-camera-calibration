import argparse
import os


PC_DIR = "data/IDD-fresh/calib_border_reflective/rosbag2_2026_05_22-16_05_38_0/pointclouds"
IMAGE_DIR = "data/IDD-fresh/calib_border_reflective/rosbag2_2026_05_22-16_05_38_0/forward"
np = None
cv2 = None


def import_dependencies():
    global np, cv2

    try:
        import numpy as _np
        import cv2 as _cv2
    except ImportError as exc:
        raise SystemExit(
            "NumPy and OpenCV are required. "
            "Use the same environment you use for the calibration scripts."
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


def parse_args():
    parser = argparse.ArgumentParser("Simple Rerun point cloud visualizer")
    parser.add_argument("--pc_dir", default=PC_DIR)
    parser.add_argument("--image_dir", default=IMAGE_DIR)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=None)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--point_radius", type=float, default=0.025)
    return parser.parse_args()


def load_npz_points(path):
    with np.load(path) as dat:
        points = np.column_stack((
            dat["x"],
            dat["y"],
            dat["z"],
            dat["intensity"],
            dat["reflectivity"],
        ))

    finite_mask = np.isfinite(points[:, :3]).all(axis=1)
    finite_mask &= np.isfinite(points[:, 3])
    finite_mask &= np.isfinite(points[:, 4])
    return points[finite_mask]


def image_files_by_stem(image_dir):
    if not image_dir or not os.path.isdir(image_dir):
        return {}

    image_exts = {".png", ".jpg", ".jpeg"}
    image_files = {}
    for filename in sorted(os.listdir(image_dir)):
        stem, ext = os.path.splitext(filename)
        if ext.lower() in image_exts:
            image_files[stem] = os.path.join(image_dir, filename)
    return image_files


def load_image_rgb(path):
    if path is None:
        return None

    image_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        print(f"Failed to read image: {path}")
        return None
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def load_frames(pc_dir, image_dir, start, stop, step):
    pc_files = sorted(f for f in os.listdir(pc_dir) if f.endswith(".npz"))[
        start:stop:step
    ]
    image_files = image_files_by_stem(image_dir)
    print("Number of point cloud files:", len(pc_files))
    print("Number of image files:", len(image_files))

    frames = []
    for filename in pc_files:
        stem, _ = os.path.splitext(filename)
        image_path = image_files.get(stem)
        points = load_npz_points(os.path.join(pc_dir, filename))
        frames.append({
            "filename": filename,
            "image_path": image_path,
            "points": points,
        })
        image_status = os.path.basename(image_path) if image_path else "missing"
        print(f"{filename}: points={len(points)}, image={image_status}")

    return frames


def compute_xyz_limits(frames):
    chunks = [frame["points"][:, :3] for frame in frames if len(frame["points"]) > 0]
    if len(chunks) == 0:
        return np.zeros(3), np.ones(3)

    xyz = np.concatenate(chunks, axis=0)
    xyz_min = np.min(xyz, axis=0)
    xyz_max = np.max(xyz, axis=0)
    xyz_max = np.maximum(xyz_max, xyz_min + 1e-6)
    return xyz_min, xyz_max


def compute_column_limits(frames, column):
    chunks = [frame["points"][:, column] for frame in frames if len(frame["points"]) > 0]
    if len(chunks) == 0:
        return 0.0, 1.0

    values = np.concatenate(chunks)
    min_value = float(np.min(values))
    max_value = float(np.max(values))
    if max_value <= min_value:
        max_value = min_value + 1.0
    return min_value, max_value


def color_map(values):
    values = np.asarray(values, dtype=np.float64)
    colors = np.column_stack((
        np.clip(1.5 - np.abs(4.0 * values - 3.0), 0, 1),
        np.clip(1.5 - np.abs(4.0 * values - 2.0), 0, 1),
        np.clip(1.5 - np.abs(4.0 * values - 1.0), 0, 1),
    ))
    colors = 0.08 + 0.92 * colors
    return (colors * 255).astype(np.uint8)


def colors_for_xyz(points, xyz_limits):
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.uint8)

    xyz_min, xyz_max = xyz_limits
    normalized = (points[:, :3] - xyz_min) / (xyz_max - xyz_min + 1e-12)
    normalized = np.clip(normalized, 0.0, 1.0)
    return ((0.08 + 0.92 * normalized) * 255).astype(np.uint8)


def colors_for_reflectivity(points, reflectivity_limits):
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.uint8)

    min_value, max_value = reflectivity_limits
    values = (points[:, 4] - min_value) / (max_value - min_value + 1e-12)
    values = np.clip(values, 0.0, 1.0)
    return color_map(values)


def send_blueprint(rr, rrb):
    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(name="XYZ color", origin="world/xyz"),
            rrb.Spatial3DView(name="Reflectivity color", origin="world/reflectivity"),
            rrb.Spatial2DView(name="Forward image", origin="camera/forward"),
        ),
        auto_views=False,
    )
    rr.send_blueprint(blueprint)


def log_frame(rr, frame, xyz_limits, reflectivity_limits, point_radius):
    points = frame["points"]

    rr.log(
        "world/xyz/points",
        rr.Points3D(
            points[:, :3],
            colors=colors_for_xyz(points, xyz_limits),
            radii=point_radius,
        ),
        rr.AnyValues(
            filename=frame["filename"],
            intensity=points[:, 3],
            reflectivity=points[:, 4],
        ),
    )

    rr.log(
        "world/reflectivity/points",
        rr.Points3D(
            points[:, :3],
            colors=colors_for_reflectivity(points, reflectivity_limits),
            radii=point_radius,
        ),
        rr.AnyValues(
            filename=frame["filename"],
            intensity=points[:, 3],
            reflectivity=points[:, 4],
        ),
    )

    image_rgb = load_image_rgb(frame["image_path"])
    if image_rgb is not None:
        rr.log(
            "camera/forward/image",
            rr.Image(image_rgb),
            rr.AnyValues(
                filename=frame["filename"],
                image_file=os.path.basename(frame["image_path"]),
            ),
        )


def main():
    args = parse_args()
    import_dependencies()

    frames = load_frames(args.pc_dir, args.image_dir, args.start, args.stop, args.step)
    if len(frames) == 0:
        print("No .npz files found.")
        return

    xyz_limits = compute_xyz_limits(frames)
    reflectivity_limits = compute_column_limits(frames, 4)

    rr, rrb = import_rerun()
    rr.init("Point_Cloud_XYZ_Reflectivity", spawn=True)
    send_blueprint(rr, rrb)

    for frame_idx, frame in enumerate(frames):
        rr.set_time("frame", sequence=frame_idx)
        log_frame(rr, frame, xyz_limits, reflectivity_limits, args.point_radius)

    print("Logged XYZ and reflectivity point clouds to Rerun.")


if __name__ == "__main__":
    main()
