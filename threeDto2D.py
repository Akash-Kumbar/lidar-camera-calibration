import argparse
import os


PC_DIR = "data/IDD-fresh/calib_border_reflective/rosbag2_2026_05_22-16_05_38_0/pointclouds"
np = None
PCA = None


def import_dependencies():
    global np, PCA

    try:
        import numpy as _np
        from sklearn.decomposition import PCA as _PCA
    except ImportError as exc:
        raise SystemExit(
            "NumPy/scikit-learn are not installed in this Python environment. "
            "Use the same environment you use for the calibration scripts."
        ) from exc

    np = _np
    PCA = _PCA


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
    parser = argparse.ArgumentParser("Project retroreflective LiDAR board points from 3D to 2D")
    parser.add_argument("--pc_dir", default=PC_DIR)
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--stop", type=parse_int_or_none, default=-10)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--reflectivity_threshold", type=float, default=75.0)
    parser.add_argument("--point_radius_3d", type=float, default=0.025)
    parser.add_argument("--point_radius_2d", type=float, default=0.01)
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


def color_map(values):
    values = np.asarray(values, dtype=np.float64)
    colors = np.column_stack((
        np.clip(1.5 - np.abs(4.0 * values - 3.0), 0, 1),
        np.clip(1.5 - np.abs(4.0 * values - 2.0), 0, 1),
        np.clip(1.5 - np.abs(4.0 * values - 1.0), 0, 1),
    ))
    colors = 0.08 + 0.92 * colors
    return (colors * 255).astype(np.uint8)


def colors_for_reflectivity(points, limits):
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.uint8)

    min_value, max_value = limits
    values = (points[:, 4] - min_value) / (max_value - min_value + 1e-12)
    return color_map(np.clip(values, 0.0, 1.0))


def compute_reflectivity_limits(frames):
    values = [frame["points"][:, 4] for frame in frames if len(frame["points"]) > 0]
    if len(values) == 0:
        return 0.0, 1.0

    values = np.concatenate(values)
    min_value = float(np.min(values))
    max_value = float(np.max(values))
    if max_value <= min_value:
        max_value = min_value + 1.0
    return min_value, max_value


def load_frames(pc_dir, start, stop, step, reflectivity_threshold, use_crop=True):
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
            "origin": None,
            "axis_u": None,
            "axis_v": None,
            "normal": None,
            "plane_std": np.nan,
        }

        if len(retro_points) >= 3:
            points_2d, origin, axis_u, axis_v = get_board_points_2d(retro_points[:, :3])
            normal = np.cross(axis_u, axis_v)
            normal = normal / (np.linalg.norm(normal) + 1e-12)
            signed_dist = (retro_points[:, :3] - origin) @ normal

            frame.update({
                "points_2d": points_2d,
                "origin": origin,
                "axis_u": axis_u,
                "axis_v": axis_v,
                "normal": normal,
                "plane_std": float(np.std(signed_dist)),
            })

        print(
            f"{filename}: retro points={len(retro_points)}, "
            f"plane std={frame['plane_std']:.6g} m"
        )
        frames.append(frame)

    return frames


def send_blueprint(rr, rrb):
    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(name="3D retroreflective board points", origin="board_3d"),
            rrb.Spatial2DView(name="2D board-local PCA projection", origin="board_2d"),
            rrb.TimeSeriesView(name="Plane thickness", origin="stats/plane_std_m"),
        ),
        auto_views=False,
    )
    rr.send_blueprint(blueprint)


def log_3d_axes(rr, frame, axis_size=0.35):
    origin = frame["origin"]
    axis_u = frame["axis_u"]
    axis_v = frame["axis_v"]
    normal = frame["normal"]
    if origin is None:
        rr.log("board_3d/axes", rr.LineStrips3D([]))
        return

    rr.log(
        "board_3d/axes",
        rr.LineStrips3D(
            [
                [origin, origin + axis_size * axis_u],
                [origin, origin + axis_size * axis_v],
                [origin, origin + axis_size * normal],
            ],
            colors=[[255, 0, 0], [0, 255, 0], [0, 80, 255]],
            radii=0.01,
        ),
    )


def log_2d_axes(rr, axis_size=0.35):
    rr.log(
        "board_2d/axes",
        rr.LineStrips2D(
            [
                [[0.0, 0.0], [axis_size, 0.0]],
                [[0.0, 0.0], [0.0, axis_size]],
            ],
            colors=[[255, 0, 0], [0, 255, 0]],
            radii=0.006,
        ),
        static=True,
    )


def log_frames(rr, frames, point_radius_3d, point_radius_2d):
    reflectivity_limits = compute_reflectivity_limits(frames)
    log_2d_axes(rr)

    for frame_idx, frame in enumerate(frames):
        rr.set_time("frame", sequence=frame_idx)

        points = frame["points"]
        points_2d = frame["points_2d"]
        colors = colors_for_reflectivity(points, reflectivity_limits)
        colors_2d = colors if len(points_2d) == len(points) else np.empty((len(points_2d), 3), dtype=np.uint8)
        reflectivity_2d = points[:, 4] if len(points_2d) == len(points) else np.array([])

        rr.log(
            "board_3d/points",
            rr.Points3D(points[:, :3], colors=colors, radii=point_radius_3d),
            rr.AnyValues(
                filename=frame["filename"],
                reflectivity=points[:, 4] if len(points) else np.array([]),
            ),
        )
        log_3d_axes(rr, frame)

        rr.log(
            "board_2d/points",
            rr.Points2D(points_2d, colors=colors_2d, radii=point_radius_2d),
            rr.AnyValues(
                filename=frame["filename"],
                reflectivity=reflectivity_2d,
            ),
        )

        rr.log("stats/num_retro_points", rr.Scalars(len(points)))
        if np.isfinite(frame["plane_std"]):
            rr.log("stats/plane_std_m", rr.Scalars(frame["plane_std"]))


def main():
    args = parse_args()
    import_dependencies()
    rr, rrb = import_rerun()

    frames = load_frames(
        pc_dir=args.pc_dir,
        start=args.start,
        stop=args.stop,
        step=args.step,
        reflectivity_threshold=args.reflectivity_threshold,
        use_crop=not args.no_crop,
    )
    if len(frames) == 0:
        print("No .npz files found.")
        return

    rr.init("ThreeD_to_TwoD_Board_Projection", spawn=True)
    send_blueprint(rr, rrb)
    log_frames(rr, frames, args.point_radius_3d, args.point_radius_2d)
    print("Logged 3D retroreflective points and 2D PCA projection to Rerun.")


if __name__ == "__main__":
    main()
