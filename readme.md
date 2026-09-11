The main script is `finalLidarCameraCalibration.py`, the others are created for analyzing each step and for easier debugging, the final code uses some variables from other code

Also, the current default args in the code are tested and works best, you will only have to change `--pc_dir, --image_dir, --intrinsics_json(look at threeCamOuts/) and --output_npz(current one works or you can set it to None, same output give by your calib_app)`

# finalLidarCameraCalibration.py Arguments

All distances are in meters unless the name says pixels. The script pairs LiDAR `.npz` files and camera images by matching filename stems.

- `--pc_dir`: Directory containing the LiDAR point-cloud `.npz` files. These files provide the 3D reflective circle centers.
- `--image_dir`: Directory containing the camera images. Images are matched to point clouds by filename stem.
- `--intrinsics_json`: Path to the saved camera intrinsics JSON. It should contain the camera matrix and distortion coefficients.
- `--camera`: Camera name used for labels and saved metadata. It does not change the math by itself.
- `--start`: First index in the sorted matched-frame list to use. This is a Python slice index, not a frame timestamp.
- `--stop`: Stop index in the sorted matched-frame list. Use `none` or `null` to run to the end.
- `--step`: Step size through the sorted matched-frame list. Use this to skip frames evenly.
- `--board_size`: Full physical board width/height. For the current board this is `0.96`.
- `--horizontal_spacing`: Measured left-to-right reflective circle center spacing. For the current board this is `0.6`.
- `--vertical_spacing`: Measured top-to-bottom reflective circle center spacing. For the current board this is `0.6`.
- `--reflective_center_x`: Optional x-offset between the reflective target frame and the ChArUco board frame. Leave as `none` to use the default centered offset.
- `--reflective_center_y`: Optional y-offset between the reflective target frame and the ChArUco board frame. Leave as `none` to use the default centered offset.
- `--reflectivity_threshold`: Minimum reflectivity used to keep retroreflective LiDAR points. The default is `75`.
- `--border_width`: Width removed around the outer reflective border after board-plane alignment. Increase it if border points leak into circle clusters.
- `--cluster_eps`: DBSCAN radius for clustering inner reflective points. Larger values merge nearby scan lines into one circle cluster.
- `--cluster_min_samples`: Minimum DBSCAN neighbors for a cluster core point. Lower it if sparse circles are being missed.
- `--known_radius`: Physical reflective circle radius. For 24 cm diameter circles this is `0.12`.
- `--accept_radius`: Maximum distance from a circle center for keeping points in that circle. This cleans outliers inside each cluster.
- `--min_cluster_points`: Minimum number of points required for a circle candidate. Small clusters below this are rejected.
- `--min_extent`: Minimum width/height extent required for a circle candidate. This helps reject tiny noise blobs.
- `--max_aspect_ratio`: Maximum allowed skinny-shape ratio for a circle candidate. This helps reject line-like border fragments.
- `--no_crop`: Disable the LiDAR crop step. Use this only when the full point cloud is already clean enough.
- `--min_charuco_corners`: Minimum detected ChArUco corners required for an image frame. Frames below this are skipped.
- `--lidar_rmse_tolerance`: Maximum LiDAR board-pose RMSE allowed for a frame. Frames above this are rejected before calibration.
- `--lidar_distance_tolerance`: Maximum LiDAR circle-spacing error allowed for a frame. Frames above this are rejected before calibration.
- `--image_rmse_tolerance`: Maximum image ChArUco reprojection RMSE allowed for a frame. Frames above this are rejected before calibration.
- `--ransac_reprojection_error`: Pixel threshold used by PnP RANSAC. Increase it only if good frames are being rejected too aggressively.
- `--ransac_iterations`: Number of PnP RANSAC iterations. Higher values are slower but can be more robust.
- `--final_inlier_threshold`: Pixel reprojection error cut after robust optimization. Points above this are treated as final outliers.
- `--robust_f_scale`: Soft loss scale for the robust least-squares optimizer, in pixels. Lower values punish outliers more strongly.
- `--max_nfev`: Maximum optimizer function evaluations. Increase it if optimization stops before converging.
- `--quiet_optimizer`: Hide the verbose optimizer progress table. Use it when running many experiments.
- `--axis_length`: Length of the visualized coordinate axes in Rerun. This only affects display.
- `--point_radius`: Radius of visualized points in Rerun. This only affects display.
- `--line_radius`: Radius of visualized lines in Rerun. This only affects display.
- `--residual_vector_scale`: Scale factor for residual arrows in diagnostic Rerun views. This only affects display.
- `--no_rerun`: Disable Rerun visualization. The calibration still runs and prints metrics.
- `--output_json`: Optional path for saving the calibration result as JSON. Leave unset to skip JSON output.
- `--output_npz`: Path for saving the calibration result as NPZ. Set it to `none`, `null`, or an empty string to skip NPZ output.
