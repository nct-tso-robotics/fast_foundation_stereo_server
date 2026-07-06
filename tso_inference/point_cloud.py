"""Point cloud construction from metric depth maps."""

import numpy as np

RGB_MAX_VALUE = 255.0


def depth_to_point_cloud(
    depth_map: np.ndarray,
    rgb_image: np.ndarray,
    intrinsic_matrix: np.ndarray,
    max_depth_meters: float,
) -> np.ndarray:
    """Back-project a depth map into a colored point cloud.

    Args:
        depth_map: Metric depth in meters, (H, W).
        rgb_image: RGB image aligned with the depth map, (H, W, 3) uint8.
        intrinsic_matrix: Pinhole intrinsics of the rectified camera, (3, 3).
        max_depth_meters: Points farther than this are discarded, as are
            points with non-positive depth.

    Returns:
        Point cloud as (N, 6) float32 with columns x, y, z, r, g, b, where
        colors are normalized to [0, 1].
    """
    height, width = depth_map.shape[:2]
    rows, columns = np.meshgrid(
        np.arange(height), np.arange(width), indexing="ij"
    )
    z = depth_map.reshape(-1)  # (H*W,)
    x = (columns.reshape(-1) - intrinsic_matrix[0, 2]) * z / (
        intrinsic_matrix[0, 0]
    )
    y = (rows.reshape(-1) - intrinsic_matrix[1, 2]) * z / (
        intrinsic_matrix[1, 1]
    )
    points = np.stack((x, y, z), axis=1)  # (H*W, 3)
    colors = rgb_image.reshape(-1, 3).astype(np.float32) / RGB_MAX_VALUE
    keep_mask = (z > 0.0) & (z <= max_depth_meters)
    return np.hstack((points[keep_mask], colors[keep_mask])).astype(
        np.float32
    )
