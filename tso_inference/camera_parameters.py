"""Stereo camera geometry for converting disparity into metric depth."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MINIMUM_VALID_DISPARITY_PIXELS = 1e-3
DISPARITY_EPSILON = 1e-6
LEFT_PROJECTION_NODE = "P1"
RIGHT_PROJECTION_NODE = "P2"


@dataclass(frozen=True)
class StereoCameraParameters:
    """Rectified stereo rig parameters used to convert disparity to depth.

    Args:
        focal_length_pixels: Focal length of the rectified left camera.
        baseline_meters: Distance between the left and right cameras.
        principal_point_x: Horizontal principal point of the left camera.
        principal_point_y: Vertical principal point of the left camera.
    """

    focal_length_pixels: float
    baseline_meters: float
    principal_point_x: float
    principal_point_y: float

    @classmethod
    def from_calibration_file(
        cls, calibration_path: Path
    ) -> "StereoCameraParameters":
        """Load parameters from an OpenCV stereo calibration file.

        Args:
            calibration_path: OpenCV FileStorage yaml containing the rectified
                projection matrices ``P1`` and ``P2``.

        Returns:
            Parameters extracted from the rectified projection matrices.
        """
        if not Path(calibration_path).is_file():
            raise FileNotFoundError(
                f"Calibration file not found: {calibration_path}"
            )
        storage = cv2.FileStorage(str(calibration_path), cv2.FILE_STORAGE_READ)
        left_projection = storage.getNode(LEFT_PROJECTION_NODE).mat()
        right_projection = storage.getNode(RIGHT_PROJECTION_NODE).mat()
        storage.release()
        if left_projection is None or right_projection is None:
            raise ValueError(
                f"Calibration file {calibration_path} is missing the "
                f"{LEFT_PROJECTION_NODE} or {RIGHT_PROJECTION_NODE} "
                "projection matrix"
            )
        focal_length_pixels = float(left_projection[0, 0])
        return cls(
            focal_length_pixels=focal_length_pixels,
            baseline_meters=float(
                -right_projection[0, 3] / focal_length_pixels
            ),
            principal_point_x=float(left_projection[0, 2]),
            principal_point_y=float(left_projection[1, 2]),
        )

    @property
    def intrinsic_matrix(self) -> np.ndarray:
        """Pinhole intrinsic matrix of the rectified left camera, (3, 3)."""
        return np.array(
            [
                [self.focal_length_pixels, 0.0, self.principal_point_x],
                [0.0, self.focal_length_pixels, self.principal_point_y],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    def disparity_to_depth(self, disparity_map: np.ndarray) -> np.ndarray:
        """Convert a disparity map in pixels to metric depth in meters.

        Pixels with near-zero or infinite disparity (occluded or invisible
        regions) map to zero depth.

        Args:
            disparity_map: Disparity in pixels, (H, W).

        Returns:
            Depth in meters, (H, W) float32.
        """
        depth_map = (self.focal_length_pixels * self.baseline_meters) / (
            disparity_map + DISPARITY_EPSILON
        )
        depth_map = np.nan_to_num(depth_map, nan=0.0, posinf=0.0, neginf=0.0)
        depth_map[disparity_map < MINIMUM_VALID_DISPARITY_PIXELS] = 0.0
        return depth_map.astype(np.float32)
