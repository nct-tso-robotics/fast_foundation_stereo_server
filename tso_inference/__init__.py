"""Socket-based inference services built on Fast-FoundationStereo.

Provides a ZMQ depth server that answers ``compute_stereo`` requests with
disparity, metric depth, and point cloud estimates computed from rectified
stereo image pairs.
"""

from tso_inference.camera_parameters import StereoCameraParameters
from tso_inference.depth_server import DepthServer
from tso_inference.point_cloud import depth_to_point_cloud
from tso_inference.stereo_model import StereoDisparityModel

__all__ = [
    "DepthServer",
    "StereoCameraParameters",
    "StereoDisparityModel",
    "depth_to_point_cloud",
]
