"""ZMQ depth server backed by a Fast-FoundationStereo model.

Serves the ``compute_stereo`` route from ``tso_robotics_sockets``: requests
carry a compressed rectified stereo pair plus flags selecting which outputs
to return (disparity, depth, point cloud).

Run from the repository root with either a calibration file or explicit
camera parameters:

    python -m tso_inference.depth_server \\
        --model-path weights/23-36-37/model_best_bp2_serialize.pth \\
        --calibration-path <opencv_stereo_calibration.yml>
"""

import argparse
import dataclasses
import logging
from pathlib import Path
from typing import Any, Optional

import zmq
from tso_robotics_sockets import (
    CompressionType,
    ServerRoute,
    SocketServer,
    StereoRequestKey,
    StereoResponseKey,
    compress_array,
    decompress_array,
)

from tso_inference.camera_parameters import StereoCameraParameters
from tso_inference.point_cloud import depth_to_point_cloud
from tso_inference.stereo_model import StereoDisparityModel

logger = logging.getLogger(__name__)


class DepthServer(SocketServer):
    """Answers stereo depth requests over a ZMQ reply socket.

    Each ``compute_stereo`` request is decompressed, run through the
    disparity model once, and answered with the subset of outputs the
    client asked for, compressed with the request's compression type.

    Args:
        disparity_model: Stereo disparity estimator.
        camera_parameters: Rectified rig geometry for depth conversion.
        ip_address: Interface to bind.
        port: TCP port to bind.
        max_point_cloud_depth_meters: Depth cutoff for point cloud output.
        context: Shared zmq context; if ``None``, the process singleton
            is used.
    """

    def __init__(
        self,
        disparity_model: StereoDisparityModel,
        camera_parameters: StereoCameraParameters,
        ip_address: str = "0.0.0.0",
        port: int = 5555,
        max_point_cloud_depth_meters: float = 10.0,
        context: Optional[zmq.Context] = None,
    ):
        super().__init__(
            ip_address=ip_address, port=port, max_workers=1, context=context
        )
        self.disparity_model = disparity_model
        self.camera_parameters = camera_parameters
        self.max_point_cloud_depth_meters = max_point_cloud_depth_meters
        self.add_route(
            ServerRoute.COMPUTE_STEREO.value,
            self.compute_stereo,
            blocking=True,
        )

    def compute_stereo(
        self, request: dict[str, Any]
    ) -> tuple[bool, dict[str, Any]]:
        """Handle a stereo computation request.

        Args:
            request: Payload with compressed left/right images, the
                compression type, and flags for the requested outputs.

        Returns:
            Success flag and response payload with the requested maps
            compressed using the request's compression type.
        """
        compression_type = request.get(
            StereoRequestKey.COMPRESSION_TYPE.value,
            CompressionType.RAW.value,
        )
        want_disparity = bool(
            request.get(StereoRequestKey.REQUEST_DISPARITY.value, False)
        )
        want_depth = bool(
            request.get(StereoRequestKey.REQUEST_DEPTH.value, False)
        )
        want_point_cloud = bool(
            request.get(StereoRequestKey.REQUEST_POINT_CLOUD.value, False)
        )
        if not (want_disparity or want_depth or want_point_cloud):
            raise ValueError(
                "Stereo request must ask for at least one of disparity, "
                "depth, or point cloud"
            )
        left_image = decompress_array(
            request[StereoRequestKey.LEFT_IMG.value], compression_type
        )
        right_image = decompress_array(
            request[StereoRequestKey.RIGHT_IMG.value], compression_type
        )
        disparity_map = self.disparity_model.compute_disparity(
            left_image=left_image, right_image=right_image
        )
        response: dict[str, Any] = {
            StereoResponseKey.COMPRESSION_TYPE.value: compression_type
        }
        if want_disparity:
            response[StereoResponseKey.DISPARITY_MAP.value] = compress_array(
                disparity_map, method=compression_type, as_base64=True
            )
        if want_depth or want_point_cloud:
            depth_map = self.camera_parameters.disparity_to_depth(
                disparity_map=disparity_map
            )
            if want_depth:
                response[StereoResponseKey.DEPTH_MAP.value] = compress_array(
                    depth_map, method=compression_type, as_base64=True
                )
            if want_point_cloud:
                point_cloud = depth_to_point_cloud(
                    depth_map=depth_map,
                    rgb_image=left_image,
                    intrinsic_matrix=self.camera_parameters.intrinsic_matrix,
                    max_depth_meters=self.max_point_cloud_depth_meters,
                )
                response[StereoResponseKey.POINT_CLOUD.value] = compress_array(
                    point_cloud, method=compression_type, as_base64=True
                )
        return True, response


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the depth server."""
    parser = argparse.ArgumentParser(
        description="Fast-FoundationStereo depth server"
    )
    parser.add_argument("--ip", default="0.0.0.0", help="Interface to bind")
    parser.add_argument(
        "--port", type=int, default=5555, help="TCP port to bind"
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Serialized Fast-FoundationStereo checkpoint (.pth)",
    )
    parser.add_argument(
        "--device", default="cuda", help="Torch device to run the model on"
    )
    parser.add_argument(
        "--refinement-iterations",
        type=int,
        default=8,
        help="Recurrent refinement updates per forward pass",
    )
    parser.add_argument(
        "--max-disparity",
        type=int,
        default=192,
        help="Maximum disparity encoded in the cost volume",
    )
    parser.add_argument(
        "--keep-invisible",
        action="store_true",
        help="Keep disparity for pixels without a right-image correspondence",
    )
    parser.add_argument(
        "--calibration-path",
        type=Path,
        default=None,
        help="OpenCV stereo calibration file with P1/P2 projection matrices",
    )
    parser.add_argument(
        "--focal-length-pixels",
        type=float,
        default=None,
        help="Rectified focal length; overrides --calibration-path",
    )
    parser.add_argument(
        "--baseline-meters",
        type=float,
        default=None,
        help="Stereo baseline; overrides --calibration-path",
    )
    parser.add_argument(
        "--principal-point-x",
        type=float,
        default=None,
        help="Left camera principal point x; overrides --calibration-path",
    )
    parser.add_argument(
        "--principal-point-y",
        type=float,
        default=None,
        help="Left camera principal point y; overrides --calibration-path",
    )
    parser.add_argument(
        "--max-point-cloud-depth-meters",
        type=float,
        default=10.0,
        help="Depth cutoff for point cloud output",
    )
    return parser


def resolve_camera_parameters(
    arguments: argparse.Namespace,
) -> StereoCameraParameters:
    """Build camera parameters from a calibration file or explicit values.

    Explicit values act as per-field overrides when a calibration file is
    also given; without a file, all four values are required.

    Args:
        arguments: Parsed CLI arguments.

    Returns:
        Camera parameters for disparity-to-depth conversion.
    """
    explicit_values = {
        "focal_length_pixels": arguments.focal_length_pixels,
        "baseline_meters": arguments.baseline_meters,
        "principal_point_x": arguments.principal_point_x,
        "principal_point_y": arguments.principal_point_y,
    }
    overrides = {
        name: value
        for name, value in explicit_values.items()
        if value is not None
    }
    if arguments.calibration_path is not None:
        calibrated = StereoCameraParameters.from_calibration_file(
            calibration_path=arguments.calibration_path
        )
        return dataclasses.replace(calibrated, **overrides)
    if len(overrides) != len(explicit_values):
        raise ValueError(
            "Provide either --calibration-path or all of "
            "--focal-length-pixels, --baseline-meters, "
            "--principal-point-x, and --principal-point-y"
        )
    return StereoCameraParameters(
        focal_length_pixels=arguments.focal_length_pixels,
        baseline_meters=arguments.baseline_meters,
        principal_point_x=arguments.principal_point_x,
        principal_point_y=arguments.principal_point_y,
    )


def main() -> None:
    """Start the depth server from CLI arguments."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    arguments = build_argument_parser().parse_args()
    camera_parameters = resolve_camera_parameters(arguments=arguments)
    disparity_model = StereoDisparityModel(
        model_path=arguments.model_path,
        device=arguments.device,
        refinement_iterations=arguments.refinement_iterations,
        max_disparity=arguments.max_disparity,
        remove_invisible=not arguments.keep_invisible,
    )
    server = DepthServer(
        disparity_model=disparity_model,
        camera_parameters=camera_parameters,
        ip_address=arguments.ip,
        port=arguments.port,
        max_point_cloud_depth_meters=arguments.max_point_cloud_depth_meters,
    )
    logger.info(
        "Depth server listening on %s:%d", arguments.ip, arguments.port
    )
    try:
        server.run()
    except KeyboardInterrupt:
        logger.info("Shutting down depth server")
        server.stop()
        server.reply_socket.close()
        server.context.term()


if __name__ == "__main__":
    main()
