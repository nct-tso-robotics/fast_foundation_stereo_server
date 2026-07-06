"""Disparity estimation with a serialized Fast-FoundationStereo model."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

PADDING_MULTIPLE = 32
AUTOCAST_DTYPE = torch.float16
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def load_serialized_model(model_path: Path, device: str) -> torch.nn.Module:
    """Deserialize a fully pickled Fast-FoundationStereo checkpoint.

    The checkpoint pickles the model classes themselves, so the repository
    root is prepended to ``sys.path`` for ``torch.load`` to resolve the
    ``core`` modules.

    Args:
        model_path: Path to the serialized ``.pth`` checkpoint.
        device: Device the model is moved to.

    Returns:
        The stereo model in eval mode on the requested device.
    """
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    repository = str(REPOSITORY_ROOT)
    if repository not in sys.path:
        sys.path.insert(0, repository)
    model = torch.load(model_path, map_location="cpu", weights_only=False)
    return model.to(device).eval()


def compute_replicate_padding(
    height: int, width: int
) -> tuple[int, int, int, int]:
    """Compute the padding that makes both image sides divisible by 32.

    Padding is split evenly between the two sides of each dimension.

    Args:
        height: Input image height.
        width: Input image width.

    Returns:
        Padding as (left, right, top, bottom), the order expected by
        ``torch.nn.functional.pad``.
    """
    missing_height = (PADDING_MULTIPLE - height % PADDING_MULTIPLE) % (
        PADDING_MULTIPLE
    )
    missing_width = (PADDING_MULTIPLE - width % PADDING_MULTIPLE) % (
        PADDING_MULTIPLE
    )
    return (
        missing_width // 2,
        missing_width - missing_width // 2,
        missing_height // 2,
        missing_height - missing_height // 2,
    )


def mask_invisible_pixels(disparity_map: np.ndarray) -> np.ndarray:
    """Invalidate pixels whose right-image correspondence is out of frame.

    Left-image pixels near the left border can have a disparity larger than
    their column index, meaning the matching right-image pixel was never
    observed; their disparity is unreliable and is set to infinity.

    Args:
        disparity_map: Disparity in pixels, (H, W).

    Returns:
        The disparity map with invisible pixels set to infinity.
    """
    column_indices = np.arange(disparity_map.shape[1], dtype=np.float32)
    right_image_columns = column_indices[None, :] - disparity_map  # (H, W)
    disparity_map[right_image_columns < 0] = np.inf
    return disparity_map


class StereoDisparityModel:
    """Numpy-in, numpy-out wrapper around Fast-FoundationStereo inference.

    Handles padding to the resolution multiple the network requires, mixed
    precision on CUDA devices, and optional invalidation of pixels without a
    right-image correspondence.

    Args:
        model_path: Path to the serialized ``.pth`` checkpoint.
        device: Torch device string the model runs on.
        refinement_iterations: Recurrent refinement updates per forward pass;
            fewer iterations trade accuracy for speed.
        max_disparity: Maximum disparity encoded in the cost volume.
        remove_invisible: Whether to set the disparity of pixels without a
            right-image correspondence to infinity.
    """

    def __init__(
        self,
        model_path: Path,
        device: str = "cuda",
        refinement_iterations: int = 8,
        max_disparity: int = 192,
        remove_invisible: bool = True,
    ):
        self.device = device
        self.refinement_iterations = refinement_iterations
        self.remove_invisible = remove_invisible
        self.model = load_serialized_model(
            model_path=model_path, device=device
        )
        self.model.args.valid_iters = refinement_iterations
        self.model.args.max_disp = max_disparity

    def compute_disparity(
        self, left_image: np.ndarray, right_image: np.ndarray
    ) -> np.ndarray:
        """Estimate the left-image disparity map for a rectified stereo pair.

        Args:
            left_image: Rectified left RGB image, (H, W, 3) uint8.
            right_image: Rectified right RGB image, (H, W, 3) uint8.

        Returns:
            Disparity map in pixels, (H, W) float32. Invisible pixels are set
            to infinity when ``remove_invisible`` is enabled.
        """
        if left_image.shape != right_image.shape:
            raise ValueError(
                f"Left image shape {left_image.shape} does not match right "
                f"image shape {right_image.shape}"
            )
        height, width = left_image.shape[:2]
        left = (
            torch.as_tensor(left_image, device=self.device)
            .float()
            .permute(2, 0, 1)[None]  # (1, 3, H, W)
        )
        right = (
            torch.as_tensor(right_image, device=self.device)
            .float()
            .permute(2, 0, 1)[None]  # (1, 3, H, W)
        )
        pad_left, pad_right, pad_top, pad_bottom = compute_replicate_padding(
            height=height, width=width
        )
        padding = (pad_left, pad_right, pad_top, pad_bottom)
        left = functional.pad(left, padding, mode="replicate")
        right = functional.pad(right, padding, mode="replicate")
        device_type = torch.device(self.device).type
        with (
            torch.no_grad(),
            torch.autocast(
                device_type=device_type,
                dtype=AUTOCAST_DTYPE,
                enabled=device_type == "cuda",
            ),
        ):
            disparity = self.model.forward(
                left, right, iters=self.refinement_iterations, test_mode=True
            )
        disparity = disparity.float()[
            ..., pad_top : pad_top + height, pad_left : pad_left + width
        ]
        disparity_map = (
            disparity.cpu().numpy().reshape(height, width).clip(min=0.0)
        )
        if self.remove_invisible:
            disparity_map = mask_invisible_pixels(disparity_map=disparity_map)
        return disparity_map
