"""Architecture-specific image preparation with explicit coordinate transforms."""

from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np


@dataclass(frozen=True)
class Transform:
    source_width: int
    source_height: int
    scale_x: float
    scale_y: float
    left: int = 0
    top: int = 0

    def restore_xyxy(self, boxes: np.ndarray) -> np.ndarray:
        restored = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
        restored[:, [0, 2]] = (restored[:, [0, 2]] - self.left) / self.scale_x
        restored[:, [1, 3]] = (restored[:, [1, 3]] - self.top) / self.scale_y
        restored[:, [0, 2]] = np.clip(restored[:, [0, 2]], 0, self.source_width)
        restored[:, [1, 3]] = np.clip(restored[:, [1, 3]], 0, self.source_height)
        return restored


def gamma_correction(image_bgr: np.ndarray, gamma: float = 0.7) -> np.ndarray:
    """Apply O=255*(I/255)^gamma with a uint8 lookup table."""
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    values = np.arange(256, dtype=np.float32) / 255.0
    table = np.clip(np.rint(np.power(values, gamma) * 255.0), 0, 255).astype(np.uint8)
    return cv2.LUT(image_bgr, table)


def clahe_luminance(
    image_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE only to CIE Lab luminance to limit colour distortion."""
    if clip_limit <= 0 or min(tile_grid_size) <= 0:
        raise ValueError("CLAHE clip_limit and tile_grid_size must be positive")
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    luminance, channel_a, channel_b = cv2.split(lab)
    equalized = cv2.createCLAHE(
        clipLimit=float(clip_limit), tileGridSize=tuple(map(int, tile_grid_size))
    ).apply(luminance)
    return cv2.cvtColor(cv2.merge((equalized, channel_a, channel_b)), cv2.COLOR_LAB2BGR)


def _dark_channel(image_float: np.ndarray, patch_size: int) -> np.ndarray:
    minimum = image_float.min(axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    return cv2.erode(minimum, kernel)


def _guided_filter_gray(
    guidance: np.ndarray, source: np.ndarray, radius: int, epsilon: float
) -> np.ndarray:
    """Linear-time grayscale guided filter implemented with OpenCV boxFilter."""
    kernel = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guidance, cv2.CV_32F, kernel, normalize=True)
    mean_p = cv2.boxFilter(source, cv2.CV_32F, kernel, normalize=True)
    mean_ip = cv2.boxFilter(guidance * source, cv2.CV_32F, kernel, normalize=True)
    covariance = mean_ip - mean_i * mean_p
    mean_ii = cv2.boxFilter(guidance * guidance, cv2.CV_32F, kernel, normalize=True)
    variance = mean_ii - mean_i * mean_i
    coefficient_a = covariance / (variance + epsilon)
    coefficient_b = mean_p - coefficient_a * mean_i
    mean_a = cv2.boxFilter(coefficient_a, cv2.CV_32F, kernel, normalize=True)
    mean_b = cv2.boxFilter(coefficient_b, cv2.CV_32F, kernel, normalize=True)
    return mean_a * guidance + mean_b


def dark_channel_dehaze(
    image_bgr: np.ndarray,
    patch_size: int = 15,
    omega: float = 0.95,
    atmosphere_fraction: float = 0.001,
    minimum_transmission: float = 0.10,
    guided_radius: int = 20,
    guided_epsilon: float = 0.001,
) -> np.ndarray:
    """CPU-oriented Dark Channel Prior dehazing with guided transmission refinement."""
    if patch_size <= 0 or patch_size % 2 == 0:
        raise ValueError("DCP patch_size must be a positive odd integer")
    if not 0 < omega <= 1 or not 0 < atmosphere_fraction <= 1:
        raise ValueError("DCP omega and atmosphere_fraction must be in (0, 1]")
    if not 0 < minimum_transmission <= 1 or guided_radius <= 0 or guided_epsilon <= 0:
        raise ValueError("Invalid DCP transmission/guided-filter parameters")
    image = image_bgr.astype(np.float32) / 255.0
    dark = _dark_channel(image, patch_size)
    count = max(1, int(dark.size * atmosphere_fraction))
    indices = np.argpartition(dark.reshape(-1), -count)[-count:]
    candidates = image.reshape(-1, 3)[indices]
    atmosphere = candidates[np.argmax(candidates.sum(axis=1))]
    atmosphere = np.maximum(atmosphere, 1.0 / 255.0)
    normalized = image / atmosphere.reshape(1, 1, 3)
    raw_transmission = 1.0 - omega * _dark_channel(normalized, patch_size)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    transmission = _guided_filter_gray(
        gray, raw_transmission.astype(np.float32), guided_radius, guided_epsilon
    )
    transmission = np.clip(transmission, minimum_transmission, 1.0)
    recovered = (image - atmosphere.reshape(1, 1, 3)) / transmission[..., None]
    recovered += atmosphere.reshape(1, 1, 3)
    return np.clip(np.rint(recovered * 255.0), 0, 255).astype(np.uint8)


def apply_enhancement(image_bgr: np.ndarray, configuration: dict | None) -> np.ndarray:
    configuration = configuration or {"method": "baseline"}
    method = str(configuration.get("method", "baseline"))
    if method == "baseline":
        return image_bgr
    if method == "gamma":
        return gamma_correction(image_bgr, gamma=float(configuration.get("gamma", 0.7)))
    if method == "clahe":
        grid = configuration.get("tile_grid_size", [8, 8])
        return clahe_luminance(
            image_bgr,
            clip_limit=float(configuration.get("clip_limit", 2.0)),
            tile_grid_size=(int(grid[0]), int(grid[1])),
        )
    if method == "dcp":
        return dark_channel_dehaze(
            image_bgr,
            patch_size=int(configuration.get("patch_size", 15)),
            omega=float(configuration.get("omega", 0.95)),
            atmosphere_fraction=float(configuration.get("atmosphere_fraction", 0.001)),
            minimum_transmission=float(configuration.get("minimum_transmission", 0.10)),
            guided_radius=int(configuration.get("guided_radius", 20)),
            guided_epsilon=float(configuration.get("guided_epsilon", 0.001)),
        )
    raise ValueError(f"Unknown enhancement method: {method}")


def letterbox_rgb_uint8_with_timing(
    image_bgr: np.ndarray,
    size: int,
    color: int = 114,
    enhancement: dict | None = None,
    return_resized: bool = False,
):
    """Resize -> enhancement -> pad/RGB, reporting enhancement separately."""
    height, width = image_bgr.shape[:2]
    ratio = min(size / width, size / height)
    resized_width = round(width * ratio)
    resized_height = round(height * ratio)
    left = (size - resized_width) // 2
    top = (size - resized_height) // 2
    started = time.perf_counter_ns()
    resized = cv2.resize(
        image_bgr, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
    )
    resized_at = time.perf_counter_ns()
    enhanced = apply_enhancement(resized, enhancement)
    enhanced_at = time.perf_counter_ns()
    padded = cv2.copyMakeBorder(
        enhanced,
        top,
        size - resized_height - top,
        left,
        size - resized_width - left,
        cv2.BORDER_CONSTANT,
        value=(color, color, color),
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    finished = time.perf_counter_ns()
    is_baseline = str((enhancement or {}).get("method", "baseline")) == "baseline"
    enhancement_ns = 0 if is_baseline else enhanced_at - resized_at
    standard_ns = finished - started if is_baseline else (resized_at - started) + (finished - enhanced_at)
    timings = {
        "enhancement_ms": enhancement_ns / 1e6,
        "standard_preprocess_ms": standard_ns / 1e6,
        "preprocess_ms": (finished - started) / 1e6,
    }
    transform = Transform(
        source_width=width,
        source_height=height,
        scale_x=resized_width / width,
        scale_y=resized_height / height,
        left=left,
        top=top,
    )
    result = (np.ascontiguousarray(rgb[None]), transform, timings)
    return result + (enhanced,) if return_resized else result


def letterbox_rgb_uint8(image_bgr: np.ndarray, size: int, color: int = 114):
    array, transform, _timings = letterbox_rgb_uint8_with_timing(
        image_bgr, size, color=color, enhancement={"method": "baseline"}
    )
    return array, transform


def stretch_rgb_float01(image_bgr: np.ndarray, size: int):
    height, width = image_bgr.shape[:2]
    resized = cv2.resize(image_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb[None]), Transform(
        source_width=width,
        source_height=height,
        scale_x=size / width,
        scale_y=size / height,
    )


def stretch_rgb_imagenet(image_bgr: np.ndarray, size: int):
    array, transform = stretch_rgb_float01(image_bgr, size)
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    array = (array - mean.reshape(1, 1, 1, 3)) / std.reshape(1, 1, 1, 3)
    return np.ascontiguousarray(array), transform
