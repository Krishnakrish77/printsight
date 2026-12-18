from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from .lighting import LIGHTING_FEATURE_NAMES, analyze_lighting
from .schemas import DecodeResult

ImageArray = NDArray[Any]

FEATURE_NAMES: tuple[str, ...] = (
    "width",
    "height",
    "aspect_ratio",
    "min_dim",
    "megapixels",
    "gray_mean",
    "gray_std",
    "gray_p01",
    "gray_p50",
    "gray_p99",
    "contrast_p99_p01",
    "dark_fraction",
    "bright_fraction",
    "clipped_fraction",
    "glare_fraction",
    "laplacian_var",
    "blur_score",
    "sobel_mean",
    "edge_density",
    "noise_estimate",
    "decoded",
    "num_results",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
    "bbox_area_ratio",
    "bbox_aspect_ratio",
    "abs_rotation",
    "ec_level_code",
    "is_2d",
    "is_1d",
    "ppm_proxy",
    *LIGHTING_FEATURE_NAMES,
)

_MATRIX_FORMATS = {"QR Code", "Data Matrix", "Aztec", "PDF417", "MaxiCode"}
_LINEAR_FORMATS = {
    "EAN-13",
    "EAN-8",
    "UPC-A",
    "UPC-E",
    "Code 128",
    "Code 39",
    "Code 93",
    "Codabar",
    "ITF",
    "DataBar",
    "DataBar Expanded",
    "DataBar Limited",
}
_EC_LEVEL_CODES = {"L": 1.0, "M": 2.0, "Q": 3.0, "H": 4.0}
_PPM_MODULES = {"EAN-13": 95.0, "EAN-8": 67.0, "UPC-A": 95.0}


def _gray(image: ImageArray) -> NDArray[np.uint8]:
    if image.ndim == 2:
        return np.asarray(image, dtype=np.uint8)
    return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), dtype=np.uint8)


def _finite(value: float) -> float:
    return float(value) if math.isfinite(value) else float("nan")


def _glare_fraction(gray: NDArray[np.uint8], bbox: tuple[float, float, float, float] | None) -> float:
    height, width = gray.shape[:2]
    if bbox is None:
        region = gray
    else:
        x, y, w, h = bbox
        x0 = max(0, int(round(x + 0.05 * w)))
        x1 = min(width, int(round(x + 0.95 * w)))
        y0 = max(0, int(round(y + 0.05 * h)))
        y1 = min(height, int(round(y + 0.95 * h)))
        region = gray if x1 <= x0 or y1 <= y0 else gray[y0:y1, x0:x1]
    return float(np.mean(region >= 250))


def _select_primary(results: Sequence[DecodeResult]) -> DecodeResult | None:
    for result in results:
        if result.valid and result.text:
            return result
    return results[0] if results else None


def extract_features(
    image: ImageArray,
    results: Sequence[DecodeResult] = (),
) -> dict[str, float]:
    """Extract a fixed-order, numeric feature vector from an image and decode results."""
    arr = np.asarray(image)
    if arr.ndim not in (2, 3) or arr.size == 0:
        raise ValueError("Image must be a non-empty 2D or 3D array")

    height, width = arr.shape[:2]
    gray_u8 = _gray(arr)
    gray = gray_u8.astype(np.float32)

    primary = _select_primary(results)
    decoded = primary is not None and primary.valid
    bbox = primary.bbox if decoded and primary is not None else None

    gray_mean = float(np.mean(gray))
    gray_std = float(np.std(gray))
    p01, p50, p99 = (float(v) for v in np.percentile(gray, [1, 50, 99]))
    contrast = p99 - p01

    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    blur_score = laplacian_var / (contrast + 1.0)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mean = float(np.mean(np.hypot(grad_x, grad_y)))
    edges = cv2.Canny(gray_u8, 50, 150)
    edge_density = float(np.mean(edges > 0))
    residual = gray - cv2.GaussianBlur(gray, (0, 0), 1.5)
    noise_estimate = float(np.std(residual))

    if bbox is not None:
        bbox_x, bbox_y, bbox_w, bbox_h = (float(v) for v in bbox)
        bbox_area_ratio = float((bbox_w * bbox_h) / float(width * height))
        bbox_aspect_ratio = float(bbox_w / max(bbox_h, 1.0))
    else:
        bbox_x = bbox_y = bbox_w = bbox_h = float("nan")
        bbox_area_ratio = float("nan")
        bbox_aspect_ratio = float("nan")

    fmt = primary.format if primary is not None else None
    rotation = primary.rotation if primary is not None else None
    ec_level = primary.ec_level if primary is not None else None
    is_2d = 1.0 if fmt in _MATRIX_FORMATS else 0.0
    is_1d = 1.0 if fmt in _LINEAR_FORMATS else 0.0
    ppm_proxy = float("nan")
    if fmt in _PPM_MODULES and bbox is not None and bbox_w > 0:
        ppm_proxy = float(bbox_w / _PPM_MODULES[fmt])

    lighting = analyze_lighting(arr, bbox)

    values = {
        "width": float(width),
        "height": float(height),
        "aspect_ratio": float(width / max(height, 1)),
        "min_dim": float(min(width, height)),
        "megapixels": float(width * height / 1_000_000.0),
        "gray_mean": gray_mean,
        "gray_std": gray_std,
        "gray_p01": p01,
        "gray_p50": p50,
        "gray_p99": p99,
        "contrast_p99_p01": contrast,
        "dark_fraction": float(np.mean(gray_u8 < 64)),
        "bright_fraction": float(np.mean(gray_u8 > 200)),
        "clipped_fraction": float(np.mean((gray_u8 <= 2) | (gray_u8 >= 253))),
        "glare_fraction": _glare_fraction(gray_u8, bbox),
        "laplacian_var": laplacian_var,
        "blur_score": blur_score,
        "sobel_mean": sobel_mean,
        "edge_density": edge_density,
        "noise_estimate": noise_estimate,
        "decoded": 1.0 if decoded else 0.0,
        "num_results": float(len(results)),
        "bbox_x": bbox_x,
        "bbox_y": bbox_y,
        "bbox_w": bbox_w,
        "bbox_h": bbox_h,
        "bbox_area_ratio": bbox_area_ratio,
        "bbox_aspect_ratio": bbox_aspect_ratio,
        "abs_rotation": abs(float(rotation)) if rotation is not None else float("nan"),
        "ec_level_code": _EC_LEVEL_CODES.get((ec_level or "").strip().upper(), 0.0),
        "is_2d": is_2d,
        "is_1d": is_1d,
        "ppm_proxy": ppm_proxy,
        **lighting.as_features(),
    }
    return {name: _finite(values[name]) for name in FEATURE_NAMES}
