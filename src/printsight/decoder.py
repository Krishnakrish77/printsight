from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np
import zxingcpp
from numpy.typing import NDArray

from .config import DecoderConfig
from .schemas import DecodeResult

ImageArray = NDArray[Any]


def validate_image(image: ImageArray) -> ImageArray:
    """Return a contiguous uint8 BGR/gray image, or raise a clear error."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 image, got dtype={arr.dtype}")
    if arr.ndim == 2:
        if arr.size == 0:
            raise ValueError("Image is empty")
        return np.ascontiguousarray(arr)
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError("Image is empty")
        if arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        return np.ascontiguousarray(arr)
    raise ValueError(f"Expected a 2D grayscale or 3-channel BGR image, got shape={arr.shape}")


def _resolve_formats(formats: Sequence[str] | None) -> zxingcpp.BarcodeFormats | None:
    if not formats:
        return None
    resolved: list[zxingcpp.BarcodeFormat] = []
    for name in formats:
        if not hasattr(zxingcpp.BarcodeFormat, name):
            raise ValueError(f"Unsupported barcode format: {name}")
        resolved.append(getattr(zxingcpp.BarcodeFormat, name))
    return zxingcpp.BarcodeFormats(resolved)


def _error_name(error: object) -> str | None:
    if error is None:
        return None
    error_type = getattr(error, "type", None)
    if error_type is None:
        return str(error)
    return str(error_type).split(".")[-1]


def _error_message(error: object) -> str | None:
    if error is None:
        return None
    message = getattr(error, "message", None)
    return str(message) if message else str(error)


def _position_to_points(result: object) -> list[tuple[float, float]] | None:
    position = getattr(result, "position", None)
    if position is None:
        return None
    names = ("top_left", "top_right", "bottom_right", "bottom_left")
    points: list[tuple[float, float]] = []
    try:
        for name in names:
            point = getattr(position, name)
            points.append((float(point.x), float(point.y)))
    except (AttributeError, TypeError, ValueError):
        return None
    return points


def _bbox_from_points(
    points: list[tuple[float, float]] | None, width: int, height: int
) -> tuple[float, float, float, float] | None:
    if not points:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0 = max(0.0, min(xs))
    y0 = max(0.0, min(ys))
    x1 = min(float(width), max(xs) + 1.0)
    y1 = min(float(height), max(ys) + 1.0)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


def _to_decode_result(result: Any, width: int, height: int) -> DecodeResult:
    error = getattr(result, "error", None)
    points = _position_to_points(result)
    bbox = _bbox_from_points(points, width, height)
    extra = getattr(result, "extra", None)
    rotation = getattr(result, "rotation", None)
    ec_level = getattr(result, "ec_level", None)
    return DecodeResult(
        valid=bool(getattr(result, "valid", False)),
        text=getattr(result, "text", None),
        format=str(result.format) if getattr(result, "format", None) is not None else None,
        bbox=bbox,
        rotation=float(rotation) if rotation is not None else None,
        ec_level=str(ec_level) if ec_level else None,
        error_type=_error_name(error),
        error_message=_error_message(error),
        position=points,
        extra=dict(extra) if isinstance(extra, dict) and extra else None,
    )


def decode_image(
    image: ImageArray,
    *,
    config: DecoderConfig | None = None,
    formats: Sequence[str] | None = None,
) -> list[DecodeResult]:
    """Decode all barcodes in an image.

    Images are interpreted as BGR when 3-channel, matching OpenCV.
    """
    cfg = config or DecoderConfig()
    arr = validate_image(image)
    resolved_formats = _resolve_formats(formats if formats is not None else cfg.formats)
    try:
        if resolved_formats is not None:
            results = zxingcpp.read_barcodes(
                arr,
                formats=resolved_formats,
                try_rotate=cfg.try_rotate,
                try_downscale=cfg.try_downscale,
                try_invert=cfg.try_invert,
                return_errors=cfg.return_errors,
            )
        else:
            results = zxingcpp.read_barcodes(
                arr,
                try_rotate=cfg.try_rotate,
                try_downscale=cfg.try_downscale,
                try_invert=cfg.try_invert,
                return_errors=cfg.return_errors,
            )
    except (RuntimeError, ValueError):
        # zxing-cpp can raise on pathological/perturbed images; treat as no decode.
        return []
    height, width = arr.shape[:2]
    return [_to_decode_result(result, width, height) for result in results]


def primary_result(results: Sequence[DecodeResult]) -> DecodeResult | None:
    valid = [result for result in results if result.valid and result.text]
    if valid:
        return valid[0]
    return results[0] if results else None


def crop_roi(
    image: ImageArray,
    bbox: tuple[float, float, float, float] | None,
    *,
    margin_ratio: float = 0.08,
) -> ImageArray:
    if bbox is None:
        return image.copy()
    height, width = image.shape[:2]
    x, y, w, h = bbox
    margin_x = w * margin_ratio
    margin_y = h * margin_ratio
    x0 = max(0, int(np.floor(x - margin_x)))
    y0 = max(0, int(np.floor(y - margin_y)))
    x1 = min(width, int(np.ceil(x + w + margin_x)))
    y1 = min(height, int(np.ceil(y + h + margin_y)))
    if x1 <= x0 or y1 <= y0:
        return image.copy()
    return image[y0:y1, x0:x1].copy()


def resize_max_side(image: ImageArray, max_side: int) -> ImageArray:
    if max_side <= 0:
        raise ValueError("max_side must be positive")
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
