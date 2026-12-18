from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from .decoder import validate_image

ImageArray = NDArray[Any]

LIGHTING_PRESETS: dict[str, str] = {
    "white_diffuse": "White diffuse (grayscale proxy)",
    "red_660nm": "Red 660 nm proxy",
    "side_45": "Oblique side lighting",
    "glare": "Specular glare",
    "low_light": "Low light + noise",
}

LIGHTING_FEATURE_NAMES: tuple[str, ...] = (
    "red_channel_contrast",
    "red_gray_contrast_delta",
    "illumination_unevenness",
    "shadow_gradient_x",
    "shadow_gradient_y",
    "clipped_high_fraction",
    "clipped_low_fraction",
    "specular_highlight_fraction",
)


@dataclass(frozen=True)
class LightingDiagnostics:
    """Standards-inspired illumination proxies (not an ISO/IEC grade)."""

    gray_contrast: float
    red_channel_contrast: float
    red_gray_contrast_delta: float
    illumination_unevenness: float
    shadow_gradient_x: float
    shadow_gradient_y: float
    clipped_high_fraction: float
    clipped_low_fraction: float
    specular_highlight_fraction: float

    def as_features(self) -> dict[str, float]:
        return {
            "red_channel_contrast": self.red_channel_contrast,
            "red_gray_contrast_delta": self.red_gray_contrast_delta,
            "illumination_unevenness": self.illumination_unevenness,
            "shadow_gradient_x": self.shadow_gradient_x,
            "shadow_gradient_y": self.shadow_gradient_y,
            "clipped_high_fraction": self.clipped_high_fraction,
            "clipped_low_fraction": self.clipped_low_fraction,
            "specular_highlight_fraction": self.specular_highlight_fraction,
        }


def _roi_slices(
    shape: tuple[int, ...],
    bbox: tuple[float, float, float, float] | None,
) -> tuple[slice, slice]:
    height, width = shape[:2]
    if bbox is None:
        return slice(0, height), slice(0, width)
    x, y, w, h = bbox
    x0 = max(0, int(round(x)))
    y0 = max(0, int(round(y)))
    x1 = min(width, int(round(x + w)))
    y1 = min(height, int(round(y + h)))
    if x1 <= x0 or y1 <= y0:
        return slice(0, height), slice(0, width)
    return slice(y0, y1), slice(x0, x1)


def _contrast(gray: NDArray[np.uint8]) -> float:
    if gray.size == 0:
        return 0.0
    p01, p99 = np.percentile(gray, [1, 99])
    return float(p99 - p01)


def _flat_region(mask: NDArray[np.bool_], local_edge: NDArray[np.float32]) -> tuple[float, float]:
    flat = (mask & (local_edge < 15.0)).astype(np.uint8)
    _, labels = cv2.connectedComponents(flat, connectivity=8)
    border_labels = np.unique(
        np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
    )
    for label in border_labels:
        if label != 0:
            flat[labels == label] = 0
    opened = cv2.morphologyEx(flat, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    return float(np.mean(flat > 0)), float(np.mean(opened > 0))


def _highlight_masks(gray: NDArray[np.uint8]) -> tuple[float, float, float]:
    """Return flat highlight, compact highlight, and flat dark fractions.

    Flat saturated/dark regions inside the symbol (low local edge energy) indicate
    clipping, while ordinary bars and spaces retain nearby edges.
    """
    height, width = gray.shape[:2]
    if min(height, width) < 8:
        return 0.0, 0.0, 0.0
    inset_y = max(1, int(round(height * 0.05)))
    inset_x = max(1, int(round(width * 0.05)))
    inner = gray[inset_y : height - inset_y, inset_x : width - inset_x]
    if min(inner.shape) < 6:
        inner = gray
    ih, iw = inner.shape[:2]

    grad_x = cv2.Sobel(inner, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(inner, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(grad_x, grad_y)
    kernel_size = max(7, int(round(min(ih, iw) * 0.10)) | 1)
    local_edge = np.asarray(
        cv2.boxFilter(magnitude, -1, (kernel_size, kernel_size)), dtype=np.float32
    )
    clipped_high, specular = _flat_region(inner >= 250, local_edge)
    clipped_low, _ = _flat_region(inner <= 2, local_edge)
    return clipped_high, specular, clipped_low


def analyze_lighting(
    image: ImageArray,
    bbox: tuple[float, float, float, float] | None = None,
) -> LightingDiagnostics:
    """Compute illumination and color-response diagnostics inside the symbol ROI."""
    arr = validate_image(image)
    bgr = arr if arr.ndim == 3 else cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    ys, xs = _roi_slices(arr.shape, bbox)
    roi = bgr[ys, xs]
    if roi.size == 0:
        roi = bgr
    gray = np.asarray(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
    red = np.asarray(roi[:, :, 2], dtype=np.uint8)

    gray_contrast = _contrast(gray)
    red_contrast = _contrast(red)

    height, width = gray.shape[:2]
    mid_y = max(1, height // 2)
    mid_x = max(1, width // 2)
    blocks = (
        gray[:mid_y, :mid_x],
        gray[:mid_y, mid_x:],
        gray[mid_y:, :mid_x],
        gray[mid_y:, mid_x:],
    )
    medians = [float(np.percentile(block, 90)) for block in blocks if block.size]
    unevenness = (max(medians) - min(medians)) / 255.0 if medians else 0.0

    left = float(np.percentile(gray[:, :mid_x], 90)) if gray[:, :mid_x].size else 0.0
    right = float(np.percentile(gray[:, mid_x:], 90)) if gray[:, mid_x:].size else 0.0
    top = float(np.percentile(gray[:mid_y, :], 90)) if gray[:mid_y, :].size else 0.0
    bottom = float(np.percentile(gray[mid_y:, :], 90)) if gray[mid_y:, :].size else 0.0
    gradient_x = (right - left) / 255.0
    gradient_y = (bottom - top) / 255.0

    clipped_high, specular, clipped_low = _highlight_masks(gray)

    return LightingDiagnostics(
        gray_contrast=gray_contrast,
        red_channel_contrast=red_contrast,
        red_gray_contrast_delta=red_contrast - gray_contrast,
        illumination_unevenness=unevenness,
        shadow_gradient_x=gradient_x,
        shadow_gradient_y=gradient_y,
        clipped_high_fraction=clipped_high,
        clipped_low_fraction=clipped_low,
        specular_highlight_fraction=specular,
    )


def lighting_warnings(diagnostics: LightingDiagnostics) -> list[str]:
    warnings: list[str] = []
    if diagnostics.gray_contrast < 80.0:
        warnings.append("Low black/white contrast inside the symbol region.")
    if diagnostics.specular_highlight_fraction > 0.01 or (
        diagnostics.clipped_high_fraction > 0.08 and diagnostics.gray_contrast < 140.0
    ):
        warnings.append("Possible specular highlights or blown-out pixels over the symbol.")
    if diagnostics.illumination_unevenness > 0.18:
        warnings.append("Uneven illumination across the symbol region.")
    if abs(diagnostics.shadow_gradient_x) > 0.18 or abs(diagnostics.shadow_gradient_y) > 0.18:
        warnings.append("Directional shadow or brightness gradient across the symbol.")
    if diagnostics.clipped_low_fraction > 0.08:
        warnings.append("Crushed shadows or clipped dark pixels inside the symbol region.")
    if (
        diagnostics.gray_contrast >= 80.0
        and diagnostics.red_channel_contrast < diagnostics.gray_contrast * 0.65
    ):
        warnings.append(
            "Red-channel (~660 nm) contrast is much lower than white-light contrast; "
            "colored ink may read poorly under red illumination."
        )
    return warnings


def simulate_lighting(image: ImageArray, preset: str) -> ImageArray:
    """Apply a deterministic visual lighting simulation; not a calibrated verifier."""
    if preset not in LIGHTING_PRESETS:
        raise ValueError(f"Unknown lighting preset: {preset}")
    arr = validate_image(image)
    bgr = arr if arr.ndim == 3 else cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    height, width = bgr.shape[:2]

    if preset == "white_diffuse":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return np.asarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), dtype=np.uint8)

    if preset == "red_660nm":
        red = bgr[:, :, 2]
        return np.asarray(cv2.merge([red, red, red]), dtype=np.uint8)

    if preset == "side_45":
        ramp = np.linspace(0.52, 1.0, width, dtype=np.float32)[None, :, None]
        result = bgr.astype(np.float32) * ramp
        return np.clip(result, 0, 255).astype(np.uint8)

    if preset == "glare":
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        cx, cy = width * 0.62, height * 0.34
        rx, ry = max(4.0, width * 0.16), max(4.0, height * 0.18)
        distance = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        mask = np.clip(1.0 - distance, 0.0, 1.0) ** 1.6 * 0.9
        mask_3d = mask[..., None]
        result = bgr.astype(np.float32) * (1.0 - mask_3d) + 255.0 * mask_3d
        return np.clip(result, 0, 255).astype(np.uint8)

    # low_light
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 6.0, size=bgr.shape).astype(np.float32)
    result = bgr.astype(np.float32) * 0.42 + noise
    return np.clip(result, 0, 255).astype(np.uint8)
