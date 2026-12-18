from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

ImageArray = NDArray[Any]


def _white_value(image: ImageArray) -> int | tuple[int, int, int]:
    return 255 if image.ndim == 2 else (255, 255, 255)


def downscale(image: ImageArray, rng: np.random.Generator, scale: float) -> ImageArray:
    if not 0 < scale <= 1:
        raise ValueError(f"downscale requires 0 < scale <= 1, got {scale}")
    height, width = image.shape[:2]
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def blur(image: ImageArray, rng: np.random.Generator, sigma: float) -> ImageArray:
    if sigma <= 0:
        return image.copy()
    kernel = max(3, int(round(sigma * 6)) | 1)
    return cv2.GaussianBlur(image, (kernel, kernel), sigmaX=sigma)


def jpeg_compress(image: ImageArray, rng: np.random.Generator, quality: int) -> ImageArray:
    if not 1 <= quality <= 100:
        raise ValueError(f"JPEG quality must be in [1, 100], got {quality}")
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise RuntimeError("JPEG decoding failed")
    return decoded


def rotate(image: ImageArray, rng: np.random.Generator, angle: float) -> ImageArray:
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=_white_value(image),
    )


def contrast(image: ImageArray, rng: np.random.Generator, alpha: float) -> ImageArray:
    if not 0 < alpha <= 1:
        raise ValueError(f"contrast alpha must be in (0, 1], got {alpha}")
    result = 128.0 + alpha * (image.astype(np.float32) - 128.0)
    return np.clip(result, 0, 255).astype(np.uint8)


def add_noise(image: ImageArray, rng: np.random.Generator, sigma: float) -> ImageArray:
    if sigma <= 0:
        return image.copy()
    noise = rng.normal(0.0, sigma, size=image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_glare(image: ImageArray, rng: np.random.Generator) -> ImageArray:
    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.float32)
    cx = int(rng.integers(int(width * 0.15), int(width * 0.85) + 1))
    cy = int(rng.integers(int(height * 0.15), int(height * 0.85) + 1))
    axes = (
        max(2, int(width * float(rng.uniform(0.06, 0.16)))),
        max(2, int(height * float(rng.uniform(0.06, 0.16)))),
    )
    cv2.ellipse(mask, (cx, cy), axes, 0, 0, 360, 1.0, -1)
    blurred_mask = np.asarray(
        cv2.GaussianBlur(mask, (0, 0), sigmaX=max(3.0, width * 0.015)), dtype=np.float32
    )
    blended_mask = np.clip(blurred_mask * 0.85, 0.0, 0.85)
    mask_3d = blended_mask[..., None] if image.ndim == 3 else blended_mask
    result = image.astype(np.float32) * (1.0 - mask_3d) + 255.0 * mask_3d
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_perturbation(image: ImageArray, name: str, rng: np.random.Generator) -> ImageArray:
    """Apply one named perturbation deterministically using the supplied RNG."""
    if name == "glare":
        return add_glare(image, rng)

    patterns: list[tuple[str, re.Pattern[str]]] = [
        ("downscale", re.compile(r"^downscale_(\d+(?:\.\d+)?)$")),
        ("blur", re.compile(r"^blur_(\d+(?:\.\d+)?)$")),
        ("jpeg", re.compile(r"^jpeg_(\d+)$")),
        ("rotate", re.compile(r"^rotate_(\d+(?:\.\d+)?)$")),
        ("contrast", re.compile(r"^contrast_(\d+(?:\.\d+)?)$")),
        ("noise", re.compile(r"^noise_(\d+(?:\.\d+)?)$")),
    ]
    for kind, pattern in patterns:
        match = pattern.match(name)
        if not match:
            continue
        value = float(match.group(1))
        if kind == "downscale":
            return downscale(image, rng, value)
        if kind == "blur":
            return blur(image, rng, value)
        if kind == "jpeg":
            return jpeg_compress(image, rng, int(value))
        if kind == "rotate":
            return rotate(image, rng, value)
        if kind == "contrast":
            return contrast(image, rng, value)
        if kind == "noise":
            return add_noise(image, rng, value)
    raise ValueError(f"Unknown perturbation: {name}")


def apply_perturbation_panel(
    image: ImageArray,
    names: Sequence[str],
    *,
    seed: int = 0,
) -> list[tuple[str, ImageArray]]:
    rng = np.random.default_rng(seed)
    return [(name, apply_perturbation(image, name, rng)) for name in names]
