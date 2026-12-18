from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import zxingcpp
from numpy.typing import NDArray

from ..config import Settings
from ..perturbations import add_glare, add_noise, blur, contrast, jpeg_compress, rotate

logger = logging.getLogger(__name__)

ImageArray = NDArray[Any]


def ean13_check_digit(first_twelve: str) -> str:
    if len(first_twelve) != 12 or not first_twelve.isdigit():
        raise ValueError("EAN-13 base must contain exactly 12 digits")
    total = sum(
        int(digit) * (1 if index % 2 == 0 else 3) for index, digit in enumerate(first_twelve)
    )
    return str((10 - total % 10) % 10)


def generate_payload(format_name: str, rng: np.random.Generator) -> str:
    if format_name == "EAN13":
        base = "".join(str(int(v)) for v in rng.integers(0, 10, size=12))
        return base + ean13_check_digit(base)
    if format_name == "Code128":
        token = "".join(f"{int(v):x}" for v in rng.integers(0, 16, size=10)).upper()
        return f"PS-{token}"
    if format_name == "QRCode":
        token = "".join(f"{int(v):x}" for v in rng.integers(0, 16, size=16))
        return f"https://example.com/p/{token}"
    raise ValueError(f"Unsupported synthetic format: {format_name}")


def _render_barcode(payload: str, format_name: str) -> ImageArray:
    fmt = getattr(zxingcpp.BarcodeFormat, format_name)
    barcode = zxingcpp.create_barcode(payload, fmt)
    raw = np.asarray(barcode.to_image(scale=3, add_quiet_zones=True))
    if raw.ndim == 2:
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    if raw.shape[2] == 4:
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
    return raw.astype(np.uint8, copy=True)


def _composite(barcode: ImageArray, rng: np.random.Generator, canvas_size: int) -> ImageArray:
    background_value = int(rng.integers(235, 256))
    canvas = np.full((canvas_size, canvas_size, 3), background_value, dtype=np.uint8)
    height, width = barcode.shape[:2]
    fraction = float(rng.uniform(0.45, 0.86))
    target_width = int(canvas_size * fraction)
    scale = target_width / max(width, 1)
    target_height = max(1, int(round(height * scale)))
    max_height = int(canvas_size * 0.65)
    if target_height > max_height:
        scale *= max_height / target_height
        target_width = max(1, int(round(width * scale)))
        target_height = max_height
    resized = cv2.resize(barcode, (target_width, target_height), interpolation=cv2.INTER_AREA)

    def _placement(available: int) -> int:
        if available <= 0:
            return 0
        margin = min(max(4, available // 4), available)
        low = margin
        high = available - margin
        if high < low:
            return available // 2
        return int(rng.integers(low, high + 1))

    x0 = _placement(canvas_size - target_width)
    y0 = _placement(canvas_size - target_height)
    canvas[y0 : y0 + target_height, x0 : x0 + target_width] = resized
    return canvas


def _degrade(image: ImageArray, rng: np.random.Generator, severity: str) -> ImageArray:
    ranges: dict[str, dict[str, Any]] = {
        "clean": {"blur": (0.0, 0.0), "contrast": (0.95, 1.0), "noise": (0.0, 0.0), "jpeg": (95, 95), "rotation": (-1.5, 1.5), "glare": 0.0},
        "mild": {"blur": (0.0, 0.7), "contrast": (0.75, 1.0), "noise": (0.0, 3.0), "jpeg": (65, 95), "rotation": (-4.0, 4.0), "glare": 0.05},
        "moderate": {"blur": (0.7, 1.5), "contrast": (0.5, 0.85), "noise": (2.0, 7.0), "jpeg": (35, 75), "rotation": (-8.0, 8.0), "glare": 0.2},
        "heavy": {"blur": (1.4, 2.4), "contrast": (0.3, 0.65), "noise": (5.0, 12.0), "jpeg": (18, 45), "rotation": (-10.0, 10.0), "glare": 0.4},
    }
    cfg = ranges[severity]
    result = image
    angle = float(rng.uniform(*cfg["rotation"]))
    if abs(angle) > 0.25:
        result = rotate(result, rng, angle)
    sigma = float(rng.uniform(*cfg["blur"]))
    if sigma > 0.05:
        result = blur(result, rng, sigma)
    alpha = float(rng.uniform(*cfg["contrast"]))
    if alpha < 0.99:
        result = contrast(result, rng, alpha)
    noise_sigma = float(rng.uniform(*cfg["noise"]))
    if noise_sigma > 0.1:
        result = add_noise(result, rng, noise_sigma)
    if rng.random() < cfg["glare"]:
        result = add_glare(result, rng)
    quality = int(rng.integers(cfg["jpeg"][0], cfg["jpeg"][1] + 1))
    if quality < 94:
        result = jpeg_compress(result, rng, quality)
    return result


def generate_synthetic_dataset(
    settings: Settings,
    *,
    num_symbols: int | None = None,
    output_dir: Path | None = None,
    manifest_path: Path | None = None,
) -> list[dict[str, Any]]:
    cfg = settings.generation
    count = num_symbols if num_symbols is not None else cfg.num_symbols
    out_dir = output_dir or settings.paths.raw_dir
    manifest_file = manifest_path or settings.paths.manifest_path
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(settings.project.seed)
    severities = ("clean", "mild", "moderate", "heavy")
    probabilities = (0.15, 0.25, 0.3, 0.3)

    records: list[dict[str, Any]] = []
    for index in range(count):
        format_name = cfg.formats[index % len(cfg.formats)]
        payload = generate_payload(format_name, rng)
        barcode = _render_barcode(payload, format_name)
        scene = _composite(barcode, rng, cfg.canvas_size)
        severity = str(rng.choice(severities, p=probabilities))
        image = _degrade(scene, rng, severity)
        sample_id = f"syn_{index:06d}"
        symbol_id = f"symbol_{index:06d}"
        image_path = out_dir / f"{sample_id}.png"
        ok = cv2.imwrite(str(image_path), image)
        if not ok:
            raise RuntimeError(f"Failed to write synthetic image: {image_path}")
        record = {
            "sample_id": sample_id,
            "symbol_id": symbol_id,
            "image_path": str(image_path),
            "format": format_name,
            "payload": payload,
            "source": "synthetic",
            "severity": severity,
            "seed": int(rng.integers(0, 2**31 - 1)),
        }
        records.append(record)

    with manifest_file.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")

    logger.info("Generated %d synthetic samples in %s", len(records), out_dir)
    return records
