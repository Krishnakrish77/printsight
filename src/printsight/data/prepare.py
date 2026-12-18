from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import cv2
import pandas as pd

from ..config import Settings
from ..decoder import decode_image
from ..features import FEATURE_NAMES, extract_features
from ..labeling import label_image

logger = logging.getLogger(__name__)


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_number}") from exc
    if not records:
        raise ValueError(f"Manifest is empty: {path}")
    return records


def prepare_dataset(
    settings: Settings,
    *,
    manifest_path: Path | None = None,
    dataset_path: Path | None = None,
) -> pd.DataFrame:
    """Label images and extract features into a flat CSV dataset."""
    manifest_file = manifest_path or settings.paths.manifest_path
    dataset_file = dataset_path or settings.paths.dataset_path
    dataset_file.parent.mkdir(parents=True, exist_ok=True)
    records = _read_manifest(manifest_file)

    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        image_path = Path(record["image_path"])
        if not image_path.is_absolute():
            image_path = manifest_file.parent / image_path
            if not image_path.exists():
                image_path = Path(record["image_path"])
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        results = decode_image(image, config=settings.decoder)
        outcome = label_image(
            image,
            decoder_config=settings.decoder,
            labeling_config=settings.labeling,
            expected_payload=record.get("payload"),
            seed=int(record.get("seed", index)),
            original_results=results,
        )
        features = extract_features(image, results)
        row: dict[str, Any] = {
            "sample_id": record["sample_id"],
            "symbol_id": record["symbol_id"],
            "image_path": str(image_path),
            "payload": record.get("payload"),
            "format": record.get("format"),
            "source": record.get("source", "unknown"),
            "severity": record.get("severity"),
            "eval_only": int(record.get("eval_only", 0)),
            "label": outcome.label,
            "is_readable": int(outcome.is_readable),
            "original_decoded": int(outcome.original_decoded),
            "perturbation_successes": outcome.perturbation_successes,
            "perturbation_total": outcome.perturbation_total,
            "success_rate": outcome.success_rate,
            "error": outcome.error,
        }
        row.update(features)
        rows.append(row)

        if (index + 1) % 25 == 0 or index == len(records) - 1:
            logger.info("Prepared %d/%d samples", index + 1, len(records))

    columns = [
        "sample_id",
        "symbol_id",
        "image_path",
        "payload",
        "format",
        "source",
        "severity",
        "eval_only",
        "label",
        "is_readable",
        "original_decoded",
        "perturbation_successes",
        "perturbation_total",
        "success_rate",
        "error",
        *FEATURE_NAMES,
    ]
    frame = pd.DataFrame(rows, columns=columns)
    frame.to_csv(dataset_file, index=False)
    logger.info("Wrote dataset with %d rows to %s", len(frame), dataset_file)
    return frame
