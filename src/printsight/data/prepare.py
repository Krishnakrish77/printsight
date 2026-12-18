from __future__ import annotations

import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import pandas as pd

from ..config import Settings
from ..decoder import decode_image
from ..features import FEATURE_NAMES, extract_features
from ..labeling import label_image
from ..lighting import LIGHTING_PRESETS, simulate_lighting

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


def _select_augmentation_indices(
    records: list[dict[str, Any]],
    max_records: int,
    seed: int,
) -> set[int]:
    if max_records <= 0:
        return set()
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        if int(record.get("eval_only", 0)):
            continue
        grouped[str(record.get("source", "unknown"))].append(index)
    rng = random.Random(seed)
    for indices in grouped.values():
        rng.shuffle(indices)
    selected: set[int] = set()
    sources = sorted(grouped)
    while len(selected) < max_records:
        progressed = False
        for source in sources:
            if grouped[source] and len(selected) < max_records:
                selected.add(grouped[source].pop())
                progressed = True
        if not progressed:
            break
    return selected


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

    augment_conditions = list(settings.lighting.augment_conditions)
    for condition in augment_conditions:
        if condition not in LIGHTING_PRESETS:
            raise ValueError(f"Unknown lighting augmentation condition: {condition}")
    selected_for_lighting = _select_augmentation_indices(
        records,
        settings.lighting.augment_max_records,
        settings.project.seed,
    )
    total_rows = len(records) + len(selected_for_lighting) * len(augment_conditions)
    prepared = 0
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

        base_seed = int(record.get("seed", index))
        tasks: list[tuple[Any, str, str, int]] = [
            (image, str(record["sample_id"]), "original", base_seed)
        ]
        if index in selected_for_lighting:
            for condition_index, condition in enumerate(augment_conditions):
                tasks.append(
                    (
                        simulate_lighting(image, condition),
                        f"{record['sample_id']}__light_{condition}",
                        condition,
                        base_seed + 100_003 * (condition_index + 1),
                    )
                )

        for task_image, sample_id, lighting_condition, seed_value in tasks:
            results = decode_image(task_image, config=settings.decoder)
            outcome = label_image(
                task_image,
                decoder_config=settings.decoder,
                labeling_config=settings.labeling,
                expected_payload=record.get("payload"),
                seed=seed_value,
                original_results=results,
            )
            features = extract_features(task_image, results)
            row: dict[str, Any] = {
                "sample_id": sample_id,
                "symbol_id": record["symbol_id"],
                "image_path": str(image_path),
                "payload": record.get("payload"),
                "format": record.get("format"),
                "source": record.get("source", "unknown"),
                "severity": record.get("severity"),
                "eval_only": int(record.get("eval_only", 0)),
                "lighting_condition": lighting_condition,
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
            prepared += 1
            if prepared % 25 == 0 or prepared == total_rows:
                logger.info("Prepared %d/%d samples", prepared, total_rows)

    columns = [
        "sample_id",
        "symbol_id",
        "image_path",
        "payload",
        "format",
        "source",
        "severity",
        "eval_only",
        "lighting_condition",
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
