from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import zxingcpp
from numpy.typing import NDArray

from printsight.config import Settings, load_settings

ROOT = Path(__file__).resolve().parents[1]


def make_barcode(
    payload: str = "TEST-123",
    format_name: str = "Code128",
    *,
    scale: int = 4,
) -> NDArray[np.uint8]:
    barcode = zxingcpp.create_barcode(payload, getattr(zxingcpp.BarcodeFormat, format_name))
    raw = np.asarray(barcode.to_image(scale=scale, add_quiet_zones=True))
    if raw.ndim == 2:
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    return raw.astype(np.uint8, copy=True)


@pytest.fixture
def barcode_factory():
    return make_barcode


@pytest.fixture
def base_settings() -> Settings:
    return load_settings(ROOT / "configs" / "base.yaml")


@pytest.fixture
def tmp_settings(tmp_path: Path, base_settings: Settings) -> Settings:
    paths = base_settings.paths.model_copy(
        update={
            "raw_dir": tmp_path / "raw",
            "processed_dir": tmp_path / "processed",
            "artifacts_dir": tmp_path / "artifacts",
            "external_dir": tmp_path / "external",
            "manifest_path": tmp_path / "raw" / "manifest.jsonl",
            "dataset_path": tmp_path / "processed" / "dataset.csv",
            "splits_path": tmp_path / "processed" / "splits.json",
            "model_path": tmp_path / "artifacts" / "model.joblib",
            "model_card_path": tmp_path / "artifacts" / "model_card.json",
        }
    )
    generation = base_settings.generation.model_copy(update={"num_symbols": 30})
    labeling = base_settings.labeling.model_copy(
        update={
            "perturbations": ["downscale_0.75", "blur_1.0", "jpeg_35"],
            "min_robust_successes": 2,
        }
    )
    training = base_settings.training.model_copy(
        update={
            "val_fraction": 0.2,
            "test_fraction": 0.2,
            "n_estimators": 25,
            "num_leaves": 7,
            "min_child_samples": 1,
        }
    )
    lighting = base_settings.lighting.model_copy(update={"augment_max_records": 0})
    return base_settings.model_copy(
        update={
            "paths": paths,
            "generation": generation,
            "labeling": labeling,
            "training": training,
            "lighting": lighting,
        }
    )
