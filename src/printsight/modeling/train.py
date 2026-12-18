from __future__ import annotations

import json
import logging
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from .. import __version__
from ..config import Settings
from ..features import FEATURE_NAMES
from .calibration import ProbabilityCalibrator
from .metrics import compute_metrics, select_threshold
from .split import assign_splits

logger = logging.getLogger(__name__)


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _load_dataset(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Processed dataset not found: {path}")
    frame = pd.read_csv(path)
    required = {"sample_id", "symbol_id", "is_readable", *FEATURE_NAMES}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if frame.empty:
        raise ValueError("Dataset is empty")
    return frame


def train_model(
    settings: Settings,
    *,
    dataset_path: Path | None = None,
    model_path: Path | None = None,
    model_card_path: Path | None = None,
    splits_path: Path | None = None,
) -> dict[str, Any]:
    dataset_file = dataset_path or settings.paths.dataset_path
    model_file = model_path or settings.paths.model_path
    card_file = model_card_path or settings.paths.model_card_path
    splits_file = splits_path or settings.paths.splits_path
    for parent in (model_file.parent, card_file.parent, splits_file.parent):
        parent.mkdir(parents=True, exist_ok=True)

    frame = _load_dataset(dataset_file)
    frame["symbol_id"] = frame["symbol_id"].astype(str)
    frame["split"] = assign_splits(
        frame,
        val_fraction=settings.training.val_fraction,
        test_fraction=settings.training.test_fraction,
        seed=settings.project.seed,
    )

    splits_payload = {
        "seed": settings.project.seed,
        "group_column": "symbol_id",
        "splits": {
            name: {
                "n_samples": int(len(subset)),
                "symbol_ids": sorted(subset["symbol_id"].unique().tolist()),
                "sample_ids": subset["sample_id"].astype(str).tolist(),
            }
            for name, subset in frame.groupby("split", sort=True)
        },
    }
    splits_file.write_text(json.dumps(splits_payload, indent=2), encoding="utf-8")

    train_df = frame[frame["split"] == "train"].copy()
    val_df = frame[frame["split"] == "val"].copy()
    test_df = frame[frame["split"] == "test"].copy()
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Train, validation, and test splits must all be non-empty")

    y_train = train_df["is_readable"].astype(int).to_numpy()
    y_val = val_df["is_readable"].astype(int).to_numpy()
    y_test = test_df["is_readable"].astype(int).to_numpy()
    if np.unique(y_train).size < 2:
        raise ValueError("Training split must contain both readable and non-readable examples")

    feature_names = list(FEATURE_NAMES)
    x_train = train_df[feature_names].to_numpy(dtype=float)
    x_val = val_df[feature_names].to_numpy(dtype=float)
    x_test = test_df[feature_names].to_numpy(dtype=float)

    params = settings.training
    model = LGBMClassifier(
        objective="binary",
        n_estimators=params.n_estimators,
        learning_rate=params.learning_rate,
        num_leaves=params.num_leaves,
        min_child_samples=params.min_child_samples,
        random_state=params.random_state,
        n_jobs=1,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )
    model.fit(x_train, y_train)

    raw_val = np.asarray(model.predict_proba(x_val))[:, 1]
    calibrator = ProbabilityCalibrator().fit(raw_val, y_val)
    calibrated_val = calibrator.transform(raw_val)
    threshold = select_threshold(y_val, calibrated_val, metric=params.threshold_metric)

    raw_test = np.asarray(model.predict_proba(x_test))[:, 1]
    calibrated_test = calibrator.transform(raw_test)
    test_metrics = compute_metrics(y_test, calibrated_test, threshold=threshold)
    val_metrics = compute_metrics(y_val, calibrated_val, threshold=threshold)

    importances = np.asarray(model.feature_importances_, dtype=float)
    order = np.argsort(importances)[::-1]
    feature_importance = {
        feature_names[int(index)]: float(importances[int(index)])
        for index in order
        if importances[int(index)] > 0
    }

    metadata: dict[str, Any] = {
        "model_version": __version__,
        "created_at": datetime.now(UTC).isoformat(),
        "label_definition": (
            "readable = original decodes and at least min_robust_successes perturbation panel "
            "variants decode with the same payload; fragile = original decodes but fewer "
            "variants decode; unreadable = original does not decode"
        ),
        "threshold": float(threshold),
        "threshold_metric": params.threshold_metric,
        "feature_names": feature_names,
        "n_samples": int(len(frame)),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "feature_importance": dict(list(feature_importance.items())[:20]),
        "lightgbm_params": {
            "n_estimators": params.n_estimators,
            "learning_rate": params.learning_rate,
            "num_leaves": params.num_leaves,
            "min_child_samples": params.min_child_samples,
            "random_state": params.random_state,
        },
        "config": settings.model_dump(mode="json"),
    }
    metadata = _json_safe(metadata)

    artifact = {
        "model": model,
        "calibrator": calibrator,
        "feature_names": feature_names,
        "threshold": float(threshold),
        "metadata": metadata,
    }
    joblib.dump(artifact, model_file)
    card_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    logger.info(
        "Saved model to %s (threshold=%.3f, test AUROC=%.3f, test ECE=%.3f)",
        model_file,
        threshold,
        test_metrics["roc_auc"],
        test_metrics["ece"],
    )
    return metadata
