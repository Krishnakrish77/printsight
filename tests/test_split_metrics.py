from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from printsight.modeling.metrics import (
    compute_metrics,
    expected_calibration_error,
    select_threshold,
)
from printsight.modeling.split import assign_splits


def test_grouped_splits_have_no_symbol_leakage() -> None:
    frame = pd.DataFrame(
        {
            "sample_id": [f"s{i}" for i in range(10)],
            "symbol_id": [f"sym{i // 2}" for i in range(10)],
        }
    )
    splits = assign_splits(frame, val_fraction=0.2, test_fraction=0.2, seed=42)
    assert set(splits) == {"train", "val", "test"}
    by_symbol = frame.assign(split=splits).groupby("symbol_id")["split"].nunique()
    assert (by_symbol == 1).all()
    assert splits.value_counts()["train"] > 0


def test_grouped_splits_are_stratified_by_label_and_source() -> None:
    rows = []
    for source in ("a", "b", "c"):
        for label in (0, 1):
            for index in range(10):
                symbol = f"{source}_{label}_{index}"
                for capture in range(2):
                    rows.append(
                        {
                            "sample_id": f"{symbol}_{capture}",
                            "symbol_id": symbol,
                            "source": source,
                            "is_readable": label,
                        }
                    )
    frame = pd.DataFrame(rows)
    splits = assign_splits(frame, val_fraction=0.2, test_fraction=0.2, seed=42)
    assigned = frame.assign(split=splits)

    assert (assigned.groupby("symbol_id")["split"].nunique() == 1).all()
    for split_name in ("train", "val", "test"):
        subset = assigned[assigned["split"] == split_name]
        assert set(subset["is_readable"]) == {0, 1}
        assert set(subset["source"]) == {"a", "b", "c"}


def test_grouped_splits_require_three_groups() -> None:
    frame = pd.DataFrame({"sample_id": ["a", "b"], "symbol_id": ["x", "x"]})
    with pytest.raises(ValueError):
        assign_splits(frame, val_fraction=0.2, test_fraction=0.2, seed=0)


def test_metrics_false_safe_and_false_alarm() -> None:
    y = np.array([1, 1, 0, 0])
    probs = np.array([0.9, 0.8, 0.7, 0.1])
    metrics = compute_metrics(y, probs, threshold=0.5)
    assert metrics["false_safe_rate"] == 0.5
    assert metrics["false_alarm_rate"] == 0.0
    assert metrics["roc_auc"] == 1.0


def test_calibration_error_is_zero_for_perfect_bins() -> None:
    y = np.array([0, 0, 1, 1])
    probs = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(y, probs) == 0.0


def test_select_threshold_separates_classes() -> None:
    y = np.array([0, 0, 1, 1])
    probs = np.array([0.1, 0.2, 0.8, 0.9])
    threshold = select_threshold(y, probs, metric="f1")
    assert 0.2 < threshold <= 0.8
