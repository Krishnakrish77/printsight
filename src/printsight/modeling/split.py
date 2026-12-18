from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def _random_group_split(
    groups: list[str],
    *,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[str, str]:
    rng = pd.Series(groups).sample(frac=1.0, random_state=seed).tolist()
    n = len(rng)
    n_test = max(1, int(round(n * test_fraction))) if test_fraction > 0 else 0
    n_val = max(1, int(round(n * val_fraction))) if val_fraction > 0 else 0
    if n_test + n_val >= n:
        n_test = 1 if test_fraction > 0 else 0
        n_val = 1 if val_fraction > 0 else 0
    if n_test + n_val >= n:
        raise ValueError("Not enough groups to leave at least one training group")

    test_groups = set(rng[:n_test])
    val_groups = set(rng[n_test : n_test + n_val])
    return {
        group: ("test" if group in test_groups else "val" if group in val_groups else "train")
        for group in groups
    }


def _group_table(
    frame: pd.DataFrame,
    *,
    group_column: str,
) -> pd.DataFrame:
    table = pd.DataFrame({"group": frame[group_column].astype(str).to_numpy()})
    if "is_readable" in frame.columns:
        table["label"] = pd.to_numeric(frame["is_readable"], errors="coerce").fillna(0).to_numpy()
    if "source" in frame.columns:
        table["source"] = frame["source"].fillna("unknown").astype(str).to_numpy()
    grouped = table.groupby("group", sort=True)
    result = pd.DataFrame({"group": sorted(table["group"].unique())}).set_index("group")
    if "label" in table.columns:
        result["majority_label"] = (grouped["label"].mean() >= 0.5).astype(int)
    if "source" in table.columns:
        result["source"] = grouped["source"].agg(lambda values: values.mode().iloc[0])
    return result.reset_index()


def _stratified_group_split(
    group_table: pd.DataFrame,
    *,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[str, str]:
    groups = group_table["group"].tolist()
    fractions = [fraction for fraction in (val_fraction, test_fraction) if fraction > 0]
    if not fractions:
        return {group: "train" for group in groups}

    n_splits = max(3, int(round(1.0 / min(fractions))))
    n_splits = min(n_splits, len(groups))
    n_test_folds = max(1, int(round(test_fraction * n_splits))) if test_fraction > 0 else 0
    n_val_folds = max(1, int(round(val_fraction * n_splits))) if val_fraction > 0 else 0
    if n_test_folds + n_val_folds >= n_splits:
        n_splits = min(len(groups), n_test_folds + n_val_folds + 1)
        n_test_folds = max(1, int(round(test_fraction * n_splits))) if test_fraction > 0 else 0
        n_val_folds = max(1, int(round(val_fraction * n_splits))) if val_fraction > 0 else 0
    if n_test_folds + n_val_folds >= n_splits:
        raise ValueError("Not enough groups to create stratified train/val/test splits")

    if "majority_label" not in group_table.columns:
        return _random_group_split(
            groups,
            val_fraction=val_fraction,
            test_fraction=test_fraction,
            seed=seed,
        )

    stratification = group_table["majority_label"].astype(str)
    if "source" in group_table.columns:
        combined = group_table["source"].astype(str) + "__" + stratification
        if combined.value_counts().min() >= n_splits:
            stratification = combined

    if stratification.value_counts().min() < n_splits:
        return _random_group_split(
            groups,
            val_fraction=val_fraction,
            test_fraction=test_fraction,
            seed=seed,
        )

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_assignments = np.full(len(group_table), -1, dtype=int)
    for fold, (_, held_out) in enumerate(
        splitter.split(group_table, y=stratification.to_numpy(), groups=group_table["group"].to_numpy())
    ):
        fold_assignments[held_out] = fold

    test_folds = set(range(min(n_test_folds, n_splits)))
    val_folds = set(range(n_test_folds, min(n_test_folds + n_val_folds, n_splits)))
    result: dict[str, str] = {}
    for group, fold in zip(group_table["group"], fold_assignments, strict=True):
        if fold in test_folds:
            result[str(group)] = "test"
        elif fold in val_folds:
            result[str(group)] = "val"
        else:
            result[str(group)] = "train"
    return result


def assign_splits(
    frame: pd.DataFrame,
    *,
    val_fraction: float,
    test_fraction: float,
    seed: int,
    group_column: str = "symbol_id",
) -> pd.Series:
    """Assign groups to train/val/test without symbol leakage.

    Splits are grouped by ``group_column`` and stratified by readability label
    and source when those columns are available. Groups with the same physical
    symbol always land in the same split.
    """
    if group_column not in frame.columns:
        raise ValueError(f"Missing group column: {group_column}")
    groups = sorted(frame[group_column].astype(str).unique())
    if len(groups) < 3:
        raise ValueError(
            f"Need at least 3 distinct {group_column} values to create train/val/test splits"
        )

    group_table = _group_table(frame, group_column=group_column)
    mapping: Mapping[str, str] = _stratified_group_split(
        group_table,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )
    return frame[group_column].astype(str).map(mapping)
