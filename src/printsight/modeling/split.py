from __future__ import annotations

import pandas as pd


def assign_splits(
    frame: pd.DataFrame,
    *,
    val_fraction: float,
    test_fraction: float,
    seed: int,
    group_column: str = "symbol_id",
) -> pd.Series:
    """Assign groups to train/val/test so no physical symbol appears in multiple splits."""
    if group_column not in frame.columns:
        raise ValueError(f"Missing group column: {group_column}")
    groups = sorted(frame[group_column].astype(str).unique())
    if len(groups) < 3:
        raise ValueError(
            f"Need at least 3 distinct {group_column} values to create train/val/test splits"
        )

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

    def _split(value: object) -> str:
        group = str(value)
        if group in test_groups:
            return "test"
        if group in val_groups:
            return "val"
        return "train"

    return frame[group_column].astype(str).map(_split)
