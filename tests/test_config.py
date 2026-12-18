from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from printsight.config import load_settings


def test_load_base_config(base_settings) -> None:
    assert base_settings.project.seed == 42
    assert len(base_settings.labeling.perturbations) == 10
    assert base_settings.labeling.min_robust_successes == 8


def test_ensure_directories(tmp_settings) -> None:
    tmp_settings.ensure_directories()
    assert tmp_settings.paths.raw_dir.is_dir()
    assert tmp_settings.paths.artifacts_dir.is_dir()


def test_invalid_labeling_config_is_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    raw["labeling"]["perturbations"] = []
    config_path = tmp_path / "bad.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_settings(config_path)
