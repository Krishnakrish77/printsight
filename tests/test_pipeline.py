from __future__ import annotations

import json

import cv2
import pandas as pd

from printsight.data.generate import generate_synthetic_dataset
from printsight.data.prepare import prepare_dataset
from printsight.features import FEATURE_NAMES
from printsight.modeling.predict import ReadabilityPredictor
from printsight.modeling.train import train_model


def test_generate_prepare_train_predict(tmp_settings) -> None:
    tmp_settings.ensure_directories()
    records = generate_synthetic_dataset(tmp_settings)
    assert len(records) == 30
    assert tmp_settings.paths.manifest_path.is_file()

    frame = prepare_dataset(tmp_settings)
    assert len(frame) == 30
    assert set(FEATURE_NAMES).issubset(frame.columns)
    assert set(frame["label"]).issubset({"readable", "fragile", "unreadable"})
    assert frame["is_readable"].nunique() == 2
    assert tmp_settings.paths.dataset_path.is_file()

    metadata = train_model(tmp_settings)
    assert tmp_settings.paths.model_path.is_file()
    assert tmp_settings.paths.model_card_path.is_file()
    assert metadata["feature_names"] == list(FEATURE_NAMES)
    assert "test_metrics" in metadata
    assert "roc_auc" in metadata["test_metrics"]

    splits = json.loads(tmp_settings.paths.splits_path.read_text(encoding="utf-8"))["splits"]
    assert set(splits) == {"train", "val", "test"}
    groups = {
        name: set(data["symbol_ids"])
        for name, data in splits.items()
    }
    assert groups["train"].isdisjoint(groups["val"])
    assert groups["train"].isdisjoint(groups["test"])
    assert groups["val"].isdisjoint(groups["test"])

    saved = pd.read_csv(tmp_settings.paths.dataset_path)
    image_path = saved.iloc[0]["image_path"]
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    assert image is not None
    predictor = ReadabilityPredictor.from_path(tmp_settings.paths.model_path, tmp_settings.decoder)
    prediction = predictor.predict(image)
    assert prediction.verdict in {"Readable", "Fragile", "Unreadable"}
    assert 0.0 <= prediction.p_readable <= 1.0
    assert prediction.reasons
