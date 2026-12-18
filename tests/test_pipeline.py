from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd

from printsight.data.generate import generate_synthetic_dataset
from printsight.data.prepare import prepare_dataset
from printsight.features import FEATURE_NAMES
from printsight.modeling.predict import ReadabilityPredictor
from printsight.modeling.train import train_model


def test_train_holds_out_eval_only_rows(tmp_settings) -> None:
    generation = tmp_settings.generation.model_copy(update={"num_symbols": 120})
    tmp_settings = tmp_settings.model_copy(update={"generation": generation})
    tmp_settings.ensure_directories()
    generate_synthetic_dataset(tmp_settings)
    frame = prepare_dataset(tmp_settings)
    frame["eval_only"] = 0
    eval_indices = frame.groupby("is_readable", group_keys=False).head(2).index
    frame.loc[eval_indices, "eval_only"] = 1
    frame.to_csv(tmp_settings.paths.dataset_path, index=False)

    metadata = train_model(tmp_settings)
    assert metadata["n_eval_only"] == len(eval_indices)
    assert metadata["eval_metrics"] is not None
    assert set(metadata["eval_metrics_by_source"]) == {"synthetic"}

    splits = json.loads(tmp_settings.paths.splits_path.read_text(encoding="utf-8"))["splits"]
    split_ids = {sample_id for part in splits.values() for sample_id in part["sample_ids"]}
    eval_ids = set(frame.loc[eval_indices, "sample_id"].astype(str))
    assert split_ids.isdisjoint(eval_ids)


def test_prepare_augments_lighting_rows(tmp_settings) -> None:
    lighting = tmp_settings.lighting.model_copy(
        update={"augment_max_records": 3, "augment_conditions": ["glare", "low_light"]}
    )
    settings = tmp_settings.model_copy(update={"lighting": lighting})
    settings.ensure_directories()
    generate_synthetic_dataset(settings)
    frame = prepare_dataset(settings)
    assert len(frame) == 30 + 3 * 2
    assert set(frame["lighting_condition"]) == {"original", "glare", "low_light"}
    assert frame["symbol_id"].nunique() == 30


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
    assert prediction.model_verdict in {"Readable", "Unreadable"}
    assert 0.0 <= prediction.p_readable <= 1.0
    assert prediction.reasons

    blank = np.full((200, 300, 3), 255, dtype=np.uint8)
    blank_prediction = predictor.predict(blank)
    assert blank_prediction.model_verdict in {"Readable", "Unreadable"}
    assert blank_prediction.decoded is False
