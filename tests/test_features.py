from __future__ import annotations

import math

import numpy as np
import pytest

from printsight.decoder import decode_image
from printsight.features import FEATURE_NAMES, extract_features
from printsight.modeling.predict import explain_features


def test_feature_schema_is_stable(barcode_factory) -> None:
    image = barcode_factory("TEST-123", "Code128")
    features = extract_features(image, decode_image(image))
    assert tuple(features.keys()) == FEATURE_NAMES
    assert all(isinstance(value, float) for value in features.values())
    assert all(not math.isinf(value) for value in features.values())
    assert features["decoded"] == 1.0
    assert features["contrast_p99_p01"] > 50.0
    assert features["red_channel_contrast"] > 50.0
    assert features["specular_highlight_fraction"] < 0.05


def test_no_decode_features_are_nan_for_bbox() -> None:
    blank = np.full((200, 300, 3), 255, dtype=np.uint8)
    features = extract_features(blank, [])
    assert features["decoded"] == 0.0
    assert math.isnan(features["bbox_w"])
    assert math.isnan(features["ppm_proxy"])


def test_extract_features_rejects_invalid_image() -> None:
    with pytest.raises(ValueError):
        extract_features(np.zeros((10,), dtype=np.uint8), [])


def test_explanation_ignores_clean_white_background() -> None:
    features = {
        "blur_score": 1.0,
        "contrast_p99_p01": 255.0,
        "glare_fraction": 0.52,
        "clipped_fraction": 1.0,
        "ppm_proxy": 4.0,
        "bbox_w": 300.0,
        "abs_rotation": 180.0,
    }
    reasons = explain_features(features, decoded=True)
    assert reasons == ["Decoder succeeded and image-quality features are within typical ranges."]


def test_explanation_flags_real_quality_problems() -> None:
    features = {
        "blur_score": 0.05,
        "contrast_p99_p01": 50.0,
        "glare_fraction": 0.2,
        "clipped_fraction": 0.2,
        "ppm_proxy": 1.0,
        "bbox_w": 50.0,
        "abs_rotation": 30.0,
    }
    reasons = explain_features(features, decoded=True)
    assert any("blurry" in reason for reason in reasons)
    assert any("Low contrast" in reason for reason in reasons)
    assert any("glare" in reason for reason in reasons)
    assert any("Clipping" in reason for reason in reasons)
    assert any("rotated" in reason for reason in reasons)
