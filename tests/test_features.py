from __future__ import annotations

import math

import numpy as np
import pytest

from printsight.decoder import decode_image
from printsight.features import FEATURE_NAMES, extract_features


def test_feature_schema_is_stable(barcode_factory) -> None:
    image = barcode_factory("TEST-123", "Code128")
    features = extract_features(image, decode_image(image))
    assert tuple(features.keys()) == FEATURE_NAMES
    assert all(isinstance(value, float) for value in features.values())
    assert all(not math.isinf(value) for value in features.values())
    assert features["decoded"] == 1.0
    assert features["contrast_p99_p01"] > 50.0


def test_no_decode_features_are_nan_for_bbox() -> None:
    blank = np.full((200, 300, 3), 255, dtype=np.uint8)
    features = extract_features(blank, [])
    assert features["decoded"] == 0.0
    assert math.isnan(features["bbox_w"])
    assert math.isnan(features["ppm_proxy"])


def test_extract_features_rejects_invalid_image() -> None:
    with pytest.raises(ValueError):
        extract_features(np.zeros((10,), dtype=np.uint8), [])
