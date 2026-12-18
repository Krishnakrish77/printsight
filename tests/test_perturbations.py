from __future__ import annotations

import numpy as np
import pytest

from printsight.perturbations import apply_perturbation, apply_perturbation_panel


def test_perturbation_panel_is_deterministic(barcode_factory) -> None:
    image = barcode_factory()
    names = ["downscale_0.75", "blur_1.0", "jpeg_35", "rotate_7", "contrast_0.6", "noise_8", "glare"]
    first = apply_perturbation_panel(image, names, seed=123)
    second = apply_perturbation_panel(image, names, seed=123)
    for (name_a, image_a), (name_b, image_b) in zip(first, second, strict=True):
        assert name_a == name_b
        assert image_a.dtype == np.uint8
        assert image_b.dtype == np.uint8
        np.testing.assert_array_equal(image_a, image_b)


def test_downscale_reduces_shape(barcode_factory) -> None:
    image = barcode_factory()
    rng = np.random.default_rng(0)
    smaller = apply_perturbation(image, "downscale_0.5", rng)
    assert smaller.shape[0] < image.shape[0]
    assert smaller.shape[1] < image.shape[1]


def test_unknown_perturbation_raises(barcode_factory) -> None:
    with pytest.raises(ValueError):
        apply_perturbation(barcode_factory(), "not_a_perturbation", np.random.default_rng(0))
