from __future__ import annotations

import numpy as np

from printsight.labeling import label_image


def test_clean_barcode_is_readable(barcode_factory, base_settings) -> None:
    image = barcode_factory("TEST-123", "Code128")
    outcome = label_image(
        image,
        decoder_config=base_settings.decoder,
        labeling_config=base_settings.labeling,
        expected_payload="TEST-123",
        seed=7,
    )
    assert outcome.original_decoded is True
    assert outcome.label == "readable"
    assert outcome.is_readable is True


def test_blank_image_is_unreadable(base_settings) -> None:
    image = np.full((240, 420, 3), 255, dtype=np.uint8)
    outcome = label_image(
        image,
        decoder_config=base_settings.decoder,
        labeling_config=base_settings.labeling,
    )
    assert outcome.label == "unreadable"
    assert outcome.original_decoded is False
    assert outcome.is_readable is False


def test_payload_mismatch_is_unreadable(barcode_factory, base_settings) -> None:
    image = barcode_factory("TEST-123", "Code128")
    outcome = label_image(
        image,
        decoder_config=base_settings.decoder,
        labeling_config=base_settings.labeling,
        expected_payload="WRONG",
    )
    assert outcome.label == "unreadable"
    assert outcome.original_decoded is False


def test_robustness_threshold_monkeypatched(barcode_factory, base_settings, monkeypatch) -> None:
    image = barcode_factory("TEST-123", "Code128")
    blank = np.full_like(image, 255)

    def panel_with(successes: int):
        def _panel(img, names, seed=0):
            return [
                (name, img.copy() if index < successes else blank.copy())
                for index, name in enumerate(names)
            ]

        return _panel

    monkeypatch.setattr("printsight.labeling.apply_perturbation_panel", panel_with(8))
    readable = label_image(
        image,
        decoder_config=base_settings.decoder,
        labeling_config=base_settings.labeling,
        expected_payload="TEST-123",
    )
    assert readable.label == "readable"
    assert readable.perturbation_successes == 8

    monkeypatch.setattr("printsight.labeling.apply_perturbation_panel", panel_with(7))
    fragile = label_image(
        image,
        decoder_config=base_settings.decoder,
        labeling_config=base_settings.labeling,
        expected_payload="TEST-123",
    )
    assert fragile.label == "fragile"
    assert fragile.is_readable is False
    assert fragile.original_decoded is True
