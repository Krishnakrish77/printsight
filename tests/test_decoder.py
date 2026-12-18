from __future__ import annotations

import numpy as np
import pytest

from printsight.config import DecoderConfig
from printsight.decoder import (
    crop_roi,
    decode_image,
    primary_result,
    resize_max_side,
    validate_image,
)


def test_decode_clean_qr(barcode_factory) -> None:
    image = barcode_factory("https://example.com/test", "QRCode")
    results = decode_image(image)
    assert results
    assert results[0].valid is True
    assert results[0].text == "https://example.com/test"
    assert results[0].format == "QR Code"
    assert results[0].bbox is not None


def test_decode_grayscale_and_format_filter(barcode_factory) -> None:
    image = barcode_factory("TEST-123", "Code128")
    gray = image[:, :, 0]
    results = decode_image(gray, config=DecoderConfig(formats=["Code128"]))
    assert any(result.valid for result in results)


def test_blank_image_returns_no_valid_result() -> None:
    blank = np.full((200, 200, 3), 255, dtype=np.uint8)
    results = decode_image(blank)
    assert all(not result.valid for result in results)


def test_primary_result_prefers_valid(barcode_factory) -> None:
    image = barcode_factory("TEST-123", "Code128")
    results = decode_image(image)
    primary = primary_result(results)
    assert primary is not None and primary.valid is True


def test_crop_roi_and_resize(barcode_factory) -> None:
    image = barcode_factory("TEST-123", "Code128")
    results = decode_image(image)
    bbox = results[0].bbox
    assert bbox is not None
    roi = crop_roi(image, bbox)
    assert roi.shape[0] <= image.shape[0]
    assert roi.shape[1] <= image.shape[1]
    small = resize_max_side(image, 100)
    assert max(small.shape[:2]) == 100


def test_decoder_library_exception_returns_no_result(monkeypatch) -> None:
    import printsight.decoder as decoder_module

    def fail(*args, **kwargs):
        raise ValueError("Codeword length exceeds field maximum")

    monkeypatch.setattr(decoder_module.zxingcpp, "read_barcodes", fail)
    blank = np.full((100, 100, 3), 255, dtype=np.uint8)
    assert decode_image(blank) == []


def test_validate_image_errors() -> None:
    with pytest.raises(ValueError):
        validate_image(np.zeros((10, 10), dtype=np.float32))
    with pytest.raises(ValueError):
        validate_image(np.zeros((10,), dtype=np.uint8))
