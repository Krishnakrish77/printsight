from __future__ import annotations

import numpy as np
import pytest

from printsight.lighting import (
    LIGHTING_FEATURE_NAMES,
    LIGHTING_PRESETS,
    LightingDiagnostics,
    analyze_lighting,
    lighting_warnings,
    simulate_lighting,
)


def test_lighting_diagnostics_on_clean_barcode(barcode_factory) -> None:
    image = barcode_factory("LIGHT-123", "Code128")
    diagnostics = analyze_lighting(image)
    assert set(diagnostics.as_features()) == set(LIGHTING_FEATURE_NAMES)
    assert diagnostics.gray_contrast > 100.0
    assert diagnostics.red_channel_contrast > 100.0
    assert diagnostics.specular_highlight_fraction < 0.03
    assert diagnostics.illumination_unevenness < 0.05
    assert lighting_warnings(diagnostics) == []


def test_lighting_diagnostics_detect_glare_and_uneven_light(barcode_factory) -> None:
    image = barcode_factory("LIGHT-456", "Code128")
    height, width = image.shape[:2]
    glary = image.copy()
    cv2_mask = np.zeros((height, width), dtype=np.uint8)
    cv2_mask[height // 3 : (height * 2) // 3, width // 3 : (width * 2) // 3] = 255
    glary[cv2_mask > 0] = 255
    diagnostics = analyze_lighting(glary)
    assert diagnostics.specular_highlight_fraction > 0.0
    assert any("highlight" in warning for warning in lighting_warnings(diagnostics))

    ramp = np.linspace(40, 255, width, dtype=np.float32)[None, :, None]
    uneven = np.clip(image.astype(np.float32) * (ramp / 255.0), 0, 255).astype(np.uint8)
    uneven_diagnostics = analyze_lighting(uneven)
    assert uneven_diagnostics.illumination_unevenness > 0.18
    assert any("Uneven illumination" in warning for warning in lighting_warnings(uneven_diagnostics))


def test_lighting_warning_for_red_channel_drop() -> None:
    diagnostics = LightingDiagnostics(
        gray_contrast=180.0,
        red_channel_contrast=50.0,
        red_gray_contrast_delta=-130.0,
        illumination_unevenness=0.0,
        shadow_gradient_x=0.0,
        shadow_gradient_y=0.0,
        clipped_high_fraction=0.0,
        clipped_low_fraction=0.0,
        specular_highlight_fraction=0.0,
    )
    warnings = lighting_warnings(diagnostics)
    assert any("Red-channel" in warning for warning in warnings)


def test_lighting_presets_return_valid_images(barcode_factory) -> None:
    image = barcode_factory("LIGHT-789", "Code128")
    for preset in LIGHTING_PRESETS:
        result = simulate_lighting(image, preset)
        assert result.shape == image.shape
        assert result.dtype == np.uint8
    assert np.array_equal(
        simulate_lighting(image, "red_660nm"),
        simulate_lighting(image, "red_660nm"),
    )
    with pytest.raises(ValueError):
        simulate_lighting(image, "unknown")
