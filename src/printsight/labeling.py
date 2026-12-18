from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from numpy.typing import NDArray

from .config import DecoderConfig, LabelingConfig
from .decoder import decode_image, primary_result
from .perturbations import apply_perturbation_panel
from .schemas import DecodeResult, LabelOutcome

ImageArray = NDArray[Any]


def label_image(
    image: ImageArray,
    *,
    decoder_config: DecoderConfig,
    labeling_config: LabelingConfig,
    expected_payload: str | None = None,
    seed: int = 0,
    original_results: Sequence[DecodeResult] | None = None,
) -> LabelOutcome:
    """Assign a proxy readability label using decoder + perturbation panel.

    - unreadable: reference decoder fails on the original image.
    - fragile: original decodes, but fewer than ``min_robust_successes`` perturbations decode.
    - readable: original decodes and at least ``min_robust_successes`` perturbations decode.
    """
    labeling_config.validate_perturbation_count()

    results = (
        list(original_results)
        if original_results is not None
        else decode_image(image, config=decoder_config)
    )
    candidates = [result for result in results if result.valid and result.text]
    if expected_payload is not None:
        candidates = [result for result in candidates if result.text == expected_payload]

    if not candidates:
        any_result = primary_result(results)
        error = None
        if any_result is not None:
            error = any_result.error_message or any_result.error_type
        elif expected_payload is not None:
            error = "No valid decode matching expected payload"
        return LabelOutcome(
            label="unreadable",
            is_readable=False,
            original_decoded=False,
            expected_payload=expected_payload,
            perturbation_total=len(labeling_config.perturbations),
            error=error or "Reference decoder found no valid barcode",
        )

    primary = candidates[0]
    target_text = primary.text
    perturbation_results: dict[str, bool] = {}
    successes = 0
    panel = apply_perturbation_panel(image, labeling_config.perturbations, seed=seed)
    for name, perturbed in panel:
        results = decode_image(perturbed, config=decoder_config)
        ok = any(result.valid and result.text == target_text for result in results)
        perturbation_results[name] = ok
        successes += int(ok)

    total = len(panel)
    success_rate = successes / total if total else 0.0
    label: Literal["readable", "fragile", "unreadable"]
    if total == 0 or successes >= labeling_config.min_robust_successes:
        label = "readable"
        is_readable = True
    else:
        label = "fragile"
        is_readable = False

    return LabelOutcome(
        label=label,
        is_readable=is_readable,
        original_decoded=True,
        original_text=target_text,
        original_format=primary.format,
        expected_payload=expected_payload,
        perturbation_successes=successes,
        perturbation_total=total,
        success_rate=success_rate,
        perturbation_results=perturbation_results,
    )
