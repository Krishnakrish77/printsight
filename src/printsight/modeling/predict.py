from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from numpy.typing import NDArray

from ..config import DecoderConfig
from ..decoder import decode_image, primary_result
from ..features import extract_features
from ..schemas import PredictionResult

ImageArray = NDArray[Any]


def load_artifact(path: str | Path) -> dict[str, Any]:
    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")
    artifact = joblib.load(artifact_path)
    if not isinstance(artifact, dict):
        raise ValueError("Model artifact must be a dictionary")
    required = {"model", "calibrator", "feature_names", "threshold", "metadata"}
    missing = required - set(artifact)
    if missing:
        raise ValueError(f"Model artifact is missing keys: {sorted(missing)}")
    return artifact


def _reason_if(features: dict[str, float], key: str, predicate: bool, message: str) -> str | None:
    value = features.get(key, float("nan"))
    if math.isfinite(value) and predicate:
        return message
    return None


def _skew_degrees(rotation: float) -> float:
    """Return the angular deviation from the nearest 90-degree orientation."""
    angle = abs(rotation) % 90.0
    return min(angle, 90.0 - angle)


def explain_features(features: dict[str, float], *, decoded: bool) -> list[str]:
    reasons: list[str] = []
    if not decoded:
        reasons.append("Reference decoder could not decode this image.")

    contrast = features.get("contrast_p99_p01", float("nan"))
    glare = features.get("glare_fraction", float("nan"))
    clipped = features.get("clipped_fraction", float("nan"))
    rotation = features.get("abs_rotation", float("nan"))
    specular = features.get("specular_highlight_fraction", float("nan"))
    unevenness = features.get("illumination_unevenness", float("nan"))
    gradient_x = features.get("shadow_gradient_x", float("nan"))
    gradient_y = features.get("shadow_gradient_y", float("nan"))
    red_contrast = features.get("red_channel_contrast", float("nan"))

    checks = [
        _reason_if(
            features,
            "blur_score",
            features.get("blur_score", float("nan")) < 0.15,
            "Image looks soft or blurry.",
        ),
        _reason_if(
            features,
            "contrast_p99_p01",
            math.isfinite(contrast) and contrast < 80.0,
            "Low contrast between bars and background.",
        ),
        _reason_if(
            features,
            "glare_fraction",
            math.isfinite(glare)
            and math.isfinite(contrast)
            and glare > 0.02
            and contrast < 140.0,
            "Possible glare or saturated highlights reducing contrast.",
        ),
        _reason_if(
            features,
            "clipped_fraction",
            math.isfinite(clipped)
            and math.isfinite(contrast)
            and clipped > 0.08
            and contrast < 120.0,
            "Clipping may be reducing usable tonal range.",
        ),
        _reason_if(
            features,
            "specular_highlight_fraction",
            math.isfinite(specular) and specular > 0.01,
            "Possible specular highlights or blown-out pixels over the symbol.",
        ),
        _reason_if(
            features,
            "illumination_unevenness",
            math.isfinite(unevenness) and unevenness > 0.18,
            "Uneven illumination across the symbol region.",
        ),
        _reason_if(
            features,
            "shadow_gradient_x",
            math.isfinite(gradient_x) and abs(gradient_x) > 0.18,
            "Directional shadow or brightness gradient across the symbol.",
        ),
        _reason_if(
            features,
            "shadow_gradient_y",
            math.isfinite(gradient_y) and abs(gradient_y) > 0.18,
            "Directional shadow or brightness gradient across the symbol.",
        ),
        _reason_if(
            features,
            "red_channel_contrast",
            math.isfinite(red_contrast)
            and math.isfinite(contrast)
            and contrast >= 80.0
            and red_contrast < contrast * 0.65,
            "Red-channel (~660 nm) contrast is much lower than white-light contrast; "
            "colored ink may read poorly under red illumination.",
        ),
        _reason_if(
            features,
            "ppm_proxy",
            features.get("ppm_proxy", float("nan")) < 2.0,
            "Barcode appears small relative to its module count.",
        ),
        _reason_if(
            features,
            "bbox_w",
            features.get("bbox_w", float("nan")) < 80.0,
            "Barcode region is small in the image.",
        ),
        _reason_if(
            features,
            "abs_rotation",
            math.isfinite(rotation) and _skew_degrees(rotation) > 15.0,
            "Barcode is rotated significantly.",
        ),
    ]
    reasons.extend(reason for reason in checks if reason)

    if decoded and not reasons:
        reasons.append("Decoder succeeded and image-quality features are within typical ranges.")
    if not decoded and len(reasons) == 1:
        reasons.append("No single dominant image-quality cause was detected.")
    return reasons


class ReadabilityPredictor:
    def __init__(self, artifact: dict[str, Any], decoder_config: DecoderConfig | None = None) -> None:
        self.artifact = artifact
        self.model = artifact["model"]
        self.calibrator = artifact["calibrator"]
        self.feature_names: list[str] = list(artifact["feature_names"])
        self.threshold = float(artifact["threshold"])
        self.decoder_config = decoder_config or DecoderConfig()

    @classmethod
    def from_path(
        cls,
        model_path: str | Path,
        decoder_config: DecoderConfig | None = None,
    ) -> ReadabilityPredictor:
        return cls(load_artifact(model_path), decoder_config=decoder_config)

    def predict(self, image: ImageArray) -> PredictionResult:
        results = decode_image(image, config=self.decoder_config)
        primary = primary_result(results)
        decoded = bool(primary is not None and primary.valid and primary.text)
        features = extract_features(image, results)

        row = np.asarray([[features.get(name, float("nan")) for name in self.feature_names]])
        raw_probability = float(np.asarray(self.model.predict_proba(row))[0, 1])
        p_readable = float(self.calibrator.transform(np.asarray([raw_probability]))[0])

        model_verdict: Literal["Readable", "Unreadable"] = (
            "Readable" if p_readable >= self.threshold else "Unreadable"
        )

        decoded_error: str | None = None
        if not decoded and primary is not None:
            decoded_error = primary.error_message or primary.error_type
        elif not decoded:
            decoded_error = "No barcode candidate found"

        reasons = explain_features(features, decoded=decoded)
        if model_verdict == "Readable":
            if decoded:
                reasons = [
                    "Reference decoder succeeds and the model predicts the symbol is reliably readable."
                ]
            else:
                reasons = [
                    "Model predicts readable despite the reference decoder failing to decode the symbol."
                ]
        else:
            reasons = [
                reason
                for reason in reasons
                if reason
                not in {
                    "Decoder succeeded and image-quality features are within typical ranges.",
                    "Reference decoder could not decode this image.",
                }
            ]
            if decoded:
                reasons.append(
                    "Reference decoder succeeds now, but the model predicts the symbol is not "
                    "reliably readable under perturbation or scanner variation."
                )
            else:
                reasons.append(
                    "Reference decoder failed to read the symbol and the model also predicts "
                    "it is not reliably readable."
                )

        return PredictionResult(
            model_verdict=model_verdict,
            p_readable=p_readable,
            threshold=self.threshold,
            decoded=decoded,
            decoded_text=primary.text if primary is not None else None,
            decoded_format=primary.format if primary is not None else None,
            decoded_error=decoded_error,
            reasons=reasons,
            features=features,
        )


def predict_image(
    image: ImageArray,
    artifact: dict[str, Any],
    decoder_config: DecoderConfig | None = None,
) -> PredictionResult:
    return ReadabilityPredictor(artifact, decoder_config=decoder_config).predict(image)
