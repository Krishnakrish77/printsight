from __future__ import annotations

import io
import os
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from printsight.config import Settings, load_settings
from printsight.decoder import crop_roi, decode_image, primary_result, resize_max_side
from printsight.modeling.predict import ReadabilityPredictor

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "base.yaml"


@st.cache_resource
def load_runtime(config_path: str) -> tuple[Settings, ReadabilityPredictor | None, Path]:
    settings = load_settings(config_path)
    model_path = settings.paths.model_path
    if not model_path.is_absolute():
        model_path = REPO_ROOT / model_path
    predictor = (
        ReadabilityPredictor.from_path(model_path, decoder_config=settings.decoder)
        if model_path.is_file()
        else None
    )
    return settings, predictor, model_path


def _config_path() -> str:
    env = os.environ.get("PRINTSIGHT_CONFIG")
    if env:
        return env
    return str(DEFAULT_CONFIG)


def _load_uploaded_image(file_bytes: bytes, max_dimension: int) -> np.ndarray:
    with Image.open(io.BytesIO(file_bytes)) as pil_image:
        pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")
        array = np.asarray(pil_image)
    bgr = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    return resize_max_side(bgr, max_dimension)


def main() -> None:
    st.set_page_config(page_title="PrintSight", page_icon="🔎", layout="wide")
    config_path = _config_path()
    settings, predictor, model_path = load_runtime(config_path)
    st.title(settings.app.title)
    st.caption(
        "Proxy assessment against a reference decoder + perturbation panel. "
        "This is not a guarantee for every physical scanner."
    )

    with st.sidebar:
        st.subheader("Model")
        if predictor is None:
            st.warning(f"No trained model found at `{model_path}`.")
            st.code("uv run python scripts/build_model.py", language="bash")
        else:
            metadata = predictor.artifact.get("metadata", {})
            st.success("Model loaded")
            st.write(f"Threshold: `{predictor.threshold:.3f}`")
            st.write(f"Trained: `{metadata.get('created_at', 'unknown')}`")
            test_metrics = metadata.get("test_metrics", {})
            if isinstance(test_metrics.get("roc_auc"), (int, float)):
                st.metric("Test AUROC", f"{test_metrics['roc_auc']:.3f}")
            if isinstance(test_metrics.get("ece"), (int, float)):
                st.metric("Test ECE", f"{test_metrics['ece']:.3f}")
            eval_metrics = metadata.get("eval_metrics") or {}
            if isinstance(eval_metrics.get("roc_auc"), (int, float)):
                st.metric("External AUROC", f"{eval_metrics['roc_auc']:.3f}")
            if isinstance(eval_metrics.get("ece"), (int, float)):
                st.metric("External ECE", f"{eval_metrics['ece']:.3f}")

    uploaded = st.file_uploader(
        "Upload a barcode image",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
    )
    if uploaded is None:
        st.info("Upload an image to check whether the barcode is readable or fragile.")
        return

    image = _load_uploaded_image(uploaded.getvalue(), settings.app.max_image_dimension)
    results = decode_image(image, config=settings.decoder)
    primary = primary_result(results)
    decoded_now = bool(primary is not None and primary.valid and primary.text)
    bbox = primary.bbox if primary is not None else None
    roi = crop_roi(image, bbox)

    prediction = predictor.predict(image) if predictor is not None else None

    left, right = st.columns([1.15, 1.0])
    with left:
        st.subheader("Image")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)
        if bbox is not None:
            st.subheader("Detected symbol")
            st.image(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB), use_container_width=True)

    with right:
        st.subheader("Result")
        decoder_status = "Yes" if decoded_now else "No"
        st.metric("Reference decoder reads now", decoder_status)

        if prediction is not None:
            if prediction.verdict == "Readable":
                st.success(f"Reliability: Readable ({prediction.p_readable:.1%} chance)")
            elif prediction.verdict == "Fragile":
                st.warning(f"Reliability: Fragile ({prediction.p_readable:.1%} chance)")
            else:
                st.error(f"Reliability: Unreadable ({prediction.p_readable:.1%} chance)")
            st.progress(min(max(prediction.p_readable, 0.0), 1.0))
            st.caption(
                f"Calibrated probability of robust readability; decision threshold "
                f"{prediction.threshold:.2f}."
            )
            if prediction.reasons:
                st.markdown("**Likely factors**")
                for reason in prediction.reasons:
                    st.write(f"- {reason}")
        else:
            if decoded_now:
                st.info("No ML model is loaded; showing decoder result only.")
            else:
                st.error("No barcode was decoded by the reference decoder.")

        if primary is not None and decoded_now:
            st.markdown("**Decoded payload**")
            st.code(primary.text or "", language=None)
            st.write(f"Format: `{primary.format}`")
            if primary.ec_level:
                st.write(f"Error-correction level: `{primary.ec_level}`")
        elif primary is not None:
            error = primary.error_message or primary.error_type
            if error:
                st.caption(f"Decoder detail: {error}")
        else:
            st.caption("No barcode candidate was detected in the image.")

    if prediction is not None:
        with st.expander("Feature snapshot"):
            st.dataframe(
                {
                    "feature": list(prediction.features.keys()),
                    "value": list(prediction.features.values()),
                },
                use_container_width=True,
                hide_index=True,
            )


if __name__ == "__main__":
    main()
