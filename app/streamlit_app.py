from __future__ import annotations

import html
import io
import math
import os
import textwrap
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from printsight.config import Settings, load_settings
from printsight.decoder import crop_roi, decode_image, primary_result, resize_max_side
from printsight.lighting import (
    LIGHTING_PRESETS,
    analyze_lighting,
    lighting_warnings,
    simulate_lighting,
)
from printsight.modeling.predict import ReadabilityPredictor
from printsight.schemas import DecodeResult, PredictionResult

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "base.yaml"
escape = html.escape

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500&display=swap');

:root {
  --ps-bg: #060a13;
  --ps-panel: rgba(15, 23, 42, 0.72);
  --ps-panel-strong: rgba(15, 23, 42, 0.92);
  --ps-border: rgba(148, 163, 184, 0.18);
  --ps-border-strong: rgba(110, 231, 183, 0.38);
  --ps-text: #e8eefc;
  --ps-muted: #8fa3bf;
  --ps-mint: #6ee7b7;
  --ps-sky: #7dd3fc;
  --ps-violet: #c4b5fd;
  --ps-amber: #fbbf24;
  --ps-rose: #fb7185;
}

html, body, .stApp {
  background:
    radial-gradient(1100px 600px at 8% -10%, rgba(45, 212, 191, 0.16), transparent 62%),
    radial-gradient(900px 520px at 95% 2%, rgba(99, 102, 241, 0.18), transparent 58%),
    radial-gradient(800px 520px at 50% 105%, rgba(56, 189, 248, 0.10), transparent 62%),
    var(--ps-bg) !important;
  color: var(--ps-text) !important;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

[data-testid="stHeader"] {
  background: transparent !important;
}

.block-container {
  padding-top: 1.2rem !important;
  padding-bottom: 2rem !important;
  max-width: 1280px !important;
}

h1 {
  font-size: clamp(1.85rem, 3.1vw, 2.7rem) !important;
  line-height: 1.02 !important;
  letter-spacing: -0.045em !important;
  font-weight: 800 !important;
  margin-bottom: 0.15rem !important;
  background: linear-gradient(105deg, #f8fbff 10%, #8ff3cf 48%, #8ecbff 92%);
  -webkit-background-clip: text !important;
  background-clip: text !important;
  color: transparent !important;
}

h2, h3 {
  letter-spacing: -0.025em;
  color: var(--ps-text);
}

a { color: var(--ps-mint); }

/* Sidebar */
section[data-testid="stSidebar"] {
  background:
    linear-gradient(180deg, rgba(8, 14, 26, 0.98), rgba(6, 10, 19, 0.98)) !important;
  border-right: 1px solid var(--ps-border);
}
section[data-testid="stSidebar"] > div {
  padding-top: 1.4rem;
}
.ps-side-brand {
  font-size: 0.78rem;
  font-weight: 800;
  letter-spacing: 0.16em;
  color: var(--ps-text);
  margin-bottom: 1.6rem;
}
.ps-side-brand span { color: var(--ps-mint); }
.ps-model-card {
  border: 1px solid var(--ps-border);
  border-radius: 20px;
  padding: 18px 16px 15px;
  background: linear-gradient(160deg, rgba(30, 41, 59, 0.62), rgba(15, 23, 42, 0.76));
  box-shadow: 0 18px 50px rgba(0, 0, 0, 0.28);
  animation: ps-rise 0.55s ease both;
}
.ps-model-status {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 0.74rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ps-mint);
  margin-bottom: 16px;
}
.ps-status-dot {
  width: 8px;
  height: 8px;
  border-radius: 999px;
  background: var(--ps-mint);
  box-shadow: 0 0 0 4px rgba(110, 231, 183, 0.14), 0 0 16px rgba(110, 231, 183, 0.8);
}
.ps-stat-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 9px;
}
.ps-stat {
  border: 1px solid rgba(148, 163, 184, 0.12);
  border-radius: 13px;
  padding: 9px 10px;
  background: rgba(2, 6, 16, 0.35);
}
.ps-stat span {
  display: block;
  font-size: 0.62rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ps-muted);
  margin-bottom: 3px;
}
.ps-stat strong {
  font-size: 1.06rem;
  font-weight: 700;
  color: var(--ps-text);
  font-variant-numeric: tabular-nums;
}
.ps-model-meta {
  margin-top: 13px;
  padding-top: 12px;
  border-top: 1px solid var(--ps-border);
  font-size: 0.7rem;
  color: var(--ps-muted);
  line-height: 1.55;
}
.ps-model-meta strong { color: var(--ps-text); }
.ps-side-note {
  margin-top: 1.15rem;
  padding: 12px 13px;
  border-left: 2px solid rgba(125, 211, 252, 0.55);
  background: rgba(125, 211, 252, 0.055);
  border-radius: 0 12px 12px 0;
  color: var(--ps-muted);
  font-size: 0.72rem;
  line-height: 1.6;
}

/* Hero */
.ps-hero {
  position: relative;
  margin: 0.05rem 0 0.8rem;
  padding: 0;
}
.ps-hero-eyebrow {
  display: flex;
  align-items: center;
  gap: 9px;
  font-size: 0.64rem;
  font-weight: 700;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--ps-mint);
  margin-bottom: 0.38rem;
}
.ps-hero-eyebrow::before {
  content: '';
  width: 22px;
  height: 1px;
  background: linear-gradient(90deg, transparent, var(--ps-mint));
}
.ps-lede {
  max-width: 760px;
  margin: 0.2rem 0 0.55rem;
  color: #a9bbd5;
  font-size: 0.88rem;
  line-height: 1.5;
}
.ps-chip-row { display: flex; flex-wrap: wrap; gap: 7px; }
.ps-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border: 1px solid var(--ps-border);
  border-radius: 999px;
  padding: 3px 8px;
  background: rgba(15, 23, 42, 0.45);
  color: var(--ps-muted);
  font-size: 0.66rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  white-space: nowrap;
}
.ps-chip strong { color: var(--ps-text); font-weight: 700; }
.ps-chip--green { border-color: rgba(110, 231, 183, 0.35); background: rgba(16, 185, 129, 0.09); color: var(--ps-mint); }
.ps-chip--red { border-color: rgba(251, 113, 133, 0.35); background: rgba(244, 63, 94, 0.09); color: var(--ps-rose); }
.ps-chip--amber { border-color: rgba(251, 191, 36, 0.34); background: rgba(245, 158, 11, 0.09); color: var(--ps-amber); }
.ps-chip--sky { border-color: rgba(125, 211, 252, 0.34); background: rgba(56, 189, 248, 0.08); color: var(--ps-sky); }

/* Streamlit panels and controls */
div[data-testid="stVerticalBlock"].st-key-input_panel,
div[data-testid="stVerticalBlock"].st-key-image_panel,
div[data-testid="stVerticalBlock"].st-key-results_panel,
div[data-testid="stVerticalBlock"].st-key-lighting_sweep_panel {
  background: linear-gradient(160deg, rgba(17, 27, 47, 0.78), rgba(10, 17, 32, 0.64)) !important;
  border: 1px solid var(--ps-border) !important;
  border-radius: 22px !important;
  padding: 20px 22px 22px !important;
  box-shadow: 0 18px 55px rgba(0, 0, 0, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.025);
  backdrop-filter: blur(14px);
}
.ps-kicker {
  font-size: 0.64rem;
  font-weight: 700;
  letter-spacing: 0.15em;
  text-transform: uppercase;
  color: var(--ps-muted);
  margin-bottom: 0.55rem;
}
.ps-kicker span { color: var(--ps-mint); }

[data-testid="stFileUploader"] label {
  color: #cddbf0 !important;
  font-size: 0.84rem !important;
  font-weight: 600 !important;
}
[data-testid="stFileUploaderDropzone"] {
  border: 1px dashed rgba(125, 211, 252, 0.38) !important;
  border-radius: 17px !important;
  padding: 14px 16px !important;
  background: linear-gradient(120deg, rgba(8, 15, 29, 0.68), rgba(13, 25, 43, 0.62)) !important;
  transition: border-color 0.2s ease, background 0.2s ease, transform 0.2s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--ps-mint) !important;
  background: linear-gradient(120deg, rgba(10, 22, 37, 0.9), rgba(16, 36, 48, 0.72)) !important;
  transform: translateY(-1px);
}
[data-testid="stFileUploaderDropzone"] button {
  border-radius: 10px !important;
  border: 1px solid rgba(110, 231, 183, 0.35) !important;
  background: rgba(110, 231, 183, 0.1) !important;
  color: var(--ps-mint) !important;
  font-weight: 600 !important;
}

/* Empty state */
.ps-empty {
  position: relative;
  overflow: hidden;
  margin-top: 1.1rem;
  padding: 2.35rem 2rem 2.1rem;
  border: 1px solid var(--ps-border);
  border-radius: 24px;
  background:
    radial-gradient(520px 180px at 15% 0%, rgba(45, 212, 191, 0.11), transparent 70%),
    linear-gradient(150deg, rgba(17, 27, 47, 0.72), rgba(8, 14, 26, 0.78));
  animation: ps-rise 0.6s ease both;
}
.ps-empty::after {
  content: '';
  position: absolute;
  right: -80px;
  top: -90px;
  width: 300px;
  height: 300px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(99, 102, 241, 0.18), transparent 68%);
  pointer-events: none;
}
.ps-empty-kicker {
  font-size: 0.64rem;
  font-weight: 700;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--ps-mint);
  margin-bottom: 0.75rem;
}
.ps-empty-title {
  max-width: 720px;
  font-size: clamp(1.45rem, 2.2vw, 2rem);
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.18;
  margin-bottom: 0.55rem;
}
.ps-empty-copy {
  max-width: 680px;
  color: var(--ps-muted);
  font-size: 0.88rem;
  line-height: 1.65;
  margin-bottom: 1.55rem;
}
.ps-steps {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 11px;
}
.ps-step {
  border: 1px solid rgba(148, 163, 184, 0.14);
  border-radius: 16px;
  padding: 14px 15px;
  background: rgba(2, 6, 16, 0.34);
}
.ps-step span {
  display: block;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.65rem;
  color: var(--ps-mint);
  margin-bottom: 7px;
}
.ps-step strong {
  display: block;
  font-size: 0.82rem;
  color: var(--ps-text);
  margin-bottom: 4px;
}
.ps-step p {
  margin: 0;
  color: var(--ps-muted);
  font-size: 0.73rem;
  line-height: 1.5;
}

/* Result tones */
.ps-tone-green { --tone: #6ee7b7; }
.ps-tone-amber { --tone: #fbbf24; }
.ps-tone-red { --tone: #fb7185; }
.ps-tone-sky { --tone: #7dd3fc; }
.ps-lighting-warnings {
  margin: 8px 0 0;
  padding-left: 18px;
  color: #b5c5dd;
  font-size: 0.76rem;
  line-height: 1.55;
}
.ps-result-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 11px;
}
.ps-result-card {
  border: 1px solid color-mix(in srgb, var(--tone) 30%, transparent);
  border-radius: 16px;
  padding: 14px 15px 14px;
  background:
    radial-gradient(260px 100px at 10% 0%, color-mix(in srgb, var(--tone) 11%, transparent), transparent 75%),
    rgba(7, 13, 25, 0.55);
}
.ps-result-label {
  font-size: 0.62rem;
  font-weight: 700;
  letter-spacing: 0.13em;
  text-transform: uppercase;
  color: var(--ps-muted);
  margin-bottom: 6px;
}
.ps-result-title {
  font-size: 1.42rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  line-height: 1.08;
  color: var(--tone);
}
.ps-result-sub {
  margin-top: 6px;
  color: #a9bbd5;
  font-size: 0.74rem;
  line-height: 1.5;
}
.ps-meter {
  height: 4px;
  margin-top: 10px;
  border-radius: 999px;
  background: rgba(148, 163, 184, 0.16);
  overflow: hidden;
}
.ps-meter span {
  display: block;
  height: 100%;
  border-radius: inherit;
  background: var(--tone);
}
@media (max-width: 900px) {
  .ps-result-grid { grid-template-columns: 1fr; }
}

.ps-block { margin-top: 16px; }
.ps-subhead {
  font-size: 0.65rem;
  font-weight: 700;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--ps-muted);
  margin-bottom: 8px;
}
.ps-factors {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 7px;
}
.ps-factors li {
  position: relative;
  padding: 9px 12px 9px 29px;
  border: 1px solid rgba(148, 163, 184, 0.13);
  border-radius: 12px;
  background: rgba(2, 6, 16, 0.28);
  color: #c9d8ed;
  font-size: 0.78rem;
  line-height: 1.45;
}
.ps-factors li::before {
  content: '';
  position: absolute;
  left: 13px;
  top: 15px;
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--ps-mint);
  box-shadow: 0 0 10px rgba(110, 231, 183, 0.6);
}
.ps-note {
  border: 1px solid var(--ps-border);
  border-radius: 14px;
  padding: 13px 14px;
  background: rgba(2, 6, 16, 0.28);
  color: #b5c5dd;
  font-size: 0.8rem;
  line-height: 1.55;
}
.ps-note strong { color: var(--ps-text); }
.ps-note--error { border-color: rgba(251, 113, 133, 0.28); background: rgba(244, 63, 94, 0.07); }
.ps-note--info { border-color: rgba(125, 211, 252, 0.26); background: rgba(56, 189, 248, 0.06); }

/* Images and data */
[data-testid="stImage"] img {
  border-radius: 15px;
  border: 1px solid rgba(148, 163, 184, 0.18);
  box-shadow: 0 12px 35px rgba(0, 0, 0, 0.24);
}
.st-key-image_panel [data-testid="stImage"] img {
  max-height: 320px;
  width: 100%;
  object-fit: contain;
}
[data-testid="stImageCaption"] { color: var(--ps-muted) !important; }
[data-testid="stCodeBlock"] pre,
pre {
  border-radius: 13px !important;
  border: 1px solid rgba(148, 163, 184, 0.16) !important;
  background: rgba(2, 6, 16, 0.55) !important;
}
[data-testid="stDataFrame"] {
  border: 1px solid rgba(148, 163, 184, 0.14);
  border-radius: 14px;
  overflow: hidden;
}
[data-testid="stExpander"] {
  border: 1px solid var(--ps-border) !important;
  border-radius: 16px !important;
  background: rgba(10, 17, 32, 0.48) !important;
}
.ps-image-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 7px;
  margin-top: 10px;
}

@keyframes ps-rise {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: translateY(0); }
}
@media (max-width: 900px) {
  .ps-steps { grid-template-columns: 1fr; }
}
@media (prefers-reduced-motion: reduce) {
  * { animation: none !important; transition: none !important; }
}
</style>
"""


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


def _inject_styles() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def _format_metric(value: object, digits: int = 3) -> str:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return f"{value:.{digits}f}"
    return "-"


def _format_trained(value: object) -> str:
    if not isinstance(value, str) or not value:
        return "-"
    return value.replace("T", " ")[:16] + " UTC"


def _render_sidebar(predictor: ReadabilityPredictor | None, model_path: Path) -> None:
    st.markdown('<div class="ps-side-brand">PRINTSIGHT <span>/ LAB</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="ps-kicker"><span>MODEL</span></div>', unsafe_allow_html=True)
    if predictor is None:
        st.warning(f"No trained model found at `{model_path}`.")
        st.code("uv run python scripts/build_model.py", language="bash")
        return

    metadata = predictor.artifact.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
    test_metrics = metadata.get("test_metrics") or {}
    eval_metrics = metadata.get("eval_metrics") or {}
    if not isinstance(test_metrics, dict):
        test_metrics = {}
    if not isinstance(eval_metrics, dict):
        eval_metrics = {}

    stats = [
        ("Test AUROC", _format_metric(test_metrics.get("roc_auc"))),
        ("Test ECE", _format_metric(test_metrics.get("ece"))),
        ("External AUROC", _format_metric(eval_metrics.get("roc_auc"))),
        ("External ECE", _format_metric(eval_metrics.get("ece"))),
    ]
    stat_cells = "".join(
        f'<div class="ps-stat"><span>{escape(label)}</span><strong>{escape(value)}</strong></div>'
        for label, value in stats
    )
    trained = escape(_format_trained(metadata.get("created_at")))
    st.markdown(
        textwrap.dedent(
            f"""
            <div class="ps-model-card">
              <div class="ps-model-status"><span class="ps-status-dot"></span>Model loaded</div>
              <div class="ps-stat-grid">{stat_cells}</div>
              <div class="ps-model-meta">
                Decision threshold <strong>{predictor.threshold:.2f}</strong><br>
                Trained <strong>{trained}</strong>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="ps-side-note">Proxy assessment against a reference decoder and '
        "perturbation panel. Not a guarantee for every physical scanner.</div>",
        unsafe_allow_html=True,
    )


def _render_hero() -> None:
    st.markdown(
        textwrap.dedent(
            """
            <div class="ps-hero">
              <div class="ps-hero-eyebrow">Calibrated readability engine</div>
              <p class="ps-lede">
                Drop in a barcode photo to compare what the reference decoder can read
                now with a separate ML readability prediction and lighting diagnostics.
              </p>
              <div class="ps-chip-row">
                <span class="ps-chip">Reference decoder</span>
                <span class="ps-chip">ML readability prediction</span>
                <span class="ps-chip">Lighting diagnostics</span>
                <span class="ps-chip">LightGBM + isotonic calibration</span>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _render_empty_state() -> None:
    st.markdown(
        textwrap.dedent(
            """
            <div class="ps-empty">
              <div class="ps-empty-kicker">Ready when you are</div>
              <div class="ps-empty-title">Upload or capture a barcode image to assess read reliability</div>
              <p class="ps-empty-copy">
                The app separates what the reference decoder reads right now from the
                model's fragility prediction, then adds standards-inspired lighting diagnostics
                and optional lighting simulations.
              </p>
              <div class="ps-steps">
                <div class="ps-step">
                  <span>01</span>
                  <strong>Upload or capture</strong>
                  <p>Use a PNG, JPG, BMP, or WEBP file, or take a photo with your camera.</p>
                </div>
                <div class="ps-step">
                  <span>02</span>
                  <strong>Inspect</strong>
                  <p>See the symbol, detected region, format, and payload.</p>
                </div>
                <div class="ps-step">
                  <span>03</span>
                  <strong>Decide</strong>
                  <p>Read the calibrated verdict, probability, and likely risk factors.</p>
                </div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _draw_bbox(image: np.ndarray, bbox: tuple[float, float, float, float] | None) -> np.ndarray:
    annotated = image.copy()
    if bbox is None:
        return annotated
    height, width = image.shape[:2]
    x, y, w, h = (float(value) for value in bbox)
    x0 = max(0, min(width - 1, int(round(x))))
    y0 = max(0, min(height - 1, int(round(y))))
    x1 = max(x0 + 1, min(width - 1, int(round(x + w))))
    y1 = max(y0 + 1, min(height - 1, int(round(y + h))))
    thickness = max(2, int(round(min(width, height) / 260)))
    color = (183, 231, 110)
    length = max(14, int(round(min(x1 - x0, y1 - y0) * 0.18)))
    brackets = (
        ((x0, y0), (x0 + length, y0)),
        ((x0, y0), (x0, y0 + length)),
        ((x1, y0), (x1 - length, y0)),
        ((x1, y0), (x1, y0 + length)),
        ((x0, y1), (x0 + length, y1)),
        ((x0, y1), (x0, y1 - length)),
        ((x1, y1), (x1 - length, y1)),
        ((x1, y1), (x1, y1 - length)),
    )
    for start, end in brackets:
        cv2.line(annotated, start, end, color, thickness, cv2.LINE_AA)
    return annotated


def _model_tone(verdict: str) -> str:
    if verdict == "Readable":
        return "green"
    return "red"


def _chip(label: str, value: str, tone: str = "") -> str:
    tone_class = f" ps-chip--{tone}" if tone else ""
    return (
        f'<span class="ps-chip{tone_class}">{escape(label)} '
        f"<strong>{escape(value)}</strong></span>"
    )


def _decoder_subtitle(decoded_now: bool, primary: DecodeResult | None) -> str:
    if decoded_now:
        format_name = primary.format if primary is not None and primary.format else "barcode"
        return f"{format_name} decoded"
    if primary is not None:
        error = primary.error_message or primary.error_type
        if error:
            return error
        return "Candidate found but not decoded"
    return "No barcode candidate detected"


def _lighting_sweep(
    settings: Settings,
    original_image: np.ndarray,
    predictor: ReadabilityPredictor | None,
    *,
    selected_condition: str,
    current_prediction: PredictionResult | None,
    current_decoded: bool,
) -> dict[str, list[str]]:
    conditions = ["original", *LIGHTING_PRESETS]
    table: dict[str, list[str]] = {
        "Lighting": [],
        "Decoder": [],
        "ML model": [],
        "Probability": [],
        "Active": [],
    }
    for condition in conditions:
        if condition == selected_condition:
            prediction = current_prediction
            decoded = current_decoded
        else:
            simulated = (
                original_image
                if condition == "original"
                else simulate_lighting(original_image, condition)
            )
            if predictor is not None:
                prediction = predictor.predict(simulated)
                decoded = prediction.decoded
            else:
                prediction = None
                results = decode_image(simulated, config=settings.decoder)
                primary = primary_result(results)
                decoded = bool(primary is not None and primary.valid and primary.text)
        table["Lighting"].append(
            "Original" if condition == "original" else LIGHTING_PRESETS[condition]
        )
        table["Decoder"].append("Read" if decoded else "No read")
        table["ML model"].append(prediction.model_verdict if prediction else "No model")
        table["Probability"].append(
            f"{prediction.p_readable * 100:.1f}%" if prediction is not None else "-"
        )
        table["Active"].append("●" if condition == selected_condition else "")
    return table


def _render_result(
    predictor: ReadabilityPredictor | None,
    prediction: PredictionResult | None,
    *,
    decoded_now: bool,
    primary: DecodeResult | None,
) -> None:
    decoder_tone = "green" if decoded_now else "red"
    decoder_title = "Read" if decoded_now else "No read"
    decoder_sub = _decoder_subtitle(decoded_now, primary)

    if predictor is not None and prediction is not None:
        model_tone = _model_tone(prediction.model_verdict)
        model_title = prediction.model_verdict
        probability = max(0.0, min(1.0, prediction.p_readable))
        percent = probability * 100.0
        model_sub = (
            f"{percent:.1f}% readable probability · threshold {prediction.threshold:.2f}"
        )
    else:
        model_tone = "sky"
        model_title = "No model"
        percent = 0.0
        model_sub = "Model artifact not loaded"

    st.markdown(
        textwrap.dedent(
            f"""
            <div class="ps-result-grid">
              <div class="ps-result-card ps-tone-{decoder_tone}">
                <div class="ps-result-label">Decoder · zxing-cpp</div>
                <div class="ps-result-title">{escape(decoder_title)}</div>
                <div class="ps-result-sub">{escape(decoder_sub)}</div>
              </div>
              <div class="ps-result-card ps-tone-{model_tone}">
                <div class="ps-result-label">ML model</div>
                <div class="ps-result-title">{escape(model_title)}</div>
                <div class="ps-result-sub">{escape(model_sub)}</div>
                <div class="ps-meter"><span style="width: {percent:.1f}%;"></span></div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    if prediction is not None:
        model_readable = prediction.model_verdict == "Readable"
        if model_readable != decoded_now:
            if model_readable:
                disagreement = (
                    "Decoder did not read the image, but the model predicts readable."
                )
            else:
                disagreement = (
                    "Decoder read the image, but the model predicts not reliably readable."
                )
            st.markdown(
                f'<div class="ps-block"><div class="ps-note ps-note--info">'
                f"<strong>Model vs decoder disagree</strong><br>{escape(disagreement)}</div></div>",
                unsafe_allow_html=True,
            )

    if primary is not None and decoded_now:
        st.markdown('<div class="ps-block"><div class="ps-subhead">Decoded payload</div></div>', unsafe_allow_html=True)
        st.code(primary.text or "", language=None)
        payload_chips = []
        if primary.format:
            payload_chips.append(_chip("Format", primary.format, "green"))
        if primary.ec_level:
            payload_chips.append(_chip("Error correction", primary.ec_level, "amber"))
        if primary.rotation is not None:
            payload_chips.append(_chip("Rotation", f"{primary.rotation:.0f}°"))
        if primary.bbox is not None:
            _, _, bbox_w, bbox_h = primary.bbox
            payload_chips.append(_chip("Symbol box", f"{bbox_w:.0f} × {bbox_h:.0f} px"))
        if payload_chips:
            st.markdown(f'<div class="ps-chip-row">{"".join(payload_chips)}</div>', unsafe_allow_html=True)

    if (
        prediction is not None
        and prediction.model_verdict == "Unreadable"
        and prediction.reasons
    ):
        reasons = "".join(f"<li>{escape(reason)}</li>" for reason in prediction.reasons)
        st.markdown(
            f'<div class="ps-block"><div class="ps-subhead">Likely factors</div>'
            f'<ul class="ps-factors">{reasons}</ul></div>',
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="PrintSight",
        page_icon="🔎",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_styles()
    config_path = _config_path()
    settings, predictor, model_path = load_runtime(config_path)

    st.title(settings.app.title)
    _render_hero()

    with st.sidebar:
        _render_sidebar(predictor, model_path)

    lighting_choice = "original"
    with st.container(border=True, key="input_panel"):
        st.markdown('<div class="ps-kicker"><span>01</span> · Image input</div>', unsafe_allow_html=True)
        upload_col, lighting_col = st.columns([1.15, 1.0], gap="medium")
        with upload_col:
            source = st.radio(
                "Image source",
                options=["upload", "camera"],
                format_func=lambda key: "Upload image" if key == "upload" else "Use camera",
                horizontal=True,
                label_visibility="collapsed",
                key="input_source",
            )
            if source == "camera":
                selected_file = st.camera_input(
                    "Take a barcode photo",
                    key="camera_image",
                )
            else:
                selected_file = st.file_uploader(
                    "Upload a barcode image",
                    type=["png", "jpg", "jpeg", "bmp", "webp"],
                    max_upload_size=10,
                    key="barcode_upload",
                )
        with lighting_col:
            if selected_file is not None:
                lighting_choice = st.selectbox(
                    "Lighting condition for assessment",
                    options=["original", *LIGHTING_PRESETS],
                    format_func=lambda key: (
                        "Original image (no simulation)"
                        if key == "original"
                        else f"Simulation: {LIGHTING_PRESETS[key]}"
                    ),
                    key="lighting_preset",
                )
                st.caption("The selected image is decoded and scored by the model.")
            else:
                st.caption("Add an image to choose a lighting condition.")

    if selected_file is None:
        _render_empty_state()
        return

    original_image = _load_uploaded_image(
        selected_file.getvalue(), settings.app.max_image_dimension
    )
    image = (
        original_image
        if lighting_choice == "original"
        else simulate_lighting(original_image, lighting_choice)
    )
    results = decode_image(image, config=settings.decoder)
    primary = primary_result(results)
    decoded_now = bool(primary is not None and primary.valid and primary.text)
    bbox = primary.bbox if primary is not None else None
    roi = crop_roi(image, bbox)
    prediction = predictor.predict(image) if predictor is not None else None
    image_height, image_width = image.shape[:2]
    annotated = _draw_bbox(image, bbox)
    lighting = analyze_lighting(image, bbox)
    lighting_warnings_list = lighting_warnings(lighting)

    left, right = st.columns([1.08, 1.0], gap="large")
    with left, st.container(border=True, key="image_panel"):
        st.markdown('<div class="ps-kicker"><span>02</span> · Image inspection</div>', unsafe_allow_html=True)
        meta_chips = [_chip("Resolution", f"{image_width} × {image_height} px")]
        meta_chips.append(
            _chip(
                "Assessment",
                "Original" if lighting_choice == "original" else LIGHTING_PRESETS[lighting_choice],
                "sky" if lighting_choice == "original" else "amber",
            )
        )
        if primary is not None and primary.format:
            meta_chips.append(_chip("Detected format", primary.format, "sky" if decoded_now else "red"))
        if bbox is not None:
            meta_chips.append(_chip("ROI", f"{bbox[2]:.0f} × {bbox[3]:.0f} px", "green"))
        st.markdown(f'<div class="ps-image-meta" style="margin:0 0 8px;">{"".join(meta_chips)}</div>', unsafe_allow_html=True)
        if bbox is not None:
            tabs = st.tabs(["Annotated", "Original upload", "Symbol ROI"])
            with tabs[0]:
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
            with tabs[1]:
                st.image(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB), use_container_width=True)
            with tabs[2]:
                st.image(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB), use_container_width=True)
        else:
            tabs = st.tabs(["Assessment image", "Original upload"])
            with tabs[0]:
                st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)
            with tabs[1]:
                st.image(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB), use_container_width=True)
        if lighting_choice != "original":
            st.caption(
                f"Annotated and diagnostics use the active simulation: "
                f"{LIGHTING_PRESETS[lighting_choice]}."
            )
        lighting_chips = [
            _chip("White contrast", f"{lighting.gray_contrast:.0f}"),
            _chip("660 nm contrast", f"{lighting.red_channel_contrast:.0f}", "sky"),
            _chip("Uneven light", f"{lighting.illumination_unevenness:.2f}"),
            _chip("Highlights", f"{lighting.specular_highlight_fraction * 100:.1f}%", "amber" if lighting.specular_highlight_fraction > 0.01 else ""),
            _chip("Clipping", f"{(lighting.clipped_high_fraction + lighting.clipped_low_fraction) * 100:.1f}%", "amber" if max(lighting.clipped_high_fraction, lighting.clipped_low_fraction) > 0.08 else ""),
        ]
        st.markdown(
            '<div class="ps-block"><div class="ps-subhead">Lighting diagnostics · standards-inspired proxies</div>'
            f'<div class="ps-chip-row">{"".join(lighting_chips)}</div></div>',
            unsafe_allow_html=True,
        )
        if lighting_warnings_list:
            warning_items = "".join(f"<li>{escape(item)}</li>" for item in lighting_warnings_list)
            st.markdown(
                f'<div class="ps-note ps-note--info" style="margin-top:8px;">'
                f'<strong>Lighting observations</strong>'
                f'<ul class="ps-lighting-warnings">{warning_items}</ul></div>',
                unsafe_allow_html=True,
            )
        st.badge(
            "ℹ ISO/IEC 15416 / 15415",
            color="gray",
            help=(
                "ISO/IEC 15416 and 15415 define controlled 45°/0° verification optics, aperture, "
                "and calibrated reflectance. These diagnostics and simulations are illustrative "
                "proxies, not compliance grades."
            ),
        )

    with right, st.container(border=True, key="results_panel"):
        st.markdown('<div class="ps-kicker"><span>03</span> · Results</div>', unsafe_allow_html=True)
        _render_result(predictor, prediction, decoded_now=decoded_now, primary=primary)

    with st.container(border=True, key="lighting_sweep_panel"):
        st.markdown(
            '<div class="ps-kicker"><span>04</span> · Lighting reliability sweep</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Decoder and ML prediction for each simulated lighting condition, starting from "
            "the uploaded image. The active row matches the selected assessment condition."
        )
        sweep = _lighting_sweep(
            settings,
            original_image,
            predictor,
            selected_condition=lighting_choice,
            current_prediction=prediction,
            current_decoded=decoded_now,
        )
        st.dataframe(sweep, use_container_width=True, hide_index=True)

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
