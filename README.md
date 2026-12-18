# PrintSight - Barcode Readability Prediction

An end-to-end ML project template for predicting whether a barcode image is **readable**, **fragile**, or **unreadable**, with a Streamlit app.

It is intentionally a **proxy** implementation: readability is assessed against a reference decoder (`zxing-cpp`) and a deterministic perturbation panel. It does not claim to represent every physical scanner or replace ISO/IEC verification.

## What is implemented

- Synthetic barcode generation across EAN-13, Code 128, and QR.
- Reference decoding with `zxing-cpp` and ROI extraction.
- Proxy labeling:
  - `readable`: original decodes and at least 8/10 perturbation variants decode.
  - `fragile`: original decodes, but fewer than 8/10 variants decode.
  - `unreadable`: original does not decode.
- Tabular feature extraction: image quality, blur, contrast, clipping, noise, geometry, decoder metadata, a PPM proxy, and standards-inspired lighting diagnostics.
- Grouped train/validation/test split by physical symbol, stratified by readability label and source.
- LightGBM baseline, isotonic probability calibration, threshold selection, and evaluation metrics.
- Model artifact + model card with calibration/evaluation metadata.
- Streamlit app showing the deterministic decoder result separately from the ML readability prediction, plus lighting diagnostics and simulation previews.
- Offline build script, tests, lint/type checks, and CI.

## Repository layout

```text
app/streamlit_app.py             Streamlit UI
configs/base.yaml                Paths, decoder, labeling, generation, training settings
src/printsight/
  config.py                      Pydantic config loader
  decoder.py                     zxing-cpp wrapper + ROI helpers
  perturbations.py               Deterministic degradation panel
  labeling.py                    Proxy label generation
  features.py                    Fixed-order numeric feature vector
  data/generate.py               Synthetic image generator
  data/ingest.py                 External dataset manifest ingestion
  data/prepare.py                Labeling + feature extraction → dataset.csv
  modeling/split.py              Grouped splits
  modeling/calibration.py        Isotonic calibrator
  modeling/metrics.py            AUROC/AUPRC/Brier/ECE/false-safe metrics
  modeling/train.py              Training + artifact/model card
  modeling/predict.py            Inference + explanation heuristics
scripts/build_model.py           Generate → ingest → prepare → train pipeline
tests/                           Unit and end-to-end tests
```

## External datasets

`scripts/build_model.py` ingests datasets available under `data/external/` and combines them with synthetic data. If `data/external/` is missing, it trains on synthetic data only. External images are gitignored.

| Source | Local layout | Role |
|---|---|---|
| [DEAL KAIST real set](https://zenodo.org/records/13586402) | `data/external/deal/real/{img,txt}` | Real EAN-13 training data |
| [Artelab Medium Barcode 1D](https://artelab.dista.uninsubria.it/downloads/datasets/barcode/medium_barcode_1d/medium_barcode_1d.html) | `data/external/artelab/BarcodeDatasets/Dataset{1,2}` | Dataset1 trains; Dataset2 held out (no autofocus) |
| [Dynamsoft datasets](https://github.com/Dynamsoft/datasets-from-dynamsoft) | `data/external/dynamsoft/zxing-zbar/existing_dataset` and `challenging-images` | Real product photos train; challenging images held out |
| [lovasoa/qrcode-dataset](https://github.com/lovasoa/qrcode-dataset) | `data/external/lovasoa/dataset` | Distorted QR training data |
| [Enrico Barcodes-verification](https://github.com/EnricoPittini/Barcodes-verification) | `data/external/enrico/.../dataset` | Held-out print-quality set |

Held-out rows have `eval_only=1`; they are excluded from training and reported in `artifacts/model_card.json` under `eval_metrics` and `eval_metrics_by_source`. The build script also reports `test_metrics_by_source`. When ingest caps apply, samples are selected with a seeded random sampler rather than first-N file order.

## Quickstart

Requirements: Python 3.11–3.14 and [`uv`](https://docs.astral.sh/uv/). `uv` creates and manages `.venv`.

```bash
uv sync --extra dev --extra app

# 1. Generate, label, prepare, train, and calibrate
uv run python scripts/build_model.py

# 2. Run the app
uv run streamlit run app/streamlit_app.py
```

## App behavior

The app accepts an uploaded image and shows:

1. Whether the reference decoder reads it now, plus payload/format/error.
2. The ROI around the detected symbol, optional lighting simulations, and illumination diagnostics: contrast, red-channel (~660 nm) contrast proxy, uneven lighting, directional gradients, interior clipping, and compact specular highlights. When a lighting simulation is selected, the assessment image itself is simulated before decoding and model inference, so the decoder and model results update for that simulated image.
3. A separate decoder-independent ML prediction (`Readable` / `Unreadable`) and calibrated probability, shown even when the decoder fails so the two answers can be compared.
4. Likely fragility factors, such as blur, low contrast, glare/saturation, uneven illumination, small symbol size, or rotation.

The decoder result and model prediction are shown as separate cards on purpose: the decoder reports what it can read now, while the model gives a decoder-independent readability prediction so disagreements can be inspected. Lighting diagnostics and simulations are standards-inspired proxies, not ISO/IEC 15416/15415 compliance grades.

## Data contract

`data/raw/manifest.jsonl` contains one JSON object per image:

```json
{
  "sample_id": "syn_000000",
  "symbol_id": "symbol_000000",
  "image_path": "data/raw/syn_000000.png",
  "format": "EAN13",
  "payload": "1234567890128",
  "source": "synthetic",
  "severity": "mild",
  "eval_only": 0,
  "seed": 12345
}
```

To use real photos, place images in `data/raw/` and add matching manifest records. A `symbol_id` must identify one physical symbol; all captures of that symbol stay in the same split.

`data/processed/dataset.csv` contains metadata, label fields, and the fixed feature columns listed in `printsight.features.FEATURE_NAMES`.

`artifacts/model.joblib` contains the fitted model, calibrator, feature schema, threshold, and metadata. `artifacts/model_card.json` is a human-readable training/evaluation record.

## Configuration

Edit `configs/base.yaml` to change:

- input/output paths,
- decoder options and allowed formats,
- perturbation panel and `min_robust_successes`,
- synthetic generation ranges,
- split fractions and LightGBM parameters.

## Quality checks

```bash
uv run ruff check .
uv run mypy src
uv run pytest
```

The test suite covers decoder behavior, perturbation determinism, label thresholds, feature schema stability, grouped splitting, calibration/metrics, the training/inference round trip, and a Streamlit smoke test.

## Running from the repository

No container build is required. Clone the repo, run `uv sync --extra dev --extra app`, build the model with the script, and run Streamlit. Trained artifacts stay in `artifacts/` and are gitignored; the app loads `artifacts/model.joblib` from the repository root.
