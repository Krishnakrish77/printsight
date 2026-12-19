# PrintSight - Barcode Readability Prediction

An end-to-end ML project for assessing barcode readability, with a Streamlit app. Proxy labels are **readable**, **fragile**, or **unreadable**; the trained binary classifier predicts whether a symbol is **Readable** or **Unreadable** from image, lighting, and decoder-derived features.

It is intentionally a **proxy** implementation: labels come from a reference decoder (`zxing-cpp`) and a deterministic perturbation panel, augmented with standards-inspired lighting simulations. It does not claim to represent every physical scanner or replace ISO/IEC verification.

## What is implemented

- Synthetic barcode generation across EAN-13, Code 128, and QR.
- External dataset ingestion for Enrico, Artelab, DEAL, Dynamsoft, and lovasoa datasets (see below).
- Reference decoding with `zxing-cpp` and ROI extraction.
- Proxy labeling:
  - `readable`: original decodes and at least 8/10 perturbation variants decode.
  - `fragile`: original decodes, but fewer than 8/10 variants decode.
  - `unreadable`: original does not decode.
- Tabular feature extraction: image quality, blur, contrast, clipping, noise, geometry, decoder-derived metadata (decoded flag, ROI geometry, rotation, format/ECC indicators), a PPM proxy, and standards-inspired lighting diagnostics.
- Lighting-conditioned training augmentation: selected training images are also prepared under simulated white-diffuse, red-660nm, oblique-side, specular-glare, and low-light conditions while keeping the same `symbol_id`.
- Grouped train/validation/test split by physical symbol, stratified by readability label and source.
- LightGBM binary classifier, isotonic probability calibration, threshold selection, and evaluation metrics.
- Model artifact + model card with calibration/evaluation metadata and per-source metrics; the trained model and card are committed for deployment.
- Streamlit app showing a decoder card and ML prediction card separately, with a lighting-condition selector, diagnostics, lighting reliability sweep, and feature snapshot.
- Offline build script, tests, lint/type checks, and CI.

## Repository layout

```text
app/streamlit_app.py             Streamlit UI
configs/base.yaml                Paths, decoder, labeling, generation, lighting, ingest, training, and app settings
src/printsight/
  config.py                      Pydantic config loader
  decoder.py                     zxing-cpp wrapper + ROI helpers
  perturbations.py               Deterministic degradation panel
  labeling.py                    Proxy label generation
  lighting.py                    Lighting diagnostics + simulation presets
  features.py                    Fixed-order numeric feature vector
  schemas.py                     Decoder and prediction data structures
  data/generate.py               Synthetic image generator
  data/ingest.py                 External dataset manifest ingestion
  data/prepare.py                Labeling, lighting augmentation, and feature extraction → dataset.csv
  modeling/split.py              Stratified grouped splits by symbol
  modeling/calibration.py        Isotonic calibrator
  modeling/metrics.py            AUROC/AUPRC/Brier/ECE/false-safe metrics
  modeling/train.py              Training + artifact/model card
  modeling/predict.py            Inference + explanation heuristics
scripts/build_model.py           Generate → ingest → prepare → train pipeline
tests/                           Unit, pipeline, and Streamlit smoke tests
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

The build script creates synthetic data, appends external records to `data/raw/manifest.jsonl`, and runs `prepare_dataset`. For non-held-out records, `configs/base.yaml` controls how many records receive lighting-variant rows (`lighting.augment_max_records`) and which simulated conditions are used (`lighting.augment_conditions`).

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

1. **Image input:** upload a PNG/JPG/BMP/WEBP image or capture a photo with the browser/device camera (`st.camera_input`), then optionally select a lighting condition for assessment. Available conditions are original image, white diffuse (grayscale proxy), red 660 nm proxy, oblique side lighting, specular glare, and low light + noise. The selected simulation is applied before decoding and model inference.
2. **Image inspection:** annotated symbol box, original upload, and symbol ROI tabs (or assessment image + original upload when no symbol box is detected), plus resolution, assessment, format, and ROI chips. Lighting diagnostics show white contrast, red-channel (~660 nm) contrast proxy, illumination unevenness, highlights, clipping, and warning observations.
3. **Decoder card:** whether the reference decoder reads the image now, plus payload/format/rotation/error details.
4. **ML model card:** `Readable` / `Unreadable` classifier verdict and calibrated probability, shown even when the decoder fails so the two answers can be compared. A disagreement note appears when the decoder and model answers differ.
5. **Lighting reliability sweep:** decoder result, model verdict, and calibrated probability for the original image and each lighting simulation, with the active condition highlighted.
6. **Likely factors and feature snapshot:** explanatory factors appear for `Unreadable` predictions; a feature snapshot expander shows the model input vector.

The decoder and model are shown as separate cards because they answer different questions: the decoder reports what it can read now, while the model gives a separate readability prediction. Note that the model uses image features plus decoder-derived metadata (for example `decoded`, ROI geometry, and rotation), so it is not decoder-independent; it is shown for comparison even when decoding fails. Lighting diagnostics and simulations are standards-inspired proxies, not ISO/IEC 15416/15415 compliance grades.

## Data contract

`data/raw/manifest.jsonl` contains one JSON object per image. External dataset records may additionally include `payload` and `format`; `eval_only=1` marks held-out evaluation sources.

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

`data/processed/dataset.csv` contains metadata, label fields, `lighting_condition`, and the fixed feature columns listed in `printsight.features.FEATURE_NAMES`. Lighting-augmented rows have sample IDs suffixed with `__light_<condition>` and share the original `symbol_id`.

`artifacts/model.joblib` contains the fitted model, calibrator, feature schema, threshold, and metadata. `artifacts/model_card.json` is a human-readable training/evaluation record. Both are tracked so Streamlit Community Cloud can load the model without training; raw data and intermediate datasets remain gitignored.

## Configuration

Edit `configs/base.yaml` to change:

- input/output paths,
- decoder options and allowed formats,
- perturbation panel and `min_robust_successes`,
- synthetic generation ranges,
- lighting augmentation conditions and `augment_max_records`,
- external ingestion caps (`ingest.max_deal`, `max_lovasoa`, `max_dynamsoft_existing`),
- split fractions and LightGBM parameters,
- app title and `max_image_dimension`.

## Quality checks

```bash
uv run ruff check .
uv run mypy src
uv run pytest
```

The test suite covers decoder behavior, perturbation determinism, label thresholds, feature schema stability, lighting diagnostics/simulations, external ingestion, stratified grouped splitting, calibration/metrics, the training/inference round trip, and a Streamlit smoke test.

## Running from the repository

No container build is required. Clone the repo, run `uv sync --extra dev --extra app`, build the model with the script, and run Streamlit. `artifacts/model.joblib` and `artifacts/model_card.json` are committed so the deployed app loads the trained model directly; datasets and other files under `artifacts/` stay gitignored.
