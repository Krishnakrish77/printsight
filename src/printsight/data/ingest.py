from __future__ import annotations

import json
import logging
import random
import re
from pathlib import Path
from typing import Any

from ..config import Settings

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

_FORMAT_MAP = {
    "CODE_128": "Code 128",
    "Code128": "Code 128",
    "CODE_39_EXTENDED": "Code 39",
    "QR_CODE": "QR Code",
    "QRCode": "QR Code",
    "DATAMATRIX": "Data Matrix",
    "DataMatrix": "Data Matrix",
    "EAN13": "EAN-13",
    "EAN_13": "EAN-13",
    "EAN_8": "EAN-8",
    "UPC_A": "UPC-A",
    "ITF": "ITF",
    "PDF417": "PDF417",
}


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return cleaned or "item"


def _manifest_image_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved)


def _images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _read_text(path: Path) -> str | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return None
    return text.splitlines()[0].strip() or None


def _take(images: list[Path], limit: int, seed: int) -> list[Path]:
    if limit <= 0:
        return []
    if limit >= len(images):
        return images
    indices = sorted(random.Random(seed).sample(range(len(images)), limit))
    return [images[index] for index in indices]


def _record(
    *,
    sample_id: str,
    symbol_id: str,
    image_path: Path,
    source: str,
    payload: str | None,
    format_name: str | None,
    severity: str | None,
    eval_only: int,
    index: int,
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "symbol_id": symbol_id,
        "image_path": _manifest_image_path(image_path),
        "format": format_name,
        "payload": payload,
        "source": source,
        "severity": severity,
        "eval_only": eval_only,
        "seed": index,
    }


def ingest_enrico(external_dir: Path) -> list[dict[str, Any]]:
    root = external_dir / "enrico" / "Barcodes-verification-main" / "dataset"
    if not root.is_dir():
        root = external_dir / "enrico" / "dataset"
    records: list[dict[str, Any]] = []
    for index, image in enumerate(_images(root)):
        sample_id = f"enrico_{_slug(image.stem)}"
        records.append(
            _record(
                sample_id=sample_id,
                symbol_id=sample_id,
                image_path=image,
                source="enrico",
                payload=None,
                format_name=None,
                severity="print_quality",
                eval_only=1,
                index=index,
            )
        )
    return records


def ingest_artelab(external_dir: Path) -> list[dict[str, Any]]:
    base = external_dir / "artelab" / "BarcodeDatasets"
    records: list[dict[str, Any]] = []
    for dataset_name, source, eval_only, severity in (
        ("Dataset1", "artelab_autofocus", 0, "autofocus"),
        ("Dataset2", "artelab_no_autofocus", 1, "no_autofocus"),
    ):
        directory = base / dataset_name
        for index, image in enumerate(_images(directory)):
            payload = _read_text(image.with_name(f"{image.name}.txt"))
            if payload is None:
                continue
            sample_id = f"{source}_{_slug(image.stem)}"
            records.append(
                _record(
                    sample_id=sample_id,
                    symbol_id=f"{source}_{payload}",
                    image_path=image,
                    source=source,
                    payload=payload,
                    format_name="EAN-13",
                    severity=severity,
                    eval_only=eval_only,
                    index=index,
                )
            )
    return records


def ingest_deal(external_dir: Path, *, max_samples: int, seed: int = 0) -> list[dict[str, Any]]:
    root = external_dir / "deal" / "real"
    image_dir = root / "img"
    text_dir = root / "txt"
    records: list[dict[str, Any]] = []
    for image in _take(_images(image_dir), max_samples, seed):
        payload = _read_text(text_dir / f"{image.stem}.txt")
        if payload is None:
            continue
        sample_id = f"deal_{_slug(image.stem)}"
        records.append(
            _record(
                sample_id=sample_id,
                symbol_id=f"deal_{payload}",
                image_path=image,
                source="deal",
                payload=payload,
                format_name="EAN-13",
                severity="real",
                eval_only=0,
                index=len(records),
            )
        )
    return records


def ingest_lovasoa(external_dir: Path, *, max_samples: int, seed: int = 0) -> list[dict[str, Any]]:
    directory = external_dir / "lovasoa" / "dataset"
    records: list[dict[str, Any]] = []
    for image in _take(_images(directory), max_samples, seed):
        payload = _read_text(image.with_suffix(".txt"))
        if payload is None:
            continue
        sample_id = f"lovasoa_{_slug(image.stem)}"
        records.append(
            _record(
                sample_id=sample_id,
                symbol_id=sample_id,
                image_path=image,
                source="lovasoa",
                payload=payload,
                format_name="QRCode",
                severity="distorted",
                eval_only=0,
                index=len(records),
            )
        )
    return records


def _dynamsoft_format(raw: str | None) -> str | None:
    if not raw:
        return None
    return _FORMAT_MAP.get(raw)


def ingest_dynamsoft(
    external_dir: Path, *, max_existing: int, seed: int = 0
) -> list[dict[str, Any]]:
    root = external_dir / "dynamsoft" / "zxing-zbar"
    records: list[dict[str, Any]] = []

    existing_dir = root / "existing_dataset"
    for image in _take(_images(existing_dir), max_existing, seed):
        payload = image.stem.rsplit("_", 1)[0]
        sample_id = f"dynamsoft_off_{_slug(image.stem)}"
        records.append(
            _record(
                sample_id=sample_id,
                symbol_id=f"dynamsoft_off_{payload}",
                image_path=image,
                source="dynamsoft_off",
                payload=payload,
                format_name=None,
                severity="real",
                eval_only=0,
                index=len(records),
            )
        )

    challenging_dir = external_dir / "dynamsoft" / "challenging-images"
    annotations = challenging_dir / "annotations.json"
    if annotations.is_file():
        payload_data = json.loads(annotations.read_text(encoding="utf-8"))
        for item in payload_data.get("images", []):
            barcodes = item.get("barcodes") or []
            texts = [str(barcode.get("text", "")).strip() for barcode in barcodes]
            unique_texts = sorted({text for text in texts if text})
            if len(unique_texts) != 1:
                continue
            image = challenging_dir / str(item["file"])
            if not image.is_file():
                continue
            sample_id = f"dynamsoft_chal_{_slug(image.stem)}"
            records.append(
                _record(
                    sample_id=sample_id,
                    symbol_id=sample_id,
                    image_path=image,
                    source="dynamsoft_challenging",
                    payload=unique_texts[0],
                    format_name=_dynamsoft_format(barcodes[0].get("format")),
                    severity="challenging",
                    eval_only=1,
                    index=len(records),
                )
            )
    return records


def ingest_external_datasets(settings: Settings) -> list[dict[str, Any]]:
    external_dir = settings.paths.external_dir
    if not external_dir.is_dir():
        return []
    groups = [
        ("enrico", ingest_enrico(external_dir)),
        ("artelab", ingest_artelab(external_dir)),
        (
            "deal",
            ingest_deal(
                external_dir,
                max_samples=settings.ingest.max_deal,
                seed=settings.project.seed,
            ),
        ),
        (
            "lovasoa",
            ingest_lovasoa(
                external_dir,
                max_samples=settings.ingest.max_lovasoa,
                seed=settings.project.seed + 1,
            ),
        ),
        (
            "dynamsoft",
            ingest_dynamsoft(
                external_dir,
                max_existing=settings.ingest.max_dynamsoft_existing,
                seed=settings.project.seed + 2,
            ),
        ),
    ]
    records: list[dict[str, Any]] = []
    for name, group in groups:
        if group:
            logger.info("Ingested %d records from %s", len(group), name)
        records.extend(group)
    return records


def append_manifest_records(manifest_path: Path, records: list[dict[str, Any]]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
