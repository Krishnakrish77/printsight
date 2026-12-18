from __future__ import annotations

import json
from pathlib import Path

from printsight.data.ingest import ingest_external_datasets


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_ingest_external_datasets(tmp_settings) -> None:
    ext = tmp_settings.paths.external_dir
    _touch(ext / "enrico" / "dataset" / "UPC#01.BMP")
    _touch(ext / "artelab" / "BarcodeDatasets" / "Dataset1" / "a.jpg")
    _write(ext / "artelab" / "BarcodeDatasets" / "Dataset1" / "a.jpg.txt", "4902030187590\n")
    _touch(ext / "artelab" / "BarcodeDatasets" / "Dataset2" / "b.jpg")
    _write(ext / "artelab" / "BarcodeDatasets" / "Dataset2" / "b.jpg.txt", "4902030187590\n")
    _touch(ext / "deal" / "real" / "img" / "c.jpg")
    _write(ext / "deal" / "real" / "txt" / "c.txt", "1234567890128\n")
    _touch(ext / "lovasoa" / "dataset" / "000001.png")
    _write(ext / "lovasoa" / "dataset" / "000001.txt", "hello")
    _touch(ext / "dynamsoft" / "zxing-zbar" / "existing_dataset" / "1234567890128_1.jpg")
    challenging = ext / "dynamsoft" / "challenging-images"
    _touch(challenging / "single.jpg")
    _touch(challenging / "multi.jpg")
    _write(
        challenging / "annotations.json",
        json.dumps(
            {
                "images": [
                    {"file": "single.jpg", "barcodes": [{"text": "ABC", "format": "CODE_128"}]},
                    {
                        "file": "multi.jpg",
                        "barcodes": [
                            {"text": "ABC", "format": "CODE_128"},
                            {"text": "XYZ", "format": "CODE_128"},
                        ],
                    },
                ]
            }
        ),
    )

    records = ingest_external_datasets(tmp_settings)
    by_source: dict[str, list[dict]] = {}
    for record in records:
        by_source.setdefault(record["source"], []).append(record)

    assert set(by_source) == {
        "enrico",
        "artelab_autofocus",
        "artelab_no_autofocus",
        "deal",
        "lovasoa",
        "dynamsoft_off",
        "dynamsoft_challenging",
    }
    assert by_source["artelab_autofocus"][0]["eval_only"] == 0
    assert by_source["artelab_no_autofocus"][0]["eval_only"] == 1
    assert by_source["artelab_autofocus"][0]["symbol_id"] == "artelab_autofocus_4902030187590"
    assert by_source["deal"][0]["symbol_id"] == "deal_1234567890128"
    assert by_source["dynamsoft_off"][0]["payload"] == "1234567890128"
    assert len(by_source["dynamsoft_challenging"]) == 1
    assert by_source["dynamsoft_challenging"][0]["payload"] == "ABC"
    assert by_source["dynamsoft_challenging"][0]["eval_only"] == 1

    tmp_settings.ingest = tmp_settings.ingest.model_copy(update={"max_deal": 0, "max_lovasoa": 0})
    capped = ingest_external_datasets(tmp_settings)
    assert not any(record["source"] == "deal" for record in capped)
    assert not any(record["source"] == "lovasoa" for record in capped)
