from __future__ import annotations

import json
from pathlib import Path

from printsight.config import load_settings
from printsight.data.generate import generate_synthetic_dataset
from printsight.data.ingest import append_manifest_records, ingest_external_datasets
from printsight.data.prepare import prepare_dataset
from printsight.logging import configure_logging
from printsight.modeling.train import train_model

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "base.yaml"


def main() -> None:
    configure_logging()
    settings = load_settings(DEFAULT_CONFIG)
    settings.ensure_directories()

    records = generate_synthetic_dataset(settings)
    external_records = ingest_external_datasets(settings)
    append_manifest_records(settings.paths.manifest_path, external_records)
    frame = prepare_dataset(settings)
    metadata = train_model(settings)

    summary = {
        "synthetic": len(records),
        "external": len(external_records),
        "prepared": int(len(frame)),
        "sources": frame["source"].value_counts().to_dict(),
        "labels": frame["label"].value_counts().to_dict(),
        "threshold": metadata["threshold"],
        "test_metrics": metadata["test_metrics"],
        "eval_metrics": metadata.get("eval_metrics"),
        "eval_metrics_by_source": metadata.get("eval_metrics_by_source", {}),
        "model": str(settings.paths.model_path),
    }
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
