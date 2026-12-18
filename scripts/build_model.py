from __future__ import annotations

import json
from pathlib import Path

from printsight.config import load_settings
from printsight.data.generate import generate_synthetic_dataset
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
    frame = prepare_dataset(settings)
    metadata = train_model(settings)

    summary = {
        "generated": len(records),
        "prepared": int(len(frame)),
        "labels": frame["label"].value_counts().to_dict(),
        "threshold": metadata["threshold"],
        "test_metrics": metadata["test_metrics"],
        "model": str(settings.paths.model_path),
    }
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
