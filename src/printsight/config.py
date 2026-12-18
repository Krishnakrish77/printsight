from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "printsight"
    seed: int = 42


class PathsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    artifacts_dir: Path = Path("artifacts")
    external_dir: Path = Path("data/external")
    manifest_path: Path = Path("data/raw/manifest.jsonl")
    dataset_path: Path = Path("data/processed/dataset.csv")
    splits_path: Path = Path("data/processed/splits.json")
    model_path: Path = Path("artifacts/model.joblib")
    model_card_path: Path = Path("artifacts/model_card.json")


class DecoderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    formats: list[str] = Field(default_factory=list)
    try_rotate: bool = True
    try_downscale: bool = True
    try_invert: bool = True
    return_errors: bool = True


class LabelingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_robust_successes: int = 8
    perturbations: list[str] = Field(default_factory=list)

    def validate_perturbation_count(self) -> None:
        if not self.perturbations:
            raise ValueError("labeling.perturbations must contain at least one perturbation")
        if not 0 <= self.min_robust_successes <= len(self.perturbations):
            raise ValueError(
                "labeling.min_robust_successes must be between 0 and the number of perturbations"
            )


class GenerationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    num_symbols: int = 200
    formats: list[str] = Field(default_factory=lambda: ["EAN13", "Code128", "QRCode"])
    canvas_size: int = 800
    barcode_width_fraction: tuple[float, float] = (0.30, 0.80)
    blur_sigma_range: tuple[float, float] = (0.0, 2.0)
    contrast_range: tuple[float, float] = (0.35, 1.0)
    noise_sigma_range: tuple[float, float] = (0.0, 10.0)
    jpeg_quality_range: tuple[int, int] = (20, 95)
    rotation_degrees: tuple[float, float] = (-8.0, 8.0)
    glare_probability: float = 0.25


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    val_fraction: float = 0.15
    test_fraction: float = 0.15
    n_estimators: int = 200
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 10
    random_state: int = 42
    threshold_metric: str = "f1"


class LightingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    augment_conditions: list[str] = Field(
        default_factory=lambda: [
            "white_diffuse",
            "red_660nm",
            "side_45",
            "glare",
            "low_light",
        ]
    )
    augment_max_records: int = 300


class IngestConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_deal: int = 1500
    max_lovasoa: int = 600
    max_dynamsoft_existing: int = 170


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = "PrintSight - Barcode Readability"
    max_image_dimension: int = 1600


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    decoder: DecoderConfig = Field(default_factory=DecoderConfig)
    labeling: LabelingConfig = Field(default_factory=LabelingConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    lighting: LightingConfig = Field(default_factory=LightingConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    app: AppConfig = Field(default_factory=AppConfig)

    def validate_semantics(self) -> None:
        self.labeling.validate_perturbation_count()
        if not 0 <= self.training.val_fraction < 1:
            raise ValueError("training.val_fraction must be in [0, 1)")
        if not 0 <= self.training.test_fraction < 1:
            raise ValueError("training.test_fraction must be in [0, 1)")
        if self.training.val_fraction + self.training.test_fraction >= 1:
            raise ValueError("training val_fraction + test_fraction must be < 1")
        if self.generation.num_symbols < 1:
            raise ValueError("generation.num_symbols must be >= 1")

    def ensure_directories(self) -> None:
        for path in (
            self.paths.raw_dir,
            self.paths.processed_dir,
            self.paths.artifacts_dir,
            self.paths.external_dir,
            self.paths.manifest_path.parent,
            self.paths.dataset_path.parent,
            self.paths.model_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)


def load_settings(config_path: str | Path) -> Settings:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    settings = Settings.model_validate(raw)
    settings.validate_semantics()
    return settings
