from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class DecodeResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    valid: bool
    text: str | None = None
    format: str | None = None
    bbox: tuple[float, float, float, float] | None = None
    rotation: float | None = None
    ec_level: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    position: list[tuple[float, float]] | None = None
    extra: dict[str, Any] | None = None


class LabelOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: Literal["readable", "fragile", "unreadable"]
    is_readable: bool
    original_decoded: bool
    original_text: str | None = None
    original_format: str | None = None
    expected_payload: str | None = None
    perturbation_successes: int = 0
    perturbation_total: int = 0
    success_rate: float = 0.0
    error: str | None = None
    perturbation_results: dict[str, bool] = Field(default_factory=dict)


class PredictionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["Readable", "Fragile", "Unreadable"]
    p_readable: float
    threshold: float
    decoded: bool
    decoded_text: str | None = None
    decoded_format: str | None = None
    decoded_error: str | None = None
    reasons: list[str] = Field(default_factory=list)
    features: dict[str, float] = Field(default_factory=dict)
