"""Public response schemas for the weather web adapter."""

from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat, field_validator

Metric = Literal["temperature_c", "relative_humidity_percent", "precipitation_mm",
                 "rain_occurred", "wind_speed_kmh", "wind_direction_degrees", "uv_index", "us_aqi"]
Audience = Literal["general", "outdoor_workers", "sensitive_groups"]
Agent = Literal["forecast", "alert", "weather_report", "drift_detection"]


class ModelRef(BaseModel):
    name: str
    artifact: str | None = None
    dataset_sha256: str | None = None
    feature_schema_sha256: str | None = None
    selection: str | None = None
    fallback_for: str | None = None
    registry_version: int | None = None


class Prediction(BaseModel):
    metric: Metric
    horizon: int = Field(ge=1, le=24)
    valid_at_utc: AwareDatetime
    value: FiniteFloat
    unit: str
    model: ModelRef
    physical_bounds_applied: bool = False


class Provenance(BaseModel):
    mode: str | None = None
    dataset_sha256: str | None = None
    selection_source: str | None = None
    sources: dict[str, str] = Field(default_factory=dict)
    field_lineage: dict[str, dict[str, str | int]] = Field(default_factory=dict)
    provider_failures: dict[str, str] = Field(default_factory=dict)


class Alert(BaseModel):
    type: str
    metric: Metric
    severity: Literal["elevated", "high"]
    start_utc: AwareDatetime
    end_utc_exclusive: AwareDatetime
    threshold: FiniteFloat
    peak: FiniteFloat
    unit: str
    explanation: str
    audience: Audience
    precaution: str
    models: list[ModelRef]
    precautions: dict[str, str] = Field(default_factory=dict)


class Report(BaseModel):
    text: str
    provider: Literal["template", "template_fallback", "groq_layout", "groq_report"]
    alert_count: int


class Decision(BaseModel):
    agent: Agent
    status: str
    decision: str
    started_at_utc: AwareDatetime
    finished_at_utc: AwareDatetime


class AgentError(BaseModel):
    agent: Agent
    reason: str


class Drift(BaseModel):
    status: str | None = None
    evaluated_as_of_utc: AwareDatetime | None = None
    feature_flag_count: int | None = None
    forecast_error_flag_count: int | None = None
    affected_features: list[str] = Field(default_factory=list)
    affected_models: list[dict[str, str | int]] = Field(default_factory=list)
    features: list[dict[str, str | bool | FiniteFloat | None]] = Field(default_factory=list)
    forecast_errors: list[dict[str, str | bool | FiniteFloat | None]] = Field(default_factory=list)
    events: list[dict[str, str | int | FiniteFloat | None]] = Field(default_factory=list)
    thresholds: dict[str, FiniteFloat] = Field(default_factory=dict)
    recommended_action: str | None = None
    retraining_review_requested: bool | None = None


class RunSummary(BaseModel):
    request_id: UUID | None = None
    mode: Literal["local", "current", "synthetic"]
    issue_utc: AwareDatetime | None = None
    completed_at_utc: AwareDatetime | None = None
    forecast_status: str | None = None
    drift_status: str | None = None
    llm_failure: str | None = None
    llm_latency_ms: FiniteFloat | None = None


class Overview(RunSummary):
    city: Literal["karachi"]
    horizon: int = Field(ge=1, le=24)
    weather_aqi_inputs: dict[Metric, FiniteFloat | None]
    model_provenance: Provenance
    statuses: dict[Agent, str]
    source: Literal["sqlite", "bundled", "feed"]
    data_status: Literal["historical", "synthetic", "unavailable", "current", "modeled_inputs", "stale_current",
                         "archived_current"]
    inference_enabled: bool


class Forecast(BaseModel):
    issue_utc: AwareDatetime | None = None
    horizon: int = Field(ge=1, le=24)
    model_provenance: Provenance
    predictions: list[Prediction]
    coverage_gaps: list[dict[str, str | int]] = Field(default_factory=list)
    forecast_fallbacks: list[dict[str, str | int]] = Field(default_factory=list)


class Operations(BaseModel):
    started_at_utc: AwareDatetime | None = None
    statuses: dict[Agent, str]
    decisions: list[Decision] = Field(default_factory=list)
    errors: list[AgentError] = Field(default_factory=list)


class RunView(Overview, Forecast, Operations):
    alerts: list[Alert]
    report: Report | None
    drift: Drift


class Score(BaseModel):
    model: str
    n: int
    mae: FiniteFloat | None = None
    rmse: FiniteFloat | None = None
    r2: FiniteFloat | None = None


class Champion(BaseModel):
    hour: int
    name: str
    metric: str
    score: FiniteFloat
    reason: str


class Evaluation(BaseModel):
    cohort: Literal["SARIMAX", "LSTM"]
    horizon: int
    split: Literal["test"] = "test"
    metric: Literal["temperature_c"] = "temperature_c"
    scores: list[Score]
    source: Literal["local_artifacts", "bundled"]
    champions: list[Champion]
    validation_scores: list[Score]
    dataset_sha256: str | None = None
    validation_dataset_sha256: str | None = None
    champion_dataset_sha256: str | None = None


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    inference_enabled: bool


class Gate(BaseModel):
    decision: str
    run_at_utc: AwareDatetime
    drift_status: str
    manual_review_requested: bool
    training_executed: bool
    champion_changed: bool


class Ingestion(BaseModel):
    status: str
    run_at_utc: AwareDatetime
    persistent_write: bool
    row_count: int


class Mlops(BaseModel):
    cloud_verification: Literal["unverified"] = "unverified"
    dataset_available: bool
    dataset_sha256: str | None = None
    dataset_start_utc: AwareDatetime | None = None
    dataset_end_utc: AwareDatetime | None = None
    local_registry_package: bool
    ingestion: Ingestion | None
    training_gate: Gate | None


class RunInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    horizon: int = Field(default=24, strict=True, ge=1, le=24)
    issue: AwareDatetime | None = None
    audience: Audience = "general"

    @field_validator("issue", mode="before")
    @classmethod
    def require_iso_timestamp(cls, value):
        if value is not None and (not isinstance(value, str) or "T" not in value):
            raise ValueError("Issue time must be an ISO-8601 timestamp.")
        return value
