"""Pydantic v2 domain and API schemas for AudioTruth."""

from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field


class Verdict(str, Enum):
    """Primary four-class speech authenticity verdict."""

    HUMAN_RECORDED = "HUMAN_RECORDED"
    AI_GENERATED = "AI_GENERATED"
    MANIPULATED = "MANIPULATED"
    INCONCLUSIVE = "INCONCLUSIVE"


class SignalQualityReport(BaseModel):
    """Signal Quality Assessment (SQA) results and guardrail flags."""

    passed: bool
    duration_sec: float = Field(..., ge=0.0)
    sample_rate_original: int = Field(..., ge=0)
    channels_original: int = Field(..., ge=0)
    clipping_ratio: float = Field(..., ge=0.0, le=1.0)
    silence_ratio: float = Field(..., ge=0.0, le=1.0)
    estimated_snr_db: float
    failure_reasons: list[str] = Field(default_factory=list)


class AcousticIndicators(BaseModel):
    """Interpretable acoustic and forensic indicators."""

    spectral_rolloff_hz: float
    spectral_centroid_hz: float
    spectral_flatness: float
    zero_crossing_rate: float
    rms_energy_db: float
    pitch_stability: float
    spectral_flux_max: float
    phase_discontinuity_score: float


class ConfidenceInterval(BaseModel):
    """Calibrated confidence interval around the synthetic probability."""

    lower: float = Field(..., ge=0.0, le=1.0)
    upper: float = Field(..., ge=0.0, le=1.0)
    confidence_level: float = Field(default=0.95, ge=0.0, le=1.0)


class ProbabilisticScores(BaseModel):
    """Calibrated class probability distribution."""

    human_recorded: float = Field(..., ge=0.0, le=1.0)
    ai_generated: float = Field(..., ge=0.0, le=1.0)
    manipulated: float = Field(..., ge=0.0, le=1.0)


class AnalysisResult(BaseModel):
    """Complete forensic analysis response returned by /api/v1/analyze."""

    analysis_id: str
    filename: str
    sha256: str
    verdict: Verdict
    verdict_reason: str
    calibrated_ai_probability: float = Field(..., ge=0.0, le=1.0)
    confidence_interval: ConfidenceInterval
    probabilities: ProbabilisticScores
    signal_quality: SignalQualityReport
    acoustic_indicators: AcousticIndicators | None = None
    model_version: str
    analyzed_at: datetime


class ModelInfoResponse(BaseModel):
    """Metadata and benchmark evaluation metrics for the active model."""

    model_name: str
    model_version: str
    model_type: str
    loaded: bool
    feature_dim: int
    calibration_method: str
    uncertainty_thresholds: dict[str, float]
    evaluation_metrics: dict[str, float] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Service health response."""

    status: str
    service: str
    version: str
    components: dict[str, str]
