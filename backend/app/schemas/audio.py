"""AudioTruth - Pydantic Domain Schemas for Audio Ingestion, Quality, and Analysis."""

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class AuthenticityVerdict(str, Enum):
    HUMAN_RECORDED = "HUMAN_RECORDED"
    AI_GENERATED = "AI_GENERATED"
    MANIPULATED = "MANIPULATED"
    INCONCLUSIVE = "INCONCLUSIVE"


class AudioFormat(str, Enum):
    WAV = "wav"
    MP3 = "mp3"
    FLAC = "flac"


class AudioMetadata(BaseModel):
    filename: str = Field(..., description="Original filename uploaded by client")
    format: str = Field(..., description="Detected audio container format")
    duration_sec: float = Field(..., description="Audio duration in seconds")
    sample_rate: int = Field(..., description="Original sampling rate in Hz")
    channels: int = Field(..., description="Original channel count (1=mono, 2=stereo)")
    file_size_bytes: int = Field(..., description="File size in bytes")
    sha256: str = Field(..., description="SHA-256 cryptographic checksum of original raw file")


class AudioSegment(BaseModel):
    segment_index: int = Field(..., description="0-based sequence index")
    start_sec: float = Field(..., description="Segment start timestamp in seconds")
    end_sec: float = Field(..., description="Segment end timestamp in seconds")
    start_sample: int = Field(..., description="Start sample index in canonical 16kHz stream")
    end_sample: int = Field(..., description="End sample index in canonical 16kHz stream")
    is_padded: bool = Field(default=False, description="Whether short segment was zero-padded to reach 4.0s")


class SignalQualityReport(BaseModel):
    clipping_ratio: float = Field(..., description="Fraction of samples hitting digital ceiling (|x| >= 0.999)")
    silence_ratio: float = Field(..., description="Fraction of duration categorized as silent (RMS < threshold)")
    estimated_snr_db: float = Field(..., description="Estimated Signal-to-Noise Ratio in decibels")
    is_acceptable: bool = Field(..., description="Whether audio quality meets minimum threshold for reliable ML analysis")
    warnings: list[str] = Field(default_factory=list, description="Descriptive quality warnings triggering inconclusive status")


class ForensicReport(BaseModel):
    spectral_cliff_detected: bool = Field(default=False, description="Whether an artificial brick-wall frequency cutoff was detected")
    cutoff_freq_hz: Optional[float] = Field(default=None, description="Frequency ceiling in Hz where spectral energy drops sharply")
    jitter_pct: float = Field(default=1.0, description="Cycle-to-cycle vocal pitch jitter percentage")
    shimmer_pct: float = Field(default=3.0, description="Cycle-to-cycle vocal amplitude shimmer percentage")
    hnr_db: float = Field(default=15.0, description="Harmonics-to-Noise Ratio in dB")
    pronunciation_anomaly_score: float = Field(default=0.0, description="Phonetic / prosodic cadence and stress irregularity score (0.0 to 1.0)")
    bicoherence_score: Optional[float] = Field(default=None, description="Higher-order spectral bispectrum phase coupling metric (AlBadawy et al., IEEE)")
    spectral_slope_db_per_octave: Optional[float] = Field(default=None, description="High-frequency spectral decay rate in dB/octave (Frank & Schonherr, NeurIPS)")
    lfcc_ripple_score: Optional[float] = Field(default=None, description="Linear-frequency cepstral vocoder deconvolution ripple metric")
    detected_artifacts: list[str] = Field(default_factory=list, description="List of explainable forensic artifacts identified")


class SegmentPrediction(BaseModel):
    segment_index: int
    start_sec: float
    end_sec: float
    synthetic_probability: float = Field(..., ge=0.0, le=1.0, description="Calibrated probability of AI generation")
    verdict: AuthenticityVerdict
    confidence: float = Field(..., ge=0.0, le=1.0, description="Certainty score of the segment verdict")


class AnalysisResult(BaseModel):
    audio_metadata: AudioMetadata
    signal_quality: SignalQualityReport
    forensics: ForensicReport = Field(default_factory=ForensicReport)
    verdict: AuthenticityVerdict
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Overall confidence (0.0=uncertain, 1.0=highest)")
    synthetic_probability: float = Field(..., ge=0.0, le=1.0, description="Aggregated calibrated probability of AI generation")
    is_conclusive: bool = Field(..., description="False if quality guardrail or uncertainty margin trips")
    verdict_rationale: str = Field(..., description="Human-interpretable explanation of the decision")
    segment_predictions: list[SegmentPrediction] = Field(default_factory=list)
    model_version: str = Field(default="AudioTruth-Forensic-Ensemble-v1")


class IngestionResponse(BaseModel):
    status: str = Field(default="success")
    message: str
    metadata: AudioMetadata
    raw_file_path: str
    canonical_file_path: str
    segment_count: int
    segments: list[AudioSegment]


# Domain Exceptions
class AudioValidationError(Exception):
    pass

class AudioEmptyError(AudioValidationError):
    pass

class AudioCorruptedError(AudioValidationError):
    pass

class AudioTooShortError(AudioValidationError):
    pass

class UnsupportedAudioFormatError(AudioValidationError):
    pass
