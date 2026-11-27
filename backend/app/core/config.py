"""AudioTruth - Central Application Configuration and Processing Parameters."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AUDIOTRUTH_")
    # Application Info
    APP_NAME: str = "AudioTruth"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # Audio Canonical Specifications
    CANONICAL_SAMPLE_RATE: int = 16000  # 16 kHz standard for speech ML
    CANONICAL_CHANNELS: int = 1         # Mono
    SEGMENT_DURATION_SEC: float = 4.0   # 4.0 seconds per analysis window
    SEGMENT_OVERLAP_SEC: float = 1.0    # 1.0 second sliding overlap
    
    # Validation Constraints
    MIN_AUDIO_DURATION_SEC: float = 1.0   # Reject clips shorter than 1 second
    MAX_AUDIO_DURATION_SEC: float = 600.0 # 10 minutes maximum for synchronous API
    MAX_UPLOAD_SIZE_BYTES: int = 50 * 1024 * 1024  # 50 MB
    ALLOWED_EXTENSIONS: set[str] = {"wav", "mp3", "flac"}

    # Signal Quality Guardrails (SQA)
    MAX_CLIPPING_RATIO: float = 0.01   # Max 1% samples clipped
    MAX_SILENCE_RATIO: float = 0.70    # Max 70% silence
    MIN_ESTIMATED_SNR_DB: float = 10.0 # Minimum SNR threshold in dB

    # Uncertainty Calibration Thresholds
    # p < 0.35 -> HUMAN_RECORDED
    # p > 0.65 -> AI_GENERATED
    # 0.35 <= p <= 0.65 -> INCONCLUSIVE
    INCONCLUSIVE_LOW_THRESHOLD: float = 0.35
    INCONCLUSIVE_HIGH_THRESHOLD: float = 0.65

    # Storage Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent.parent
    RAW_DATA_DIR: Path = BASE_DIR / "data" / "raw"
    PROCESSED_DATA_DIR: Path = BASE_DIR / "data" / "processed"
    MANIFESTS_DIR: Path = BASE_DIR / "data" / "manifests"
    MODELS_DIR: Path = BASE_DIR / "models"




settings = Settings()
