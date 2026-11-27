"""AudioTruth - Audio Ingestion and Authenticity Analysis Service."""

from pathlib import Path
from typing import Optional

from backend.app.core.config import settings
from backend.app.schemas.audio import (
    AnalysisResult,
    AudioCorruptedError,
    AudioEmptyError,
    AudioMetadata,
    AudioTooShortError,
    IngestionResponse,
    UnsupportedAudioFormatError,
)
from backend.ml.models.baseline import SpeechAuthenticityClassifier
from backend.ml.preprocessing.audio_loader import (
    assess_signal_quality,
    compute_file_sha256,
    create_segments,
    load_and_resample,
    save_canonical_audio,
    validate_and_read_metadata,
)


class AudioService:
    def __init__(self, model_path: Optional[Path] = None):
        self.upload_dir = settings.RAW_DATA_DIR / "uploads"
        self.processed_dir = settings.PROCESSED_DATA_DIR / "analysis"
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        # Lazy/safe model initialization
        default_model = settings.MODELS_DIR / "baseline_authenticity_v1.joblib"
        target_model = model_path or default_model
        if target_model.exists():
            self.classifier = SpeechAuthenticityClassifier(model_path=target_model)
        else:
            self.classifier = None

    def ingest_audio(self, file_bytes: bytes, filename: str) -> IngestionResponse:
        """
        Ingest, validate, and prepare an audio file for speech authenticity analysis.
        Preserves original raw audio file immutably.
        """
        if not file_bytes:
            raise AudioEmptyError("Uploaded file is empty (0 bytes).")

        ext = Path(filename).suffix.lower().lstrip(".")
        if ext not in settings.ALLOWED_EXTENSIONS:
            raise UnsupportedAudioFormatError(
                f"Unsupported format '.{ext}'. Supported formats: {', '.join(sorted(settings.ALLOWED_EXTENSIONS))}"
            )

        # 1. Compute SHA-256 for immutability & deduplication
        import hashlib
        sha256 = hashlib.sha256(file_bytes).hexdigest()

        # 2. Save raw file immutably in data/raw/uploads/<sha256>.<ext>
        raw_path = self.upload_dir / f"{sha256}.{ext}"
        if not raw_path.exists():
            with open(raw_path, "wb") as f:
                f.write(file_bytes)

        # 3. Validate container integrity and duration
        metadata = validate_and_read_metadata(raw_path)
        # Override original filename to reflect user upload name
        metadata.filename = filename

        # 4. Generate canonical 16 kHz mono analysis copy in data/processed/analysis/
        canonical_audio, canonical_sr = load_and_resample(raw_path, target_sr=settings.CANONICAL_SAMPLE_RATE)
        canonical_path = self.processed_dir / f"{sha256}_canonical_16k.wav"
        save_canonical_audio(canonical_audio, canonical_path, sr=canonical_sr)

        # 5. Extract 4-second segments with 1-second overlap
        segments_data = create_segments(canonical_audio, sr=canonical_sr)
        segment_metas = [meta for _, meta in segments_data]

        return IngestionResponse(
            status="success",
            message=f"Audio ingested, validated, and normalized to canonical 16 kHz mono ({len(segment_metas)} segments).",
            metadata=metadata,
            raw_file_path=str(raw_path),
            canonical_file_path=str(canonical_path),
            segment_count=len(segment_metas),
            segments=segment_metas,
        )

    def analyze_audio(self, file_bytes: bytes, filename: str) -> AnalysisResult:
        """
        Run complete end-to-end speech authenticity analysis:
        Ingestion -> SQA Guardrail -> Model Inference -> Calibrated Probabilistic Verdict.
        """
        ingest_res = self.ingest_audio(file_bytes, filename)
        raw_path = Path(ingest_res.raw_file_path)

        # Load canonical audio for signal quality assessment and feature extraction
        canonical_audio, canonical_sr = load_and_resample(raw_path, target_sr=settings.CANONICAL_SAMPLE_RATE)
        quality_report = assess_signal_quality(canonical_audio, sr=canonical_sr)
        segments = create_segments(canonical_audio, sr=canonical_sr)

        if self.classifier is None:
            # Fallback if model weights were deleted or not found
            default_model = settings.MODELS_DIR / "baseline_authenticity_v1.joblib"
            if default_model.exists():
                self.classifier = SpeechAuthenticityClassifier(model_path=default_model)
            else:
                raise RuntimeError("No trained model weights found in models/ directory.")

        return self.classifier.analyze_audio(
            segments=segments,
            quality_report=quality_report,
            metadata=ingest_res.metadata,
        )


audio_service = AudioService()
