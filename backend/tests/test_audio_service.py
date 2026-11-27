"""AudioTruth - Unit & Integration Tests for AudioService."""

from pathlib import Path
import pytest

from backend.app.schemas.audio import (
    AudioEmptyError,
    AudioTooShortError,
    AuthenticityVerdict,
    UnsupportedAudioFormatError,
)
from backend.app.services.audio_service import audio_service


def test_audio_service_ingest_preserves_raw_file(clean_wav_stereo):
    file_bytes = clean_wav_stereo.read_bytes()
    response = audio_service.ingest_audio(file_bytes, "test_upload.wav")

    assert response.status == "success"
    assert response.metadata.channels == 2
    assert response.metadata.sample_rate == 44100
    assert response.segment_count == 2

    # Verify raw file exists immutably on disk
    raw_path = Path(response.raw_file_path)
    assert raw_path.exists()
    assert raw_path.read_bytes() == file_bytes

    # Verify canonical file was generated
    canonical_path = Path(response.canonical_file_path)
    assert canonical_path.exists()
    assert canonical_path.suffix == ".wav"


def test_audio_service_ingest_empty_rejected():
    with pytest.raises(AudioEmptyError):
        audio_service.ingest_audio(b"", "empty.wav")


def test_audio_service_ingest_unsupported_rejected():
    with pytest.raises(UnsupportedAudioFormatError):
        audio_service.ingest_audio(b"fake_ogg_bytes", "audio.ogg")


def test_audio_service_analyze_clipped_triggers_inconclusive(clipped_audio_wav):
    file_bytes = clipped_audio_wav.read_bytes()
    result = audio_service.analyze_audio(file_bytes, "severely_clipped.wav")

    assert result.verdict == AuthenticityVerdict.INCONCLUSIVE
    assert result.is_conclusive is False
    assert result.signal_quality.is_acceptable is False
    assert any("clipping" in w.lower() for w in result.signal_quality.warnings)


def test_audio_service_analyze_real_speech_pipeline(real_speech_sample):
    if not real_speech_sample.exists():
        pytest.skip("Real speech sample not present in data/raw/real/")

    file_bytes = real_speech_sample.read_bytes()
    result = audio_service.analyze_audio(file_bytes, real_speech_sample.name)

    assert result.verdict in [
        AuthenticityVerdict.HUMAN_RECORDED,
        AuthenticityVerdict.AI_GENERATED,
        AuthenticityVerdict.INCONCLUSIVE,
    ]
    assert 0.0 <= result.synthetic_probability <= 1.0
    assert 0.0 <= result.confidence_score <= 1.0
    assert len(result.segment_predictions) > 0
    assert result.model_version is not None
