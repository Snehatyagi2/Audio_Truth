"""AudioTruth - Forensic Feature Extraction and Ensemble Unit Tests."""

import numpy as np
import pytest
from pathlib import Path

from backend.ml.preprocessing.forensics import (
    detect_spectral_cliff,
    extract_glottal_jitter_shimmer,
    extract_prosody_and_pronunciation_metrics,
)
from backend.ml.models.forensic_ensemble import ForensicAuthenticityEnsemble
from backend.app.schemas.audio import (
    AudioMetadata,
    SignalQualityReport,
    AudioSegment,
    AuthenticityVerdict,
)


def test_glottal_jitter_shimmer_synthetic_sine():
    """Verify jitter & shimmer extraction on clean sine wave."""
    sr = 16000
    t = np.linspace(0, 2.0, int(sr * 2.0), endpoint=False)
    # 200 Hz tone
    audio = 0.5 * np.sin(2 * np.pi * 200 * t)

    res = extract_glottal_jitter_shimmer(audio, sr=sr)
    assert "jitter_pct" in res
    assert "shimmer_pct" in res
    assert "hnr_db" in res
    assert "is_abnormal" in res
    # A perfect mathematical sine wave has virtually zero jitter (< 0.35%), which is synthetic
    assert res["jitter_pct"] < 0.5


def test_prosody_and_pronunciation_metrics():
    """Verify prosodic PVI and cadence extraction."""
    sr = 16000
    t = np.linspace(0, 3.0, int(sr * 3.0), endpoint=False)
    # Modulated audio simulating speech pulses
    carrier = np.sin(2 * np.pi * 180 * t)
    modulator = (np.sin(2 * np.pi * 4 * t) + 1.0) / 2.0
    audio = 0.4 * carrier * modulator

    res = extract_prosody_and_pronunciation_metrics(audio, sr=sr)
    assert "prosodic_pvi" in res
    assert "energy_dynamics_ratio" in res
    assert "pitch_acceleration" in res
    assert "pronunciation_anomaly_score" in res
    assert 0.0 <= res["pronunciation_anomaly_score"] <= 1.0


def test_spectral_cliff_nonexistent_file():
    """Nonexistent audio file safely returns no cliff."""
    res = detect_spectral_cliff(Path("nonexistent_audio_file.wav"))
    assert res["has_brickwall_cutoff"] is False
    assert res["cutoff_frequency_hz"] is None


def test_forensic_ensemble_inconclusive_on_bad_quality(tmp_path):
    """Ensemble safely defers to inconclusive when signal quality fails."""
    ensemble = ForensicAuthenticityEnsemble()
    meta = AudioMetadata(
        filename="unusable.wav",
        format="wav",
        file_size_bytes=100,
        duration_sec=4.0,
        sample_rate=16000,
        channels=1,
        sha256="test_sha",
    )
    unacceptable_quality = SignalQualityReport(
        estimated_snr_db=5.0,
        clipping_ratio=0.15,
        silence_ratio=0.5,
        is_acceptable=False,
        warnings=["Severe clipping detected"],
    )

    audio = np.zeros(16000 * 4)
    seg_meta = AudioSegment(
        segment_index=0, start_sec=0.0, end_sec=4.0, start_sample=0, end_sample=64000
    )

    result = ensemble.analyze_audio_forensics(
        raw_audio_path=tmp_path / "dummy.wav",
        canonical_audio=audio,
        segments=[(audio, seg_meta)],
        quality_report=unacceptable_quality,
        metadata=meta,
    )

    assert result.verdict == AuthenticityVerdict.INCONCLUSIVE
    assert result.is_conclusive is False
    assert "Severe clipping detected" in result.verdict_rationale
