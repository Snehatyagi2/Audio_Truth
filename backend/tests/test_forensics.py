"""AudioTruth - Forensic Feature Extraction and Ensemble Unit Tests."""

import numpy as np
import pytest
from pathlib import Path

from backend.ml.preprocessing.forensics import (
    detect_spectral_cliff,
    extract_bicoherence_metric,
    extract_glottal_jitter_shimmer,
    extract_lfcc_ripple_ratio,
    extract_prosody_and_pronunciation_metrics,
    extract_spectral_decay_slope,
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


def test_bicoherence_metric_extraction():
    """Verify higher-order bispectral phase coupling computation."""
    sr = 16000
    t = np.linspace(0, 2.0, int(sr * 2.0), endpoint=False)
    # Coupled signal: f1 (200Hz) + f2 (400Hz) + f3 (600Hz) with phase relationship
    s1 = np.sin(2 * np.pi * 200 * t)
    s2 = np.sin(2 * np.pi * 400 * t)
    s3 = np.sin(2 * np.pi * 600 * t)
    coupled_signal = 0.3 * (s1 + s2 + s3) + 0.1 * (s1 * s2)

    res = extract_bicoherence_metric(coupled_signal, sr=sr)
    assert "bicoherence_score" in res
    assert "is_decoupled" in res
    assert 0.0 <= res["bicoherence_score"] <= 1.0


def test_spectral_decay_slope_extraction():
    """Verify physical lip-radiation spectral decay slope fitting."""
    sr = 16000
    t = np.linspace(0, 2.0, int(sr * 2.0), endpoint=False)
    # Pink noise / natural decay
    noise = np.random.randn(len(t))
    from scipy.signal import butter, lfilter
    b, a = butter(1, 1000 / (sr / 2), btype='low')
    filtered = lfilter(b, a, noise)

    res = extract_spectral_decay_slope(filtered, sr=sr)
    assert "spectral_slope_db_per_octave" in res
    assert "is_abnormal_slope" in res
    assert isinstance(res["spectral_slope_db_per_octave"], float)


def test_lfcc_ripple_ratio_extraction():
    """Verify linear-frequency cepstral analysis."""
    sr = 16000
    t = np.linspace(0, 2.0, int(sr * 2.0), endpoint=False)
    audio = 0.5 * np.sin(2 * np.pi * 300 * t)

    res = extract_lfcc_ripple_ratio(audio, sr=sr)
    assert "lfcc_ripple_ratio" in res
    assert "has_vocoder_ripple" in res
    assert res["lfcc_ripple_ratio"] >= 0.0
