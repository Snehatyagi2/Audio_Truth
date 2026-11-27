"""AudioTruth - Unit Tests for Audio Loader, Resampling, Segmentation, and SQA."""

import pytest
import numpy as np

from backend.app.core.config import settings
from backend.app.schemas.audio import (
    AudioCorruptedError,
    AudioEmptyError,
    AudioTooShortError,
    UnsupportedAudioFormatError,
)
from backend.ml.preprocessing.audio_loader import (
    assess_signal_quality,
    compute_file_sha256,
    create_segments,
    load_and_resample,
    validate_and_read_metadata,
)
from backend.ml.preprocessing.features import extract_acoustic_features


def test_validate_and_read_metadata_stereo_wav(clean_wav_stereo):
    meta = validate_and_read_metadata(clean_wav_stereo)
    assert meta.filename == clean_wav_stereo.name
    assert meta.format == "wav"
    assert meta.sample_rate == 44100
    assert meta.channels == 2
    assert pytest.approx(meta.duration_sec, 0.1) == 5.0
    assert len(meta.sha256) == 64


def test_validate_and_read_metadata_flac(clean_flac_mono):
    meta = validate_and_read_metadata(clean_flac_mono)
    assert meta.format == "flac"
    assert meta.sample_rate == 48000
    assert meta.channels == 1
    assert pytest.approx(meta.duration_sec, 0.1) == 5.0


def test_empty_audio_raises_error(empty_audio_file):
    with pytest.raises(AudioEmptyError):
        validate_and_read_metadata(empty_audio_file)


def test_corrupted_audio_raises_error(corrupted_audio_file):
    with pytest.raises(AudioCorruptedError):
        validate_and_read_metadata(corrupted_audio_file)


def test_too_short_audio_raises_error(short_audio_wav):
    with pytest.raises(AudioTooShortError):
        validate_and_read_metadata(short_audio_wav)


def test_unsupported_format_raises_error(tmp_path):
    unsupported = tmp_path / "sample.mp4"
    unsupported.write_bytes(b"dummy")
    with pytest.raises(UnsupportedAudioFormatError):
        validate_and_read_metadata(unsupported)


def test_load_and_resample_canonical(clean_wav_stereo):
    audio, sr = load_and_resample(clean_wav_stereo, target_sr=16000)
    assert sr == 16000
    assert audio.ndim == 1  # Downmixed to single channel mono
    assert audio.dtype == np.float32
    assert pytest.approx(len(audio) / sr, 0.1) == 5.0
    assert np.max(np.abs(audio)) <= 1.0


def test_segmentation_5_second_audio(clean_wav_stereo):
    audio, sr = load_and_resample(clean_wav_stereo, target_sr=16000)
    segments = create_segments(audio, sr=sr, segment_duration=4.0, overlap_duration=1.0)
    
    # 5 seconds with 4s window and 1s overlap (3s hop):
    # Segment 0: 0.0s - 4.0s (64,000 samples)
    # Segment 1: 3.0s - 5.0s (trailing remnant 2.0s >= 1.0s min, padded to 4.0s)
    assert len(segments) == 2
    assert segments[0][0].shape == (64000,)
    assert segments[0][1].is_padded is False
    assert segments[1][0].shape == (64000,)
    assert segments[1][1].is_padded is True


def test_segmentation_partial_audio(padded_audio_wav):
    audio, sr = load_and_resample(padded_audio_wav, target_sr=16000)
    segments = create_segments(audio, sr=sr, segment_duration=4.0, overlap_duration=1.0)
    
    # 2.5s is between 1.0s and 4.0s -> single padded 4.0s segment
    assert len(segments) == 1
    assert segments[0][0].shape == (64000,)
    assert segments[0][1].is_padded is True


def test_sqa_clean_audio(clean_flac_mono):
    audio, sr = load_and_resample(clean_flac_mono, target_sr=16000)
    report = assess_signal_quality(audio, sr=sr)
    assert report.is_acceptable is True
    assert report.clipping_ratio < 0.01
    assert len(report.warnings) == 0


def test_sqa_clipped_audio_triggers_inconclusive(clipped_audio_wav):
    audio, sr = load_and_resample(clipped_audio_wav, target_sr=16000)
    report = assess_signal_quality(audio, sr=sr)
    assert report.is_acceptable is False
    assert report.clipping_ratio > settings.MAX_CLIPPING_RATIO
    assert any("clipping" in w.lower() for w in report.warnings)


def test_feature_extraction_dimension(clean_wav_stereo):
    audio, sr = load_and_resample(clean_wav_stereo, target_sr=16000)
    segments = create_segments(audio, sr=sr)
    features = extract_acoustic_features(segments[0][0], sr=sr)
    assert features.shape == (252,)
    assert not np.isnan(features).any()
    assert not np.isinf(features).any()
