"""AudioTruth - Pytest Fixtures and Audio Generators."""

import io
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf

from backend.app.core.config import settings


@pytest.fixture
def clean_wav_stereo(tmp_path: Path) -> Path:
    """Generate a clean 5-second 44.1 kHz stereo WAV audio file."""
    sr = 44100
    duration = 5.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    # 440 Hz tone on Left, 880 Hz tone on Right
    left = 0.5 * np.sin(2 * np.pi * 440 * t)
    right = 0.5 * np.sin(2 * np.pi * 880 * t)
    audio = np.stack([left, right], axis=1)

    file_path = tmp_path / "clean_stereo_44k.wav"
    sf.write(str(file_path), audio, sr, subtype="PCM_16")
    return file_path


@pytest.fixture
def clean_flac_mono(tmp_path: Path) -> Path:
    """Generate a clean 5-second 48 kHz mono FLAC audio file."""
    sr = 48000
    duration = 5.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    audio = 0.6 * np.sin(2 * np.pi * 300 * t)

    file_path = tmp_path / "clean_mono_48k.flac"
    sf.write(str(file_path), audio, sr, format="FLAC")
    return file_path


@pytest.fixture
def short_audio_wav(tmp_path: Path) -> Path:
    """Generate a 0.5-second audio file (below 1.0s minimum threshold)."""
    sr = 16000
    duration = 0.5
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    audio = 0.5 * np.sin(2 * np.pi * 440 * t)

    file_path = tmp_path / "too_short.wav"
    sf.write(str(file_path), audio, sr)
    return file_path


@pytest.fixture
def padded_audio_wav(tmp_path: Path) -> Path:
    """Generate a 2.5-second audio file (between 1.0s and 4.0s to test padding)."""
    sr = 16000
    duration = 2.5
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    audio = 0.5 * np.sin(2 * np.pi * 440 * t)

    file_path = tmp_path / "partial_duration.wav"
    sf.write(str(file_path), audio, sr)
    return file_path


@pytest.fixture
def empty_audio_file(tmp_path: Path) -> Path:
    """Generate a 0-byte file."""
    file_path = tmp_path / "empty_0bytes.wav"
    file_path.write_bytes(b"")
    return file_path


@pytest.fixture
def corrupted_audio_file(tmp_path: Path) -> Path:
    """Generate a corrupted audio file containing random binary garbage."""
    file_path = tmp_path / "corrupted_garbage.wav"
    file_path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00\xff\xffNOT_REAL_AUDIO_BYTES_RANDOM_GARBAGE")
    return file_path


@pytest.fixture
def clipped_audio_wav(tmp_path: Path) -> Path:
    """Generate severely digitally clipped audio to test the SQA guardrail."""
    sr = 16000
    duration = 4.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    # High-gain sine wave clamped to [-1.0, 1.0] causing >50% clipping
    audio = np.clip(5.0 * np.sin(2 * np.pi * 440 * t), -1.0, 1.0)

    file_path = tmp_path / "severely_clipped.wav"
    sf.write(str(file_path), audio, sr)
    return file_path


@pytest.fixture
def real_speech_sample() -> Path:
    """Return path to a verified real speech recording in data/raw/real/."""
    path = settings.RAW_DATA_DIR / "real" / "real_voxceleb_04374.wav"
    if not path.exists():
        # Fallback to any real file
        candidates = list((settings.RAW_DATA_DIR / "real").glob("*.wav"))
        if candidates:
            return candidates[0]
    return path
