"""Audio loading, container decoding, and canonical 16 kHz mono float32 conversion."""

from dataclasses import dataclass
import io
from pathlib import Path
import shutil
import subprocess
import tempfile

import librosa
import numpy as np
import soundfile as sf

from backend.app.core.exceptions import CorruptedAudioError


CANONICAL_SAMPLE_RATE = 16000


@dataclass(frozen=True)
class CanonicalAudio:
    """Canonical 16 kHz mono float32 audio representation."""

    samples: np.ndarray
    sample_rate: int
    duration_sec: float
    original_sample_rate: int
    original_channels: int
    pre_clamp_clipping_ratio: float


def _to_canonical(
    data: np.ndarray,
    orig_sr: int,
    target_sr: int = CANONICAL_SAMPLE_RATE,
) -> CanonicalAudio:
    """Convert raw decoded numpy array to canonical 16 kHz mono float32."""
    if data.size == 0:
        raise CorruptedAudioError("Decoded audio contains zero samples.")

    if data.ndim == 1:
        orig_channels = 1
        mono = data.astype(np.float32, copy=False)
    elif data.ndim == 2:
        orig_channels = data.shape[1]
        mono = np.mean(data, axis=1, dtype=np.float32)
    else:
        raise CorruptedAudioError(f"Unsupported audio channel layout: ndim={data.ndim}.")

    if not np.all(np.isfinite(mono)):
        raise CorruptedAudioError("Audio contains NaN or infinite sample values.")

    # Measure clipping before clamping to [-1.0, 1.0]
    pre_clamp_clipping = float(np.mean(np.abs(mono) >= 0.999))
    mono = np.clip(mono, -1.0, 1.0).astype(np.float32, copy=False)

    if orig_sr != target_sr:
        mono = librosa.resample(
            mono,
            orig_sr=orig_sr,
            target_sr=target_sr,
            res_type="soxr_hq",
        ).astype(np.float32, copy=False)
        mono = np.clip(mono, -1.0, 1.0).astype(np.float32, copy=False)

    duration_sec = float(len(mono) / target_sr)
    return CanonicalAudio(
        samples=mono,
        sample_rate=target_sr,
        duration_sec=duration_sec,
        original_sample_rate=int(orig_sr),
        original_channels=int(orig_channels),
        pre_clamp_clipping_ratio=pre_clamp_clipping,
    )


def _decode_with_ffmpeg(raw_bytes: bytes, suffix: str = ".bin") -> tuple[np.ndarray, int]:
    """Fallback decoder using ffmpeg to convert compressed containers to WAV in memory."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise CorruptedAudioError("FFmpeg is required to decode this audio format but was not found.")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp_in:
        tmp_in.write(raw_bytes)
        tmp_in.flush()
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-v",
                "error",
                "-i",
                tmp_in.name,
                "-f",
                "wav",
                "-acodec",
                "pcm_f32le",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            err_msg = proc.stderr.decode("utf-8", errors="ignore").strip()
            raise CorruptedAudioError(f"FFmpeg failed to decode audio: {err_msg or 'unknown error'}")

        data, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=False)
        return np.asarray(data, dtype=np.float32), int(sr)


def load_audio_from_bytes(
    raw_bytes: bytes,
    filename: str | None = None,
    target_sr: int = CANONICAL_SAMPLE_RATE,
) -> CanonicalAudio:
    """Decode audio from raw bytes into canonical 16 kHz mono float32."""
    if not raw_bytes:
        raise CorruptedAudioError("Uploaded audio file is empty.")

    try:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        return _to_canonical(np.asarray(data, dtype=np.float32), int(sr), target_sr=target_sr)
    except CorruptedAudioError:
        raise
    except Exception:
        suffix = Path(filename).suffix.lower() if filename else ".bin"
        if not suffix:
            suffix = ".bin"
        try:
            data, sr = _decode_with_ffmpeg(raw_bytes, suffix=suffix)
            return _to_canonical(data, sr, target_sr=target_sr)
        except CorruptedAudioError:
            raise
        except Exception as exc:
            raise CorruptedAudioError(f"Unable to decode audio file: {exc}") from exc


def load_audio_from_path(
    path: Path,
    target_sr: int = CANONICAL_SAMPLE_RATE,
) -> CanonicalAudio:
    """Load audio from disk in read-only mode into canonical 16 kHz mono float32."""
    if not path.exists() or not path.is_file():
        raise CorruptedAudioError(f"Audio file not found: {path}")
    return load_audio_from_bytes(path.read_bytes(), filename=path.name, target_sr=target_sr)
