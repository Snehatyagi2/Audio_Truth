"""AudioTruth - Core Audio Ingestion, Normalization, Quality Assessment, and Segmentation."""

import hashlib
from pathlib import Path
from typing import Optional, Union

import librosa
import numpy as np
import soundfile as sf

from backend.app.core.config import settings
from backend.app.schemas.audio import (
    AudioCorruptedError,
    AudioEmptyError,
    AudioMetadata,
    AudioSegment,
    AudioTooShortError,
    SignalQualityReport,
    UnsupportedAudioFormatError,
)


def compute_file_sha256(file_path: Union[Path, str]) -> str:
    """Compute cryptographic SHA-256 hash of a file without reading the whole file into memory at once."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(65536), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def validate_and_read_metadata(file_path: Union[Path, str]) -> AudioMetadata:
    """
    Inspect container integrity, validate audio parameters, and extract metadata.
    Raises domain exceptions if the file is empty, corrupted, too short, or unsupported.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file does not exist: {path}")

    file_size = path.stat().st_size
    if file_size == 0:
        raise AudioEmptyError(f"Audio file is empty (0 bytes): {path.name}")

    ext = path.suffix.lower().lstrip(".")
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise UnsupportedAudioFormatError(
            f"Unsupported format '.{ext}'. Supported formats: {', '.join(sorted(settings.ALLOWED_EXTENSIONS))}"
        )

    # Compute SHA-256 for immutability and provenance tracking
    sha256 = compute_file_sha256(path)

    # Validate header and inspect metadata with soundfile
    try:
        info = sf.info(str(path))
    except Exception as e:
        # Fallback probe with librosa in case of exotic headers
        try:
            duration = librosa.get_duration(path=str(path))
            sr = librosa.get_samplerate(str(path))
            if duration <= 0:
                raise AudioEmptyError(f"Audio contains 0 seconds of decoded signal: {path.name}")
            return AudioMetadata(
                filename=path.name,
                format=ext,
                duration_sec=float(round(duration, 3)),
                sample_rate=int(sr),
                channels=1,
                file_size_bytes=file_size,
                sha256=sha256,
            )
        except Exception:
            raise AudioCorruptedError(f"Audio file header is corrupted or unreadable: {path.name} (Error: {e})")

    duration = float(info.duration)
    if duration <= 0 or info.frames == 0:
        raise AudioEmptyError(f"Audio contains 0 frames of decoded signal: {path.name}")

    if duration < settings.MIN_AUDIO_DURATION_SEC:
        raise AudioTooShortError(
            f"Audio duration ({duration:.2f}s) is shorter than minimum required threshold ({settings.MIN_AUDIO_DURATION_SEC}s)"
        )

    return AudioMetadata(
        filename=path.name,
        format=ext,
        duration_sec=float(round(duration, 3)),
        sample_rate=int(info.samplerate),
        channels=int(info.channels),
        file_size_bytes=file_size,
        sha256=sha256,
    )


def load_and_resample(
    file_path: Union[Path, str],
    target_sr: int = settings.CANONICAL_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """
    Loads raw audio from disk, downmixes to single-channel mono,
    resamples to canonical target_sr (16 kHz), and normalizes to float32 [-1.0, 1.0].
    Preserves original file untouched.
    """
    path = Path(file_path)

    # Attempt fast reading with soundfile first
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        # Downmix multi-channel to mono (mean across channels)
        if data.shape[1] > 1:
            audio_mono = np.mean(data, axis=1)
        else:
            audio_mono = data[:, 0]
    except Exception:
        # Librosa fallback (handles certain variable bitrate MP3s cleanly)
        try:
            audio_mono, sr = librosa.load(str(path), sr=None, mono=True)
        except Exception as e:
            raise AudioCorruptedError(f"Failed to decode audio signal: {path.name} ({e})")

    if audio_mono.size == 0 or np.all(audio_mono == 0):
        raise AudioEmptyError(f"Audio decoded to pure empty or zero signal: {path.name}")

    # Resample to canonical 16,000 Hz if needed
    if sr != target_sr:
        audio_mono = librosa.resample(
            y=audio_mono,
            orig_sr=sr,
            target_sr=target_sr,
            res_type="soxr_hq" if "soxr_hq" in librosa.core.resample.__doc__ or True else "kaiser_fast",
        )
        sr = target_sr

    # Ensure float32 dtype
    audio_mono = np.asarray(audio_mono, dtype=np.float32)

    # Peak normalization to prevent clipping overflow while preserving dynamic range
    peak = np.max(np.abs(audio_mono))
    if peak > 1.0:
        audio_mono = audio_mono / peak

    return audio_mono, sr


def assess_signal_quality(
    audio: np.ndarray,
    sr: int = settings.CANONICAL_SAMPLE_RATE,
) -> SignalQualityReport:
    """
    Signal Quality Assessment (SQA) gatekeeper.
    Detects digital clipping, excessive silence, and approximates Signal-to-Noise Ratio (SNR).
    """
    if audio.size == 0:
        return SignalQualityReport(
            clipping_ratio=0.0,
            silence_ratio=1.0,
            estimated_snr_db=0.0,
            is_acceptable=False,
            warnings=["Audio signal is completely empty."],
        )

    # 1. Clipping detection (|sample| >= 0.999)
    clipped_count = np.count_nonzero(np.abs(audio) >= 0.999)
    clipping_ratio = float(clipped_count / audio.size)

    # 2. Silence detection via RMS energy frame threshold
    frame_length = int(sr * 0.05)  # 50 ms frames
    hop_length = int(sr * 0.025)   # 25 ms hop
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    silence_threshold = 0.01  # -40 dB relative to normalized peak
    silent_frames = np.count_nonzero(rms < silence_threshold)
    silence_ratio = float(silent_frames / rms.size) if rms.size > 0 else 1.0

    # 3. Estimated SNR approximation
    signal_power = float(np.mean(audio**2))
    sorted_rms = np.sort(rms)
    p10 = float(np.percentile(sorted_rms, 10)) if sorted_rms.size > 0 else 1e-5
    p90 = float(np.percentile(sorted_rms, 90)) if sorted_rms.size > 0 else 1e-5

    if p10 < 1e-4:
        # Clear separation between quiet background and active sound
        noise_power = max(1e-10, p10**2)
        snr_db = float(10.0 * np.log10(max(1e-9, signal_power) / noise_power))
    elif p90 / max(1e-6, p10) < 1.8 and signal_power > 0.01:
        # Uniformly loud clean signal (e.g. steady vocalization or clean continuous tone)
        snr_db = 35.0
    else:
        noise_power = max(1e-10, p10**2)
        snr_db = float(10.0 * np.log10(max(1e-9, signal_power) / noise_power))

    snr_db = max(-20.0, min(60.0, snr_db))

    # Evaluate guardrail criteria
    warnings = []
    if clipping_ratio > settings.MAX_CLIPPING_RATIO:
        warnings.append(
            f"Severe digital clipping detected ({clipping_ratio*100:.1f}% > {settings.MAX_CLIPPING_RATIO*100:.1f}%). May induce vocoder false positives."
        )
    if silence_ratio > settings.MAX_SILENCE_RATIO:
        warnings.append(
            f"Excessive silence detected ({silence_ratio*100:.1f}% > {settings.MAX_SILENCE_RATIO*100:.1f}%). Insufficient vocal tract content."
        )
    if snr_db < settings.MIN_ESTIMATED_SNR_DB:
        warnings.append(
            f"Low estimated SNR ({snr_db:.1f} dB < {settings.MIN_ESTIMATED_SNR_DB} dB). Background noise impairs authentic formant detection."
        )

    is_acceptable = len(warnings) == 0

    return SignalQualityReport(
        clipping_ratio=float(round(clipping_ratio, 4)),
        silence_ratio=float(round(silence_ratio, 4)),
        estimated_snr_db=float(round(snr_db, 2)),
        is_acceptable=is_acceptable,
        warnings=warnings,
    )


def create_segments(
    audio: np.ndarray,
    sr: int = settings.CANONICAL_SAMPLE_RATE,
    segment_duration: float = settings.SEGMENT_DURATION_SEC,
    overlap_duration: float = settings.SEGMENT_OVERLAP_SEC,
) -> list[tuple[np.ndarray, AudioSegment]]:
    """
    Splits canonical audio into 4-second segments with 1-second overlap.
    Window = 4.0s (64,000 samples @ 16kHz).
    Hop    = 3.0s (48,000 samples @ 16kHz).
    Zero-pads clips or trailing remnants that meet minimum speech threshold (>= 1.0s).
    """
    total_samples = len(audio)
    window_samples = int(segment_duration * sr)      # 64,000
    hop_samples = int((segment_duration - overlap_duration) * sr)  # 48,000
    min_samples = int(settings.MIN_AUDIO_DURATION_SEC * sr)        # 16,000

    if total_samples < min_samples:
        raise AudioTooShortError(
            f"Audio has {total_samples} samples ({total_samples/sr:.2f}s), shorter than {settings.MIN_AUDIO_DURATION_SEC}s minimum"
        )

    segments = []
    # If shorter than 4 seconds, pad to 4 seconds
    if total_samples <= window_samples:
        padded = np.zeros(window_samples, dtype=np.float32)
        padded[:total_samples] = audio
        segment_meta = AudioSegment(
            segment_index=0,
            start_sec=0.0,
            end_sec=float(round(total_samples / sr, 3)),
            start_sample=0,
            end_sample=total_samples,
            is_padded=total_samples < window_samples,
        )
        segments.append((padded, segment_meta))
        return segments

    # Sliding window for audio >= 4.0 seconds
    start_sample = 0
    seg_idx = 0

    while start_sample < total_samples:
        end_sample = start_sample + window_samples
        if end_sample <= total_samples:
            chunk = audio[start_sample:end_sample]
            meta = AudioSegment(
                segment_index=seg_idx,
                start_sec=float(round(start_sample / sr, 3)),
                end_sec=float(round(end_sample / sr, 3)),
                start_sample=start_sample,
                end_sample=end_sample,
                is_padded=False,
            )
            segments.append((chunk, meta))
            seg_idx += 1
            start_sample += hop_samples
        else:
            # Trailing remnant: if >= min_samples (1.0s), pad to window size
            remnant_len = total_samples - start_sample
            if remnant_len >= min_samples:
                padded = np.zeros(window_samples, dtype=np.float32)
                padded[:remnant_len] = audio[start_sample:total_samples]
                meta = AudioSegment(
                    segment_index=seg_idx,
                    start_sec=float(round(start_sample / sr, 3)),
                    end_sec=float(round(total_samples / sr, 3)),
                    start_sample=start_sample,
                    end_sample=total_samples,
                    is_padded=True,
                )
                segments.append((padded, meta))
            break

    return segments


def save_canonical_audio(
    audio: np.ndarray,
    output_path: Union[Path, str],
    sr: int = settings.CANONICAL_SAMPLE_RATE,
) -> Path:
    """Save normalized 16kHz mono audio array as standard 16-bit PCM or 32-bit float WAV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, samplerate=sr, subtype="PCM_16")
    return path
