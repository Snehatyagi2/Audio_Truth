"""Signal Quality Assessment (SQA) guardrails for AudioTruth."""

import numpy as np

from backend.app.schemas.analysis import SignalQualityReport
from backend.ml.preprocessing.loader import CanonicalAudio


def assess_signal_quality(
    audio: CanonicalAudio,
    min_duration_sec: float = 1.0,
    max_duration_sec: float = 600.0,
    max_clipping_ratio: float = 0.01,
    max_silence_ratio: float = 0.70,
    min_snr_db: float = 10.0,
) -> SignalQualityReport:
    """
    Evaluate whether an audio recording meets minimum forensic signal quality.

    Recordings failing any threshold trigger an INCONCLUSIVE verdict.
    """
    samples = audio.samples
    sr = audio.sample_rate
    duration = audio.duration_sec
    failure_reasons: list[str] = []

    if duration < min_duration_sec:
        failure_reasons.append(
            f"Duration {duration:.2f}s is below minimum {min_duration_sec:.2f}s."
        )
    if duration > max_duration_sec:
        failure_reasons.append(
            f"Duration {duration:.2f}s exceeds maximum {max_duration_sec:.2f}s."
        )

    clipping_ratio = float(
        max(audio.pre_clamp_clipping_ratio, float(np.mean(np.abs(samples) >= 0.999)))
    )
    if clipping_ratio > max_clipping_ratio:
        failure_reasons.append(
            f"Clipping ratio {clipping_ratio:.2%} exceeds limit {max_clipping_ratio:.2%}."
        )

    # Frame-based RMS energy for silence & SNR estimation (25 ms window, 10 ms hop)
    frame_len = max(1, int(0.025 * sr))
    hop_len = max(1, int(0.010 * sr))

    if len(samples) < frame_len:
        frame_rms = np.array([float(np.sqrt(np.mean(samples**2) + 1e-12))], dtype=np.float32)
    else:
        num_frames = 1 + (len(samples) - frame_len) // hop_len
        frames = np.lib.stride_tricks.as_strided(
            samples,
            shape=(num_frames, frame_len),
            strides=(samples.strides[0] * hop_len, samples.strides[0]),
        )
        frame_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12).astype(np.float32)

    # Silence threshold at -46 dBFS (~0.005 RMS)
    silence_threshold = 0.005
    silence_ratio = float(np.mean(frame_rms < silence_threshold))
    if silence_ratio > max_silence_ratio:
        failure_reasons.append(
            f"Silence ratio {silence_ratio:.2%} exceeds limit {max_silence_ratio:.2%}."
        )

    # SNR estimation: compare 90th percentile speech energy vs 10th percentile noise floor
    speech_rms = float(np.percentile(frame_rms, 90))
    noise_rms = float(np.percentile(frame_rms, 10))
    if speech_rms <= 1e-5:
        estimated_snr_db = 0.0
    elif noise_rms <= 1e-6:
        estimated_snr_db = 60.0
    else:
        estimated_snr_db = float(np.clip(20.0 * np.log10(speech_rms / noise_rms), 0.0, 60.0))

    if estimated_snr_db < min_snr_db:
        failure_reasons.append(
            f"Estimated SNR {estimated_snr_db:.1f} dB is below minimum {min_snr_db:.1f} dB."
        )

    return SignalQualityReport(
        passed=len(failure_reasons) == 0,
        duration_sec=round(duration, 4),
        sample_rate_original=audio.original_sample_rate,
        channels_original=audio.original_channels,
        clipping_ratio=round(clipping_ratio, 6),
        silence_ratio=round(silence_ratio, 4),
        estimated_snr_db=round(estimated_snr_db, 2),
        failure_reasons=failure_reasons,
    )
