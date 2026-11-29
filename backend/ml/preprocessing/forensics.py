"""AudioTruth - Forensic Audio Analysis: Spectral Cliff, Micro-Jitter/Shimmer, and Prosody."""

from pathlib import Path
from typing import Optional, Union
import librosa
import numpy as np
import soundfile as sf


def detect_spectral_cliff(file_path: Union[Path, str]) -> dict:
    """
    Detects artificial high-frequency 'brick-wall' cutoff artifacts.
    Modern neural TTS models (ElevenLabs, Edge-TTS, OpenAI Voice, etc.) internally generate
    audio at 22.05 kHz or 24 kHz (or use neural codecs with steep 15-16 kHz cutoffs),
    then upsample to 44.1 kHz or 48 kHz when exporting.

    A real studio recording on a 44.1k/48k mic has natural room air and breath harmonics
    extending all the way up to the Nyquist frequency (22-24 kHz).
    A sudden, steep 35+ dB drop in energy before the Nyquist ceiling is a definitive
    synthetic upsampling signature.
    """
    path = Path(file_path)
    try:
        # Load audio at original native sampling rate (do not resample)
        y, orig_sr = librosa.load(str(path), sr=None, mono=True)
    except Exception:
        return {
            "has_brickwall_cutoff": False,
            "cutoff_frequency_hz": None,
            "cliff_severity": 0.0,
            "original_sr": 16000,
        }

    # Only applicable if container sample rate is > 32 kHz
    if orig_sr < 32000 or len(y) < orig_sr:
        return {
            "has_brickwall_cutoff": False,
            "cutoff_frequency_hz": None,
            "cliff_severity": 0.0,
            "original_sr": int(orig_sr),
        }

    # Compute high-resolution magnitude spectrum
    n_fft = 2048
    hop_length = 512
    D = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=orig_sr, n_fft=n_fft)
    mean_spec = np.mean(D, axis=1)

    # Reference peak energy in vocal speech range (300 Hz - 4000 Hz)
    speech_band = (freqs >= 300) & (freqs <= 4000)
    ref_energy = np.mean(mean_spec[speech_band]) if np.any(speech_band) else 1e-6

    # Convert to dB relative to vocal band
    spec_db = 20 * np.log10(np.maximum(mean_spec, 1e-10) / max(ref_energy, 1e-9))

    # Examine upper third of the spectrum (between 12 kHz and Nyquist)
    upper_band = freqs >= 12000
    if not np.any(upper_band):
        return {
            "has_brickwall_cutoff": False,
            "cutoff_frequency_hz": None,
            "cliff_severity": 0.0,
            "original_sr": int(orig_sr),
        }

    # Check container format to differentiate lossy codec compression from neural TTS upsampling
    ext = path.suffix.lower().lstrip(".")
    is_lossy_codec = ext in ["mp3", "aac", "ogg", "m4a", "opus"]

    # Look for sharp slope / cliff where energy drops below -45 dB
    nyquist = orig_sr / 2.0
    cutoff_threshold_db = -45.0
    active_indices = np.where(spec_db > cutoff_threshold_db)[0]

    if len(active_indices) > 0:
        max_active_freq = float(freqs[active_indices[-1]])
    else:
        max_active_freq = 0.0

    freq_gap = nyquist - max_active_freq

    # In lossy codecs (MP3/AAC), encoders (e.g. LAME) standardly apply a 15.0 - 17.2 kHz low-pass filter
    # to save bit budget. That is standard compression behavior, NOT generative neural vocoder upsampling.
    is_standard_codec_filter = is_lossy_codec and (14800 <= max_active_freq <= 17200)

    # A cutoff indicates generative neural upsampling if:
    # 1. Lossless container (WAV, FLAC) with cutoff < 17.5 kHz and freq_gap > 4500
    # 2. OR lossy file with cutoff < 13.5 kHz (Nyquist of 22k/24k models, far below normal 16k MP3 filters)
    is_upsampling_cliff = (orig_sr >= 44100) and (
        (not is_lossy_codec and max_active_freq < 17500 and freq_gap > 4500)
        or (is_lossy_codec and max_active_freq < 13500 and freq_gap > 8000)
    )

    severity = float(np.clip(freq_gap / 8000.0, 0.0, 1.0)) if is_upsampling_cliff else 0.0

    return {
        "has_brickwall_cutoff": bool(is_upsampling_cliff),
        "is_codec_filter": bool(is_standard_codec_filter),
        "cutoff_frequency_hz": float(round(max_active_freq, 1)) if (is_upsampling_cliff or is_standard_codec_filter) else None,
        "cliff_severity": float(round(severity, 3)),
        "original_sr": int(orig_sr),
    }


def extract_glottal_jitter_shimmer(
    audio: np.ndarray,
    sr: int = 16000,
) -> dict:
    """
    Computes vocal fold micro-perturbation metrics:
    - Jitter: Cycle-to-cycle fundamental frequency variation (human: 0.5% - 2.0%).
      AI models often have unnaturally low jitter (< 0.4%) or erratic step jumps.
    - Shimmer: Cycle-to-cycle peak amplitude variation (human: 2.0% - 5.0%).
    - Harmonics-to-Noise Ratio (HNR): Purity of vocal fold resonance vs vocoder noise.
    """
    # Analyze up to 20 seconds for sub-second execution speed while capturing thousands of pitch cycles
    max_samples = int(sr * 20.0)
    sig = audio[:max_samples] if len(audio) > max_samples else audio

    if len(sig) < int(sr * 0.5):
        return {"jitter_pct": 1.0, "shimmer_pct": 3.0, "hnr_db": 15.0, "is_abnormal": False}

    # Fast pitch tracking using Yin with hop_length=320 (20ms)
    fmin, fmax = 65, 400
    f0 = librosa.yin(sig, fmin=fmin, fmax=fmax, sr=sr, frame_length=1024, hop_length=320)
    valid_mask = ~np.isnan(f0) & (f0 > fmin) & (f0 < fmax)
    valid_indices = np.where(valid_mask)[0]
    valid_f0 = f0[valid_mask]

    if len(valid_f0) < 10 or len(valid_indices) < 10:
        return {"jitter_pct": 1.0, "shimmer_pct": 3.0, "hnr_db": 15.0, "is_abnormal": False}

    # 1. Local Jitter (Relative Average Perturbation)
    # Strictly evaluate on contiguous voiced frames (where frames are consecutive in time)
    contiguous_voiced = np.diff(valid_indices) == 1
    mean_f0 = float(np.mean(valid_f0))

    if np.sum(contiguous_voiced) > 8:
        raw_f0_diffs = np.abs(np.diff(valid_f0)[contiguous_voiced])
        # Filter out octave jumps / pitch tracking errors (> 40% jump)
        smooth_mask = (raw_f0_diffs / max(mean_f0, 1.0)) < 0.40
        if np.sum(smooth_mask) > 5:
            jitter = float(np.mean(raw_f0_diffs[smooth_mask]) / max(mean_f0, 1.0)) * 100.0
        else:
            jitter = 1.0
    else:
        jitter = 1.0

    # 2. Local Shimmer (RMS amplitude variation between consecutive pitch frames)
    rms = librosa.feature.rms(y=sig, frame_length=1024, hop_length=320)[0]
    valid_rms = rms[: len(valid_mask)][valid_mask]
    mean_rms = float(np.mean(valid_rms)) if len(valid_rms) > 0 else 1e-4

    if np.sum(contiguous_voiced) > 8 and len(valid_rms) > 1:
        raw_rms_diffs = np.abs(np.diff(valid_rms)[contiguous_voiced])
        shimmer = float(np.mean(raw_rms_diffs) / max(mean_rms, 1e-6)) * 100.0
    else:
        shimmer = 3.0

    # 3. Harmonics to Noise approximation via fast FFT-based autocorrelation
    n_fft = 1 << (len(sig) * 2 - 1).bit_length()
    fx = np.fft.rfft(sig, n=n_fft)
    autocorr = np.fft.irfft(fx * np.conj(fx))[: len(sig)]
    peak_harmonics = float(np.max(autocorr[int(sr/fmax):int(sr/fmin)])) if len(autocorr) > int(sr/fmin) else 1e-4
    noise_est = max(1e-9, float(autocorr[0] - peak_harmonics))
    hnr_db = float(10.0 * np.log10(max(1e-9, peak_harmonics) / noise_est))
    hnr_db = max(-10.0, min(40.0, hnr_db))

    # Abnormal criteria:
    # Human physiological jitter: 0.4% - 2.8%
    # Extremely low jitter (< 0.35%) -> rigid neural synthesizers without organic vocal fold dynamics
    # Excessive phase perturbation jitter (> 4.5%) -> neural vocoder phase artifacts
    # Abnormally low shimmer (< 1.2%) -> lack of lung subglottic pressure dynamics
    is_abnormal = (jitter < 0.35) or (jitter > 4.5) or (shimmer < 1.2)

    return {
        "jitter_pct": float(round(jitter, 3)),
        "shimmer_pct": float(round(shimmer, 3)),
        "hnr_db": float(round(hnr_db, 2)),
        "is_abnormal": bool(is_abnormal),
    }


def extract_prosody_and_pronunciation_metrics(
    audio: np.ndarray,
    sr: int = 16000,
) -> dict:
    """
    Detects phonetic and prosodic anomalies common in AI voices:
    - Unnatural vowel elongation / duration rigidity.
    - Misplaced lexical stress / robotic energy plateaus.
    - Formant transition acceleration (unnatural vocal tract articulator movement).
    """
    max_samples = int(sr * 20.0)
    sig = audio[:max_samples] if len(audio) > max_samples else audio

    frame_length = 512
    hop_length = 200  # ~12.5 ms steps

    # Energy dynamics (syllable envelope)
    rms = librosa.feature.rms(y=sig, frame_length=frame_length, hop_length=hop_length)[0]
    
    # Peak-to-trough cadence (rhythm regularity)
    if rms.size > 20:
        peaks = librosa.util.peak_pick(rms, pre_max=5, post_max=5, pre_avg=5, post_avg=5, delta=0.01, wait=10)
        if len(peaks) > 2:
            inter_syllable_intervals = np.diff(peaks) * (hop_length / sr)
            pvi = float(np.mean(np.abs(np.diff(inter_syllable_intervals)))) if len(inter_syllable_intervals) > 1 else 0.1
        else:
            pvi = 0.1
        energy_std = float(np.std(rms) / (np.mean(rms) + 1e-6))
    else:
        pvi = 0.1
        energy_std = 0.5

    # Pitch glide velocity (evaluated strictly on contiguous voiced frames to avoid bridging word pauses)
    f0 = librosa.yin(sig, fmin=70, fmax=400, sr=sr, frame_length=1024, hop_length=hop_length)
    valid_mask = ~np.isnan(f0) & (f0 > 70) & (f0 < 400)
    valid_indices = np.where(valid_mask)[0]
    valid_f0 = f0[valid_mask]

    if len(valid_f0) > 8 and len(valid_indices) > 8:
        contiguous_voiced = np.diff(valid_indices) == 1
        if np.sum(contiguous_voiced) > 5:
            contig_diffs = np.abs(np.diff(valid_f0)[contiguous_voiced])
            mean_f0 = float(np.mean(valid_f0))
            smooth_diffs = contig_diffs[contig_diffs < 0.40 * max(mean_f0, 1.0)]
            pitch_acceleration = float(np.std(smooth_diffs)) if len(smooth_diffs) > 4 else 10.0
        else:
            pitch_acceleration = 10.0
    else:
        pitch_acceleration = 10.0

    anomaly_score = 0.0
    if pvi < 0.035:
        anomaly_score += 0.4
    if energy_std < 0.35:
        anomaly_score += 0.35
    if pitch_acceleration > 50.0:
        anomaly_score += 0.30

    anomaly_score = float(np.clip(anomaly_score, 0.0, 1.0))

    return {
        "prosodic_pvi": float(round(pvi, 4)),
        "energy_dynamics_ratio": float(round(energy_std, 3)),
        "pitch_acceleration": float(round(pitch_acceleration, 2)),
        "pronunciation_anomaly_score": float(round(anomaly_score, 3)),
    }


def extract_bicoherence_metric(
    audio: np.ndarray,
    sr: int = 16000,
    n_fft: int = 512,
    hop_length: int = 128,
) -> dict:
    """
    Higher-Order Spectral (HOS) Bispectral Phase Coupling Analysis.
    Reference: AlBadawy et al., 'Detecting AI-Synthesized Speech Using Bispectral Analysis' (IEEE).

    Natural human phonation generates non-linear quadratic phase coupling between vocal fold
    excitation and supraglottic vocal tract resonances.
    Neural vocoders (HiFi-GAN, WaveGrad, ElevenLabs, VITS) synthesize waveforms via frame-wise
    independent filters or transposed convolutions, resulting in phase decoupling and significantly
    depressed bicoherence across harmonic frequency pairs.
    """
    max_samples = int(sr * 12.0)
    sig = audio[:max_samples] if len(audio) > max_samples else audio

    if len(sig) < n_fft * 4:
        return {"bicoherence_score": 0.020, "is_decoupled": False}

    # Extract overlapping frames
    frames = librosa.util.frame(sig, frame_length=n_fft, hop_length=hop_length)
    window = np.hanning(n_fft)[:, None]
    X = np.fft.rfft(frames * window, axis=0)  # Shape: (n_bins, n_frames)

    # Focus on primary vocal formant band (100 Hz to 3500 Hz)
    max_bin = min(X.shape[0] - 1, int(3500 / (sr / n_fft)))
    step = 4
    bins = list(range(2, max_bin, step))

    num_sum = 0.0
    count = 0

    for i in range(len(bins)):
        f1 = bins[i]
        for j in range(i, len(bins)):
            f2 = bins[j]
            f3 = f1 + f2
            if f3 < X.shape[0]:
                prod = X[f1, :] * X[f2, :]
                conj3 = np.conj(X[f3, :])
                bispec = np.mean(prod * conj3)
                p12 = np.mean(np.abs(prod) ** 2)
                p3 = np.mean(np.abs(X[f3, :]) ** 2)

                denom = p12 * p3
                if denom > 1e-12:
                    bicoh = (np.abs(bispec) ** 2) / denom
                    num_sum += bicoh
                    count += 1

    mean_bicoh = float(num_sum / max(1, count))
    # Synthetic vocoder phase decoupling threshold: bicoherence < 0.008
    is_decoupled = bool(mean_bicoh < 0.008)

    return {
        "bicoherence_score": float(round(mean_bicoh, 4)),
        "is_decoupled": is_decoupled,
    }


def extract_spectral_decay_slope(
    audio: np.ndarray,
    sr: int = 16000,
    n_fft: int = 1024,
) -> dict:
    """
    Evaluates physical lip radiation and vocal tract spectral decay.
    Reference: Frank & Schonherr, 'WaveFake: A Data Set to Facilitate Audio Deepfake Detection' (NeurIPS).

    In living human speech, acoustic radiation from the lips imposes a +6 dB/octave boost
    on the -12 dB/octave glottal source, resulting in a net spectral roll-off between
    -5.0 dB/octave and -7.5 dB/octave in voiced sounds.
    Neural vocoders consistently violate this physical acoustic decay:
    - HiFi-GAN / MelGAN often exhibit flat plateaus (> -3.5 dB/octave) from deconvolution leakage.
    - Cascaded neural filters frequently show excessive unnatural suppression (< -10.5 dB/octave).
    """
    max_samples = int(sr * 15.0)
    sig = audio[:max_samples] if len(audio) > max_samples else audio

    if len(sig) < n_fft:
        return {"spectral_slope_db_per_octave": -6.0, "is_abnormal_slope": False}

    D = np.abs(librosa.stft(sig, n_fft=n_fft))
    mean_mag = np.mean(D, axis=1)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # Analyze vocal range from 500 Hz to 7500 Hz on logarithmic octave scale
    valid = (freqs >= 500) & (freqs <= 7500)
    if np.sum(valid) < 5:
        return {"spectral_slope_db_per_octave": -6.0, "is_abnormal_slope": False}

    log_freqs = np.log2(freqs[valid])
    db_mag = 20 * np.log10(np.maximum(mean_mag[valid], 1e-8))

    p = np.polyfit(log_freqs, db_mag, 1)
    slope = float(p[0])

    # Human range: -5.0 to -7.5 dB/octave.
    # Abnormal if slope > -3.5 (too flat / vocoder high-freq boost) or slope < -10.5 (excessive unnatural cutoff)
    is_abnormal = bool(slope > -3.5 or slope < -10.5)

    return {
        "spectral_slope_db_per_octave": float(round(slope, 2)),
        "is_abnormal_slope": is_abnormal,
    }


def extract_lfcc_ripple_ratio(
    audio: np.ndarray,
    sr: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_filters: int = 32,
    n_lfcc: int = 20,
) -> dict:
    """
    Linear-Frequency Cepstral Analysis (LFCC).
    Reference: Todisco et al., ASVspoof Benchmark Standards.

    Unlike Mel filterbanks (which compress high frequencies), linear filterbanks treat all
    frequency bands uniformly, exposing the periodic deconvolution ripples and checkerboard
    artifacts generated by transposed convolutions in neural vocoders.
    """
    from scipy.fftpack import dct

    max_samples = int(sr * 15.0)
    sig = audio[:max_samples] if len(audio) > max_samples else audio

    if len(sig) < n_fft:
        return {"lfcc_ripple_ratio": 0.035, "has_vocoder_ripple": False}

    D = np.abs(librosa.stft(sig, n_fft=n_fft, hop_length=hop_length)) ** 2
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)

    # Construct linear filterbank
    f_pts = np.linspace(0, sr / 2, n_filters + 2)
    fb = np.zeros((n_filters, len(freqs)))
    for m in range(1, n_filters + 1):
        f_m_minus = f_pts[m - 1]
        f_m = f_pts[m]
        f_m_plus = f_pts[m + 1]
        left = (freqs - f_m_minus) / (f_m - f_m_minus)
        right = (f_m_plus - freqs) / (f_m_plus - f_m)
        fb[m - 1] = np.maximum(0, np.minimum(left, right))

    spec_filtered = np.dot(fb, D)
    spec_log = np.log(np.maximum(spec_filtered, 1e-10))
    lfcc = dct(spec_log, type=2, axis=0, norm="ortho")[:n_lfcc]

    low_q_var = float(np.var(lfcc[1:6]))
    high_q_var = float(np.var(lfcc[12:]))
    ripple_ratio = float(high_q_var / (low_q_var + 1e-6))

    # Neural vocoder checkerboard threshold: ripple ratio < 0.028 or > 0.12
    has_vocoder_ripple = bool(ripple_ratio < 0.028 or ripple_ratio > 0.12)

    return {
        "lfcc_ripple_ratio": float(round(ripple_ratio, 4)),
        "has_vocoder_ripple": has_vocoder_ripple,
    }
