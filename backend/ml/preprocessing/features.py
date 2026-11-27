"""AudioTruth - Acoustic Feature Extraction for Speech Authenticity Analysis."""

import numpy as np
import librosa

from backend.app.core.config import settings


def extract_acoustic_features(
    audio_segment: np.ndarray,
    sr: int = settings.CANONICAL_SAMPLE_RATE,
    n_mels: int = 80,
    n_mfcc: int = 20,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> np.ndarray:
    """
    Extract a comprehensive 1D acoustic feature vector capturing vocoder artifacts,
    phase irregularities, and spectral harmonic distributions.

    Output features (length = 252):
      - 80 Mel bands mean energy
      - 80 Mel bands std dev (energy variance across time)
      - 20 MFCCs mean
      - 20 MFCCs std dev
      - 20 Delta-MFCCs mean (dynamic velocity)
      - 20 Delta-MFCCs std dev
      - 2 Spectral Centroid (mean, std)
      - 2 Spectral Rolloff at 85% energy (mean, std)
      - 2 Spectral Bandwidth (mean, std)
      - 2 Spectral Flatness (mean, std) - critical for vocoder noise detection
      - 2 Zero-Crossing Rate (mean, std)
      - 2 RMS Energy (mean, std)
    """
    if audio_segment.size == 0 or np.all(audio_segment == 0):
        # Return zeros vector if segment is completely empty
        return np.zeros(252, dtype=np.float32)

    # 1. Log-Mel Spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=audio_segment,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)
    log_mel_mean = np.mean(log_mel, axis=1)  # 80
    log_mel_std = np.std(log_mel, axis=1)    # 80

    # 2. MFCCs and Delta-MFCCs
    mfccs = librosa.feature.mfcc(S=log_mel, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfccs, axis=1)       # 20
    mfcc_std = np.std(mfccs, axis=1)         # 20
    
    delta_mfcc = librosa.feature.delta(mfccs)
    delta_mean = np.mean(delta_mfcc, axis=1) # 20
    delta_std = np.std(delta_mfcc, axis=1)   # 20

    # 3. Spectral Descriptors
    spec_centroid = librosa.feature.spectral_centroid(y=audio_segment, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    spec_rolloff = librosa.feature.spectral_rolloff(y=audio_segment, sr=sr, n_fft=n_fft, hop_length=hop_length, roll_percent=0.85)[0]
    spec_bandwidth = librosa.feature.spectral_bandwidth(y=audio_segment, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    spec_flatness = librosa.feature.spectral_flatness(y=audio_segment, n_fft=n_fft, hop_length=hop_length)[0]
    zcr = librosa.feature.zero_crossing_rate(y=audio_segment, frame_length=n_fft, hop_length=hop_length)[0]
    rms = librosa.feature.rms(y=audio_segment, frame_length=n_fft, hop_length=hop_length)[0]

    spectral_stats = np.array([
        np.mean(spec_centroid), np.std(spec_centroid),
        np.mean(spec_rolloff), np.std(spec_rolloff),
        np.mean(spec_bandwidth), np.std(spec_bandwidth),
        np.mean(spec_flatness), np.std(spec_flatness),
        np.mean(zcr), np.std(zcr),
        np.mean(rms), np.std(rms),
    ], dtype=np.float32)

    # Concatenate all features into single 1D vector
    feature_vector = np.concatenate([
        log_mel_mean,
        log_mel_std,
        mfcc_mean,
        mfcc_std,
        delta_mean,
        delta_std,
        spectral_stats,
    ]).astype(np.float32)

    # Replace any potential NaNs or Infs with 0.0
    feature_vector = np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)

    return feature_vector
