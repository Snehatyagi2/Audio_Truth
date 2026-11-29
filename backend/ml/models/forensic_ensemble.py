"""AudioTruth - Multi-Signal Forensic Authenticity Ensemble.

Combines:
  1. 252-dim acoustic spectral & vocoder classifier.
  2. High-Frequency Spectral Cliff / Brick-Wall Cutoff Detector (upsampling fingerprint).
  3. Glottal Micro-Jitter and Micro-Shimmer Biometric Consistency Verifier.
  4. Phonetic & Prosodic Anomaly Engine (cadence, lexical stress, pitch acceleration).
"""

from pathlib import Path
from typing import Optional, Union
import numpy as np

from backend.app.core.config import settings
from backend.app.schemas.audio import (
    AnalysisResult,
    AudioMetadata,
    AuthenticityVerdict,
    ForensicReport,
    SegmentPrediction,
    SignalQualityReport,
)
from backend.ml.models.baseline import SpeechAuthenticityClassifier
from backend.ml.preprocessing.features import extract_acoustic_features
from backend.ml.preprocessing.forensics import (
    detect_spectral_cliff,
    extract_bicoherence_metric,
    extract_glottal_jitter_shimmer,
    extract_lfcc_ripple_ratio,
    extract_prosody_and_pronunciation_metrics,
    extract_spectral_decay_slope,
)


class ForensicAuthenticityEnsemble:
    """
    Multi-stage forensic ensemble that evaluates speech authenticity across
    both spectral machine learning features and physical acoustic anomalies.
    """

    def __init__(
        self,
        base_classifier: Optional[SpeechAuthenticityClassifier] = None,
        model_path: Optional[Union[Path, str]] = None,
        low_threshold: float = settings.INCONCLUSIVE_LOW_THRESHOLD,
        high_threshold: float = settings.INCONCLUSIVE_HIGH_THRESHOLD,
    ):
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        if base_classifier:
            self.base_classifier = base_classifier
        elif model_path and Path(model_path).exists():
            self.base_classifier = SpeechAuthenticityClassifier(model_path=model_path)
        else:
            default_model = settings.MODELS_DIR / "baseline_authenticity_v1.joblib"
            if default_model.exists():
                self.base_classifier = SpeechAuthenticityClassifier(model_path=default_model)
            else:
                self.base_classifier = None

    def analyze_audio_forensics(
        self,
        raw_audio_path: Path,
        canonical_audio: np.ndarray,
        segments: list[tuple[np.ndarray, any]],
        quality_report: SignalQualityReport,
        metadata: AudioMetadata,
    ) -> AnalysisResult:
        """
        Runs comprehensive multi-signal analysis.
        """
        # If signal quality is completely unusable, return early inconclusive
        if not quality_report.is_acceptable:
            reasons = "; ".join(quality_report.warnings)
            return AnalysisResult(
                audio_metadata=metadata,
                signal_quality=quality_report,
                forensics=ForensicReport(),
                verdict=AuthenticityVerdict.INCONCLUSIVE,
                confidence_score=0.0,
                synthetic_probability=0.5,
                is_conclusive=False,
                verdict_rationale=f"Audio signal quality failed authenticity criteria: {reasons}. Analysis inconclusive.",
                segment_predictions=[],
                model_version="AudioTruth-Forensic-Ensemble-v1",
            )

        # 1. Forensic Artifact Extraction
        # A. Spectral Cliff (detects neural TTS upsampling)
        cliff_data = detect_spectral_cliff(raw_audio_path)
        
        # B. Glottal Jitter & Shimmer (detects artificial vocal fold synthesis)
        glottal_data = extract_glottal_jitter_shimmer(canonical_audio, sr=settings.CANONICAL_SAMPLE_RATE)
        
        # C. Prosody & Pronunciation Rhythm
        prosody_data = extract_prosody_and_pronunciation_metrics(canonical_audio, sr=settings.CANONICAL_SAMPLE_RATE)

        # D. Higher-Order Spectral Bispectrum (phase coupling, AlBadawy et al., IEEE)
        bicoh_data = extract_bicoherence_metric(canonical_audio, sr=settings.CANONICAL_SAMPLE_RATE)

        # E. Physical Lip-Radiation Spectral Decay Slope (Frank & Schonherr, NeurIPS)
        slope_data = extract_spectral_decay_slope(canonical_audio, sr=settings.CANONICAL_SAMPLE_RATE)

        # F. Linear-Frequency Cepstral Analysis (ASVspoof benchmark)
        lfcc_data = extract_lfcc_ripple_ratio(canonical_audio, sr=settings.CANONICAL_SAMPLE_RATE)

        # Compile forensic artifacts
        detected_artifacts = []
        forensic_ai_score = 0.0

        if cliff_data["has_brickwall_cutoff"]:
            cutoff_freq = cliff_data["cutoff_frequency_hz"]
            detected_artifacts.append(
                f"Artificial frequency brick-wall cutoff at {cutoff_freq:.0f} Hz (typical of neural TTS upsampling from {metadata.sample_rate} Hz container)."
            )
            forensic_ai_score += 0.50 * cliff_data["cliff_severity"]

        if glottal_data["is_abnormal"]:
            jitter_val = glottal_data["jitter_pct"]
            shimmer_val = glottal_data["shimmer_pct"]
            if jitter_val < 0.4:
                detected_artifacts.append(
                    f"Abnormally low glottal pitch jitter ({jitter_val:.2f}% < 0.5% natural baseline). Rigid neural synthesizer oscillator."
                )
                forensic_ai_score += 0.25
            elif jitter_val > 6.0:
                detected_artifacts.append(
                    f"Erratic pitch perturbation ({jitter_val:.2f}%). Typical of neural vocoder phase reconstruction noise."
                )
                forensic_ai_score += 0.25

            if shimmer_val < 1.5:
                detected_artifacts.append(
                    f"Atypical cycle amplitude uniformity (shimmer {shimmer_val:.2f}%). Lacks human lung subglottic pressure dynamics."
                )
                forensic_ai_score += 0.15

        if bicoh_data["is_decoupled"]:
            bicoh_val = bicoh_data["bicoherence_score"]
            detected_artifacts.append(
                f"Higher-order phase decoupling (bicoherence {bicoh_val:.4f} < 0.008). Artificial harmonic independence (AlBadawy et al., IEEE)."
            )
            forensic_ai_score += 0.30

        if slope_data["is_abnormal_slope"]:
            slope_val = slope_data["spectral_slope_db_per_octave"]
            if slope_val > -3.5:
                detected_artifacts.append(
                    f"Unnatural high-frequency spectral plateau ({slope_val:.1f} dB/octave > -3.5 baseline). Vocoder deconvolution energy leakage (NeurIPS)."
                )
                forensic_ai_score += 0.25
            elif slope_val < -10.5:
                detected_artifacts.append(
                    f"Excessive high-frequency spectral roll-off ({slope_val:.1f} dB/octave < -10.5 baseline). Artificial low-pass filter suppression."
                )
                forensic_ai_score += 0.20

        if lfcc_data["has_vocoder_ripple"]:
            ripple_val = lfcc_data["lfcc_ripple_ratio"]
            detected_artifacts.append(
                f"Linear-frequency cepstral ripple detected (ratio {ripple_val:.4f}). Characteristic of neural vocoder transposed-convolution strides."
            )
            forensic_ai_score += 0.15

        if prosody_data["pronunciation_anomaly_score"] > 0.2:
            score = prosody_data["pronunciation_anomaly_score"]
            detected_artifacts.append(
                f"Phonetic & prosodic cadence irregularities detected (anomaly score {score:.2f}). Robotic inflection or unnatural phoneme duration."
            )
            forensic_ai_score += 0.20 * score

        forensic_ai_score = float(np.clip(forensic_ai_score, 0.0, 1.0))

        # 2. Segment-Level Acoustic Inference
        segment_predictions = []
        acoustic_probs = []

        has_synthetic_cutoff = cliff_data.get("has_brickwall_cutoff", False)
        has_vocoder_glottal = glottal_data.get("is_abnormal", False)
        has_phase_anomaly = bicoh_data.get("is_decoupled", False) or slope_data.get("is_abnormal_slope", False)

        for audio_chunk, seg_meta in segments:
            if self.base_classifier and self.base_classifier.pipeline:
                feat = extract_acoustic_features(audio_chunk)
                prob_fake = self.base_classifier.predict_segment_prob(feat)
            else:
                prob_fake = 0.5
            
            # Blend segment probability with multi-signal forensic indicators
            if has_synthetic_cutoff or (has_vocoder_glottal and has_phase_anomaly):
                seg_combined_prob = float(np.clip(0.20 * prob_fake + 0.80 * max(prob_fake, 0.85), 0.0, 1.0))
            elif has_vocoder_glottal or has_phase_anomaly:
                seg_combined_prob = float(np.clip(0.30 * prob_fake + 0.70 * max(prob_fake, 0.78), 0.0, 1.0))
            else:
                seg_combined_prob = prob_fake

            seg_verdict, seg_conf = self.evaluate_verdict(seg_combined_prob)
            acoustic_probs.append(seg_combined_prob)
            segment_predictions.append(
                SegmentPrediction(
                    segment_index=seg_meta.segment_index,
                    start_sec=seg_meta.start_sec,
                    end_sec=seg_meta.end_sec,
                    synthetic_probability=float(round(seg_combined_prob, 4)),
                    verdict=seg_verdict,
                    confidence=float(round(seg_conf, 4)),
                )
            )

        mean_acoustic_prob = float(np.mean(acoustic_probs)) if acoustic_probs else 0.5

        # 3. Research-Grounded Multi-Signal Ensemble Synthesis
        # If multiple physical anomalies converge, signal is decisively AI:
        physical_anomaly_count = sum([
            has_synthetic_cutoff,
            has_vocoder_glottal,
            bicoh_data["is_decoupled"],
            slope_data["is_abnormal_slope"],
            lfcc_data["has_vocoder_ripple"],
        ])

        if physical_anomaly_count >= 2:
            final_prob = float(np.clip(0.15 * mean_acoustic_prob + 0.85 * max(0.85, forensic_ai_score), 0.0, 0.98))
        elif has_synthetic_cutoff:
            final_prob = float(np.clip(0.20 * mean_acoustic_prob + 0.80 * max(0.80, forensic_ai_score), 0.0, 0.95))
        elif physical_anomaly_count == 1:
            final_prob = float(np.clip(0.35 * mean_acoustic_prob + 0.65 * max(0.72, forensic_ai_score), 0.0, 0.92))
        elif prosody_data["pronunciation_anomaly_score"] > 0.4:
            final_prob = float(np.clip(0.55 * mean_acoustic_prob + 0.45 * forensic_ai_score, 0.0, 1.0))
        else:
            # All physical features are completely organic
            # If mean acoustic ML is low, confirm human with higher confidence
            if mean_acoustic_prob < 0.35:
                final_prob = float(np.clip(mean_acoustic_prob * 0.85, 0.05, 0.35))
            else:
                final_prob = mean_acoustic_prob

        final_verdict, confidence = self.evaluate_verdict(final_prob)
        is_conclusive = final_verdict != AuthenticityVerdict.INCONCLUSIVE

        # Build Explainable Rationale grounded in peer-reviewed forensic standards
        if final_verdict == AuthenticityVerdict.AI_GENERATED:
            reasons_summary = " " + " ".join(detected_artifacts[:2]) if detected_artifacts else ""
            rationale = (
                f"Synthetic voice detected with {final_prob*100:.1f}% AI probability ({confidence*100:.1f}% confidence)."
                f"{reasons_summary}"
            )
        elif final_verdict == AuthenticityVerdict.HUMAN_RECORDED:
            slope_val = slope_data['spectral_slope_db_per_octave']
            bicoh_val = bicoh_data['bicoherence_score']
            rationale = (
                f"Authentic human vocal tract confirmed ({confidence*100:.1f}% confidence). "
                f"Natural glottal jitter ({glottal_data['jitter_pct']:.2f}%), organic lip radiation decay "
                f"({slope_val:.1f} dB/octave), and coherent bispectral phase coupling ({bicoh_val:.4f})."
            )
        else:
            rationale = (
                f"Acoustic and forensic signals fall within the uncertainty margin ({final_prob*100:.1f}% AI probability). "
                f"Audio exhibits mixed or ambiguous characteristics."
            )

        forensic_report = ForensicReport(
            spectral_cliff_detected=cliff_data["has_brickwall_cutoff"],
            cutoff_freq_hz=cliff_data["cutoff_frequency_hz"],
            jitter_pct=glottal_data["jitter_pct"],
            shimmer_pct=glottal_data["shimmer_pct"],
            hnr_db=glottal_data["hnr_db"],
            pronunciation_anomaly_score=prosody_data["pronunciation_anomaly_score"],
            bicoherence_score=bicoh_data["bicoherence_score"],
            spectral_slope_db_per_octave=slope_data["spectral_slope_db_per_octave"],
            lfcc_ripple_score=lfcc_data["lfcc_ripple_ratio"],
            detected_artifacts=detected_artifacts,
        )

        return AnalysisResult(
            audio_metadata=metadata,
            signal_quality=quality_report,
            forensics=forensic_report,
            verdict=final_verdict,
            confidence_score=float(round(confidence, 4)),
            synthetic_probability=float(round(final_prob, 4)),
            is_conclusive=is_conclusive,
            verdict_rationale=rationale,
            segment_predictions=segment_predictions,
            model_version="AudioTruth-Forensic-Ensemble-v1",
        )

    def evaluate_verdict(self, synthetic_prob: float) -> tuple[AuthenticityVerdict, float]:
        if synthetic_prob >= self.high_threshold:
            verdict = AuthenticityVerdict.AI_GENERATED
            confidence = float((synthetic_prob - 0.5) * 2.0)
        elif synthetic_prob <= self.low_threshold:
            verdict = AuthenticityVerdict.HUMAN_RECORDED
            confidence = float((0.5 - synthetic_prob) * 2.0)
        else:
            verdict = AuthenticityVerdict.INCONCLUSIVE
            confidence = float(1.0 - (2.0 * abs(synthetic_prob - 0.5)))
        return verdict, float(np.clip(confidence, 0.0, 1.0))
