"""AudioTruth - Baseline Acoustic Speech Authenticity Classifier with Platt Calibration."""

import json
from pathlib import Path
from typing import Optional, Union

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from backend.app.core.config import settings
from backend.app.schemas.audio import (
    AnalysisResult,
    AudioMetadata,
    AuthenticityVerdict,
    SegmentPrediction,
    SignalQualityReport,
)
from backend.ml.preprocessing.features import extract_acoustic_features


class PlattCalibrator:
    """
    Platt Scaling probability calibrator.
    Learns a logistic sigmoid mapping a * z + b on held-out validation logits
    to convert raw decision distances into well-calibrated posterior probabilities.
    """

    def __init__(self):
        self.calibrator = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
        self.is_fitted = False

    def fit(self, logits: np.ndarray, y: np.ndarray):
        X = logits.reshape(-1, 1)
        # Ensure at least 2 classes present in calibration targets
        if len(np.unique(y)) > 1:
            self.calibrator.fit(X, y)
            self.is_fitted = True
        else:
            self.is_fitted = False
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            # Fallback to standard sigmoid if only single class was in calibration set
            return 1.0 / (1.0 + np.exp(-logits))
        X = logits.reshape(-1, 1)
        return self.calibrator.predict_proba(X)[:, 1]


class SpeechAuthenticityClassifier:
    """
    Calibrated classifier detecting synthetic vocoder artifacts, pitch anomalies,
    and unnatural spectral distributions in speech audio.
    Enforces a strict INCONCLUSIVE margin to prevent false certainty.
    """

    def __init__(
        self,
        model_path: Optional[Union[Path, str]] = None,
        low_threshold: float = settings.INCONCLUSIVE_LOW_THRESHOLD,
        high_threshold: float = settings.INCONCLUSIVE_HIGH_THRESHOLD,
    ):
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.pipeline: Optional[Pipeline] = None
        self.calibrator: Optional[PlattCalibrator] = None
        self.model_metadata: dict = {}
        if model_path:
            self.load(model_path)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
        """
        Fits StandardScaler + Logistic Regression on train split,
        then calibrates probabilities on validation split via Platt Scaling.
        """
        # Base feature pipeline
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            )),
        ])
        self.pipeline.fit(X_train, y_train)

        # Calibrate logits using validation split
        val_logits = self.pipeline.decision_function(X_val)
        self.calibrator = PlattCalibrator()
        self.calibrator.fit(val_logits, y_val)
        return self

    def predict_segment_prob(self, feature_vector: np.ndarray) -> float:
        """Predict calibrated probability of synthetic speech for a single segment (252-dim)."""
        if self.pipeline is None:
            raise RuntimeError("Model has not been trained or loaded yet.")
        if feature_vector.ndim == 1:
            feature_vector = feature_vector.reshape(1, -1)
        
        raw_logit = self.pipeline.decision_function(feature_vector)
        if self.calibrator is not None:
            prob_fake = float(self.calibrator.predict_proba(raw_logit)[0])
        else:
            prob_fake = float(1.0 / (1.0 + np.exp(-raw_logit[0])))
        return float(np.clip(prob_fake, 0.0, 1.0))

    def evaluate_verdict(self, synthetic_prob: float) -> tuple[AuthenticityVerdict, float]:
        """
        Map calibrated probability to verdict with confidence score:
          - p <= low_threshold (0.35) -> HUMAN_RECORDED
          - p >= high_threshold (0.65) -> AI_GENERATED
          - low_threshold < p < high_threshold -> INCONCLUSIVE
        """
        if synthetic_prob >= self.high_threshold:
            verdict = AuthenticityVerdict.AI_GENERATED
            confidence = float((synthetic_prob - 0.5) * 2.0)
        elif synthetic_prob <= self.low_threshold:
            verdict = AuthenticityVerdict.HUMAN_RECORDED
            confidence = float((0.5 - synthetic_prob) * 2.0)
        else:
            verdict = AuthenticityVerdict.INCONCLUSIVE
            # Confidence approaches 0.0 near the 0.5 boundary
            confidence = float(1.0 - (2.0 * abs(synthetic_prob - 0.5)))

        return verdict, float(np.clip(confidence, 0.0, 1.0))

    def analyze_audio(
        self,
        segments: list[tuple[np.ndarray, any]],
        quality_report: SignalQualityReport,
        metadata: AudioMetadata,
    ) -> AnalysisResult:
        """
        Run end-to-end multi-segment analysis, apply SQA guardrail,
        aggregate probabilities, and assemble complete AnalysisResult.
        """
        segment_predictions = []
        segment_probs = []

        # If audio quality failed guardrail upfront, output INCONCLUSIVE immediately
        if not quality_report.is_acceptable:
            reasons = "; ".join(quality_report.warnings)
            return AnalysisResult(
                audio_metadata=metadata,
                signal_quality=quality_report,
                verdict=AuthenticityVerdict.INCONCLUSIVE,
                confidence_score=0.0,
                synthetic_probability=0.5,
                is_conclusive=False,
                verdict_rationale=f"Audio signal quality failed authenticity criteria: {reasons}. Analysis inconclusive.",
                segment_predictions=[],
                model_version=self.model_metadata.get("version", "AudioTruth-Baseline-v1"),
            )

        for audio_chunk, seg_meta in segments:
            features = extract_acoustic_features(audio_chunk)
            prob_fake = self.predict_segment_prob(features)
            seg_verdict, seg_conf = self.evaluate_verdict(prob_fake)

            segment_probs.append(prob_fake)
            segment_predictions.append(
                SegmentPrediction(
                    segment_index=seg_meta.segment_index,
                    start_sec=seg_meta.start_sec,
                    end_sec=seg_meta.end_sec,
                    synthetic_probability=float(round(prob_fake, 4)),
                    verdict=seg_verdict,
                    confidence=float(round(seg_conf, 4)),
                )
            )

        # Aggregate segment probabilities (mean)
        agg_prob = float(np.mean(segment_probs)) if segment_probs else 0.5
        overall_verdict, overall_confidence = self.evaluate_verdict(agg_prob)
        is_conclusive = overall_verdict != AuthenticityVerdict.INCONCLUSIVE

        if overall_verdict == AuthenticityVerdict.AI_GENERATED:
            rationale = (
                f"Synthetic vocoder artifacts detected across {len(segment_predictions)} segment(s). "
                f"Estimated probability of AI generation: {agg_prob*100:.1f}% with confidence {overall_confidence*100:.1f}%."
            )
        elif overall_verdict == AuthenticityVerdict.HUMAN_RECORDED:
            rationale = (
                f"Acoustic dynamics and formant characteristics consistent with human vocal tract speech. "
                f"Estimated probability of AI generation: {agg_prob*100:.1f}% with confidence {overall_confidence*100:.1f}%."
            )
        else:
            rationale = (
                f"Acoustic features fall within the uncertainty boundary (probability {agg_prob*100:.1f}% between "
                f"{self.low_threshold*100:.0f}% and {self.high_threshold*100:.0f}%). Model cannot conclusively confirm authenticity."
            )

        return AnalysisResult(
            audio_metadata=metadata,
            signal_quality=quality_report,
            verdict=overall_verdict,
            confidence_score=float(round(overall_confidence, 4)),
            synthetic_probability=float(round(agg_prob, 4)),
            is_conclusive=is_conclusive,
            verdict_rationale=rationale,
            segment_predictions=segment_predictions,
            model_version=self.model_metadata.get("version", "AudioTruth-Baseline-v1"),
        )

    def save(self, output_path: Union[Path, str]):
        """Serialize model pipeline and calibrator to disk."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "calibrator": self.calibrator}, str(path))

    def load(self, model_path: Union[Path, str]):
        """Load serialized model pipeline and calibrator from disk."""
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        data = joblib.load(str(path))
        if isinstance(data, dict):
            self.pipeline = data.get("pipeline")
            self.calibrator = data.get("calibrator")
        else:
            self.pipeline = data
            self.calibrator = None
        # Look for model_card.json alongside model
        card_path = path.parent / "model_card.json"
        if card_path.exists():
            with open(card_path, "r", encoding="utf-8") as f:
                self.model_metadata = json.load(f)
