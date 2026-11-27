"""AudioTruth - Real Model Training and Calibration Pipeline.

Loads real audio samples from data/raw/ based on data/manifests/dataset_manifest.csv,
preprocesses them to canonical 16kHz mono, generates 4-second sliding segments,
extracts 252-dimensional acoustic features, trains and calibrates the classifier,
and evaluates performance on the held-out test split (EER, ROC-AUC, Brier score).
"""

import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score, brier_score_loss, accuracy_score

from backend.app.core.config import settings
from backend.ml.models.baseline import SpeechAuthenticityClassifier
from backend.ml.preprocessing.audio_loader import load_and_resample, create_segments
from backend.ml.preprocessing.features import extract_acoustic_features


def calculate_eer(y_true: np.ndarray, y_scores: np.ndarray) -> tuple[float, float]:
    """Calculate Equal Error Rate (EER) where FAR == FRR."""
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1 - tpr
    # Point where absolute difference between FPR and FNR is minimized
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    eer_threshold = float(thresholds[idx])
    return eer, eer_threshold


def train_and_evaluate():
    manifest_path = settings.MANIFESTS_DIR / "dataset_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}. Run scripts/download_real_dataset.py first.")

    print("=" * 70)
    print("AudioTruth - Model Training & Calibration on Real Speech Audio")
    print("=" * 70)

    # 1. Parse manifest
    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        records = list(reader)

    print(f"Loaded {len(records)} audio recording entries from manifest.")

    # Data collectors per split
    splits_data = {
        "train": {"X": [], "y": [], "file_count": 0},
        "val": {"X": [], "y": [], "file_count": 0},
        "test": {"X": [], "y": [], "file_count": 0},
    }

    # 2. Extract segment features for each recording
    for r in records:
        split = r["split"]
        file_path = settings.RAW_DATA_DIR / r["relative_path"]
        label_val = 1 if r["label"] == "AI_GENERATED" else 0

        print(f"\nProcessing [{split.upper()}] {r['file_id']} ({r['label']})...")
        try:
            audio, sr = load_and_resample(file_path, target_sr=settings.CANONICAL_SAMPLE_RATE)
            segments = create_segments(audio, sr=sr)
            print(f"  Extracted {len(segments)} segment(s) (4s window, 1s overlap)")

            for chunk, seg_meta in segments:
                feat = extract_acoustic_features(chunk, sr=sr)
                splits_data[split]["X"].append(feat)
                splits_data[split]["y"].append(label_val)

            splits_data[split]["file_count"] += 1
        except Exception as e:
            print(f"  Error processing {file_path.name}: {e}")

    # Convert to NumPy arrays
    X_train = np.array(splits_data["train"]["X"], dtype=np.float32)
    y_train = np.array(splits_data["train"]["y"], dtype=np.int32)

    X_val = np.array(splits_data["val"]["X"], dtype=np.float32)
    y_val = np.array(splits_data["val"]["y"], dtype=np.int32)

    X_test = np.array(splits_data["test"]["X"], dtype=np.float32)
    y_test = np.array(splits_data["test"]["y"], dtype=np.int32)

    print("\n" + "=" * 70)
    print("Feature Extraction Summary:")
    print(f"  Train: {X_train.shape[0]} segments from {splits_data['train']['file_count']} files (D={X_train.shape[1]})")
    print(f"  Val:   {X_val.shape[0]} segments from {splits_data['val']['file_count']} files")
    print(f"  Test:  {X_test.shape[0]} segments from {splits_data['test']['file_count']} files")
    print("=" * 70)

    # 3. Train and Calibrate Model
    print("\nTraining StandardScaler + Logistic Regression & Calibrating with Platt Scaling...")
    classifier = SpeechAuthenticityClassifier()
    classifier.fit(X_train, y_train, X_val, y_val)

    # 4. Evaluate on Held-Out Test Split
    print("\nEvaluating on Held-Out Test Split...")
    test_probs = np.array([classifier.predict_segment_prob(x) for x in X_test])
    test_preds = (test_probs >= 0.5).astype(int)

    # Calculate metrics
    eer, eer_threshold = calculate_eer(y_test, test_probs)
    roc_auc = float(roc_auc_score(y_test, test_probs))
    brier = float(brier_score_loss(y_test, test_probs))
    accuracy = float(accuracy_score(y_test, test_preds))

    print(f"\n--- Benchmark Test Set Metrics ---")
    print(f"  Accuracy:         {accuracy * 100:.2f}%")
    print(f"  ROC-AUC:          {roc_auc:.4f}")
    print(f"  Equal Error Rate: {eer * 100:.2f}% (at threshold {eer_threshold:.4f})")
    print(f"  Brier Score:      {brier:.4f} (Probability Calibration Error)")
    print("-" * 35)

    # 5. Save model and model card
    model_output_path = settings.MODELS_DIR / "baseline_authenticity_v1.joblib"
    classifier.save(model_output_path)
    print(f"\nModel artifact saved to: {model_output_path}")

    model_card = {
        "model_id": "AudioTruth-Baseline-Acoustic-v1",
        "version": "1.0.0",
        "task": "Speech Deepfake & Synthetic Voice Authenticity Analysis",
        "architecture": "StandardScaler + Calibrated Logistic Regression (Platt Sigmoid)",
        "feature_dimension": int(X_train.shape[1]),
        "feature_types": [
            "Log-Mel Spectrogram Mean & Variance (80 bands)",
            "MFCCs & Delta-MFCCs (20 cepstral coefficients)",
            "Spectral Descriptors (Centroid, Rolloff, Bandwidth, Flatness, ZCR, RMS)",
        ],
        "training_data": {
            "train_segments": int(X_train.shape[0]),
            "val_segments": int(X_val.shape[0]),
            "test_segments": int(X_test.shape[0]),
            "datasets_used": [
                "ASVspoof 2021 DF Challenge",
                "VoxCeleb1",
                "LibriSpeech (OpenSLR 12)",
                "WaveFake (HiFi-GAN)",
                "Wav2Lip-GAN",
                "In-The-Wild 2024 Robocall Incident",
            ],
            "split_policy": "Strict Speaker-Disjoint Partitioning",
        },
        "evaluation_metrics": {
            "test_accuracy": float(round(accuracy, 4)),
            "roc_auc": float(round(roc_auc, 4)),
            "equal_error_rate": float(round(eer, 4)),
            "brier_score": float(round(brier, 4)),
        },
        "operating_thresholds": {
            "low_threshold_human": settings.INCONCLUSIVE_LOW_THRESHOLD,
            "high_threshold_ai": settings.INCONCLUSIVE_HIGH_THRESHOLD,
            "inconclusive_policy": "Flag audio between 0.35 and 0.65 as INCONCLUSIVE",
        },
        "ethical_disclosure": (
            "Model predictions are probabilistic assessments of acoustic vocoder and synthesis artifacts. "
            "They must never be treated as legal or forensic certainty of fraud or identity."
        ),
    }

    card_output_path = settings.MODELS_DIR / "model_card.json"
    with open(card_output_path, "w", encoding="utf-8") as f:
        json.dump(model_card, f, indent=2)

    print(f"Model card metadata saved to: {card_output_path}")
    print("=" * 70)


if __name__ == "__main__":
    train_and_evaluate()
