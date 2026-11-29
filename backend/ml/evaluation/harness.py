"""AudioTruth - Unified Evaluation & Benchmarking Harness.

Usage:
  python -m backend.ml.evaluation.harness --config configs/eval_harness.yaml
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import yaml

from backend.app.core.config import settings
from backend.ml.evaluation.leakage_probe import ShortcutLeakageProbe
from backend.ml.evaluation.metrics import compute_all_metrics
from backend.ml.models.baseline import SpeechAuthenticityClassifier
from backend.ml.models.forensic_ensemble import ForensicAuthenticityEnsemble
from backend.ml.preprocessing.audio_loader import (
    assess_signal_quality,
    create_segments,
    load_and_resample,
    validate_and_read_metadata,
)
from backend.app.schemas.audio import AudioMetadata


def parse_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    records = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(row)
    return records


def evaluate_model_on_benchmark(
    model: Any,
    records: List[Dict[str, Any]],
    base_dir: Path,
    is_ensemble: bool = False,
) -> List[Dict[str, Any]]:
    """
    Evaluates model predictions per file across the benchmark.
    Returns per-sample predictions.
    """
    results = []

    for r in records:
        rel_path = r["relative_path"]
        file_path = base_dir / "data" / rel_path
        if not file_path.exists():
            file_path = base_dir / rel_path
        if not file_path.exists():
            continue

        label_binary = 1 if r["label"] == "AI_GENERATED" else 0

        try:
            # 1. Load audio
            audio, sr = load_and_resample(file_path, target_sr=settings.CANONICAL_SAMPLE_RATE)
            segments = create_segments(audio, sr=sr)
            quality = assess_signal_quality(audio, sr=sr)
            meta = validate_and_read_metadata(file_path)

            # 2. Predict
            if is_ensemble:
                res = model.analyze_audio_forensics(
                    raw_audio_path=file_path,
                    canonical_audio=audio,
                    segments=segments,
                    quality_report=quality,
                    metadata=meta,
                )
                prob = float(res.synthetic_probability)
                verdict = res.verdict.value
                conf = float(res.confidence_score)
            else:
                res = model.analyze_audio(
                    segments=segments,
                    quality_report=quality,
                    metadata=meta,
                )
                prob = float(res.synthetic_probability)
                verdict = res.verdict.value
                conf = float(res.confidence_score)

            results.append({
                "file_id": r["file_id"],
                "file_path": str(file_path),
                "true_label": r["label"],
                "y_true": label_binary,
                "y_prob": prob,
                "verdict": verdict,
                "confidence": conf,
                "language": r.get("language", "unknown"),
                "channel": r.get("channel", "clean_studio"),
                "bg_music": r.get("bg_music", "no"),
                "generator": r.get("generator", "unknown"),
                "snr_db": float(r.get("snr_db", 25.0)),
                "duration_sec": float(r.get("duration_sec", 5.0)),
            })
        except Exception as e:
            print(f"Error evaluating {file_path.name}: {e}")

    return results


def run_breakdown_eval(predictions: List[Dict[str, Any]], dimension: str) -> Dict[str, Any]:
    """
    Computes fine-grained metrics broken down by a specific metadata dimension.
    """
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for p in predictions:
        val = p.get(dimension, "unknown")
        if val not in groups:
            groups[val] = []
        groups[val].append(p)

    breakdown_results = {}
    for grp_name, items in groups.items():
        y_true = np.array([x["y_true"] for x in items], dtype=np.int32)
        y_probs = np.array([x["y_prob"] for x in items], dtype=np.float64)
        metrics = compute_all_metrics(y_true, y_probs)
        metrics["sample_count"] = len(items)
        metrics["pos_count"] = int(np.sum(y_true))
        metrics["neg_count"] = int(len(y_true) - np.sum(y_true))
        breakdown_results[grp_name] = metrics

    return breakdown_results


def run_evaluation_harness(config_path: Path):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base_dir = Path(__file__).resolve().parent.parent.parent.parent
    manifest_path = base_dir / cfg["manifest_path"]
    results_dir = base_dir / cfg.get("results_dir", "results")
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("AUDIOTRUTH - HONEST EVALUATION HARNESS (PHASE 1)")
    print(f"Config: {config_path}")
    print(f"Manifest: {manifest_path}")
    print(f"Seed: {cfg.get('seed', 42)}")
    print("=" * 75)

    # 1. Parse Manifest
    records = parse_manifest(manifest_path)
    print(f"\n[Dataset] Loaded {len(records)} held-out evaluation recordings.")

    # 2. Run Non-Speech Shortcut & Leakage Probe
    print("\n" + "-" * 75)
    print("STAGE 1: SHORTCUT & LEAKAGE PROBE EVALUATION")
    print("-" * 75)
    file_paths = []
    labels = []
    for r in records:
        fp = base_dir / "data" / r["relative_path"]
        if not fp.exists():
            fp = base_dir / r["relative_path"]
        if fp.exists():
            file_paths.append(fp)
            labels.append(1 if r["label"] == "AI_GENERATED" else 0)

    probe = ShortcutLeakageProbe(random_state=cfg.get("seed", 42))
    probe_results = probe.evaluate_dataset(file_paths, labels, cv_folds=cfg["leakage_probe"]["cv_folds"])

    print(f"Probe Status:        {probe_results['status']}")
    print(f"Probe AUC:           {probe_results['probe_auc']:.4f} (Max threshold: {probe_results['threshold']:.2f})")
    print(f"Probe Accuracy:      {probe_results['probe_accuracy']:.4f}")
    print(f"Result Interpretation: {probe_results['interpretation']}")

    probe_report_path = results_dir / "leakage_probe_report.json"
    with open(probe_report_path, "w", encoding="utf-8") as f:
        json.dump(probe_results, f, indent=2)

    # 3. Load Models
    print("\n" + "-" * 75)
    print("STAGE 2: EVALUATING BASELINE ARCHITECTURES ON HELD-OUT DATA")
    print("-" * 75)

    baseline_path = base_dir / "models" / "baseline_authenticity_v1.joblib"
    baseline_model = SpeechAuthenticityClassifier(model_path=baseline_path if baseline_path.exists() else None)
    ensemble_model = ForensicAuthenticityEnsemble(base_classifier=baseline_model)

    print("Evaluating Architecture A: Baseline Acoustic Classifier (v1)...")
    base_preds = evaluate_model_on_benchmark(baseline_model, records, base_dir, is_ensemble=False)

    print("Evaluating Architecture B: Multi-Signal Forensic Ensemble (v1)...")
    ens_preds = evaluate_model_on_benchmark(ensemble_model, records, base_dir, is_ensemble=True)

    # 4. Compute Overall Metrics
    base_y_true = np.array([x["y_true"] for x in base_preds], dtype=np.int32)
    base_y_probs = np.array([x["y_prob"] for x in base_preds], dtype=np.float64)
    base_metrics = compute_all_metrics(base_y_true, base_y_probs)

    ens_y_true = np.array([x["y_true"] for x in ens_preds], dtype=np.int32)
    ens_y_probs = np.array([x["y_prob"] for x in ens_preds], dtype=np.float64)
    ens_metrics = compute_all_metrics(ens_y_true, ens_y_probs)

    print("\n" + "=" * 75)
    print("OVERALL HELD-OUT PERFORMANCE (BASELINE NUMBERS TO BEAT)")
    print("=" * 75)
    print(f"{'Metric':<25} | {'Baseline (Linear v1)':<20} | {'Forensic Ensemble (v1)':<20}")
    print("-" * 75)
    print(f"{'Samples Evaluated':<25} | {base_metrics['sample_count']:<20} | {ens_metrics['sample_count']:<20}")
    print(f"{'Equal Error Rate (EER)':<25} | {base_metrics['eer']*100:>6.2f}%              | {ens_metrics['eer']*100:>6.2f}%")
    print(f"{'ROC-AUC':<25} | {base_metrics['roc_auc']:>6.4f}              | {ens_metrics['roc_auc']:>6.4f}")
    print(f"{'minDCF (P_tgt=0.05)':<25} | {base_metrics['min_dcf']:>6.4f}              | {ens_metrics['min_dcf']:>6.4f}")
    print(f"{'Accuracy (Fixed 0.50)':<25} | {base_metrics['accuracy_at_fixed']*100:>6.2f}%              | {ens_metrics['accuracy_at_fixed']*100:>6.2f}%")
    print(f"{'Expected Calib Error (ECE)':<25} | {base_metrics['ece']:>6.4f}              | {ens_metrics['ece']:>6.4f}")
    print(f"{'Brier Score':<25} | {base_metrics['brier_score']:>6.4f}              | {ens_metrics['brier_score']:>6.4f}")
    print("=" * 75)

    # 5. Compute Breakdowns
    print("\n" + "-" * 75)
    print("STAGE 3: FINE-GRAINED BREAKDOWNS (FORENSIC ENSEMBLE)")
    print("-" * 75)

    breakdowns = {}
    for dim in ["language", "channel", "bg_music", "generator"]:
        b_res = run_breakdown_eval(ens_preds, dim)
        breakdowns[dim] = b_res
        print(f"\nBreakdown by: [{dim.upper()}]")
        print(f"{'Category':<22} | {'N':<4} | {'EER':<8} | {'AUC':<8} | {'minDCF':<8} | {'Acc':<8}")
        print("-" * 65)
        for cat, m in b_res.items():
            print(f"{cat:<22} | {m['sample_count']:<4} | {m['eer']*100:>5.1f}% | {m['roc_auc']:>6.3f} | {m['min_dcf']:>6.3f} | {m['accuracy_at_fixed']*100:>5.1f}%")

    # 6. Save Artifacts to results/
    overall_report = {
        "benchmark_manifest": str(manifest_path),
        "total_samples": len(records),
        "leakage_probe": probe_results,
        "models": {
            "AudioTruth-Baseline-Acoustic-v1": base_metrics,
            "AudioTruth-Forensic-Ensemble-v1": ens_metrics,
        },
        "breakdowns": breakdowns,
    }

    out_json = results_dir / "baseline_evaluation_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(overall_report, f, indent=2)
    print(f"\nComplete evaluation report written to: {out_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AudioTruth Evaluation Harness")
    parser.add_argument("--config", type=str, default="configs/eval_harness.yaml")
    args = parser.parse_args()
    run_evaluation_harness(Path(args.config))
