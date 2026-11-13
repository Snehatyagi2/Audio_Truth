# AudioTruth - Project Specification

## 1. Executive Summary & Objective

**AudioTruth** is an audio authenticity analysis platform designed to determine whether a given audio recording is **human-recorded**, **AI-generated (deepfake/voice-cloned)**, **manipulated**, or **inconclusive**.

The first public release focuses exclusively on **speech authenticity analysis**. Music and environmental audio detection are planned for future phases and must not be implemented as weak placeholders in early releases.

### Core Philosophy
- **Probabilistic, Not Absolute**: The platform never presents a model prediction as absolute proof. Outputs are calibrated probabilistic estimations accompanied by signal quality metrics, feature-level signals, and confidence intervals.
- **First-Class Inconclusive Verdict**: Recordings with high background noise, extreme digital clipping, excessive silence, short duration, or out-of-distribution acoustic properties are categorized as `INCONCLUSIVE` rather than forcing a low-confidence or erroneous decision.

---

## 2. Technology Stack

### Initial Stack (Current Core)
- **Language**: Python 3.11+
- **API Framework**: FastAPI & Pydantic v2
- **Machine Learning & Signal Processing**:
  - PyTorch (Deep neural feature modeling)
  - Librosa & SoundFile (Audio signal processing, resampling, STFT, Mel-filterbanks)
  - NumPy & SciPy (Numerical operations, spectral metrics, signal quality assessment)
  - Scikit-learn (Baseline classifiers, calibration, evaluation metrics)
- **Audio Tooling**: FFmpeg (Format conversion & container parsing)
- **Testing**: Pytest
- **Version Control**: Git & GitHub

### Future Additions
- **Frontend**: Next.js & TypeScript
- **Database**: PostgreSQL
- **Background Tasks**: Redis & Celery
- **ML Lifecycle**: MLflow (Experiment tracking, model registry)
- **Containerization & Deployment**: Docker, Docker Compose

---

## 3. Engineering Rules

1. **Modular, Maintainable Code**: Strict separation of concerns between API routing, audio validation, feature extraction, ML inference, and evaluation.
2. **Immutable Raw Audio**: Raw uploaded audio files must remain unaltered on disk. All processing must operate on canonical normalized in-memory copies or dedicated staging directories.
3. **Decoupled Architecture**: Preprocessing, model inference, evaluation, and API logic must exist in isolated modules.
4. **Zero Data Leakage**: Never train, validate, or evaluate on overlapping speaker splits or dataset leaks. Cross-validation and test evaluation must be strictly speaker-isolated.
5. **Data & Model Provenance**: Dataset sources, licensing terms, preprocessing parameters, and model versions must be documented in versioned manifests.
6. **Automated Testing**: All core modules (audio loading, signal quality assessment, feature extraction, API contracts) must have automated unit and integration tests.
7. **Zero Hardcoded Secrets**: Secrets, tokens, and configuration parameters must be loaded via environment variables with `.env.example` templates.
8. **Empirical Evaluation**: No accuracy claim may be asserted without evaluation on a disjoint, speaker-independent test set with documented metrics (EER, ROC-AUC, Brier score).
9. **Inconclusive Guardrail**: Degraded, short, or out-of-distribution audio must trigger an `INCONCLUSIVE` verdict.
10. **Explainable Output**: All verdicts must return interpretable acoustic indicators (SNR, clipping ratio, spectral rolloff, silence percentage).

---

## 4. Verdict Taxonomies

Every analysis returns one of four primary verdicts:

| Verdict | Meaning | Conditions |
| :--- | :--- | :--- |
| `HUMAN_RECORDED` | Genuine human vocal tract speech | Authentic acoustic dynamics, absence of phase/spectral synthesis artifacts, high signal quality. |
| `AI_GENERATED` | Synthetic speech, TTS, or voice conversion | Detected vocoder artifacts, unnatural harmonic distributions, model confidence exceeds synthetic threshold. |
| `MANIPULATED` | Spliced, pitch-altered, or edited audio | Discontinuous spectral boundaries, unnatural phase shifts, localized editing traces. |
| `INCONCLUSIVE` | Cannot reliably determine authenticity | Excessive clipping, low SNR (< 10 dB), duration < 1.0 s, silence > 70%, or model uncertainty. |

---

## 5. Development Milestones

- **Milestone 1**: Project Structure, Safe Audio Pipeline, Signal Quality Assessment (SQA), Feature Extraction, and Synthetic Test Suite.
- **Milestone 2**: Baseline Classifier, Speaker-Disjoint Splitting, Calibration, and Metric Evaluation (EER, ROC-AUC).
- **Milestone 3**: PyTorch Deep Learning Model (Spectrogram-based / Anti-Spoofing Architecture).
- **Milestone 4**: FastAPI Service Layer, REST Endpoints, Schema Contracts, and Forensic Reporting.
- **Milestone 5**: Benchmark Dataset Validation, Manifest Tracking, and End-to-End Testing.
- **Milestone 6**: Production Readiness (Docker, Worker Queue Hooks, Frontend Integration).
