# AudioTruth

> A production-oriented audio authenticity analysis platform focused on speech deepfake, synthetic voice, and audio manipulation detection.

---

## Overview

AudioTruth provides calibrated probabilistic assessments of audio recordings, distinguishing between **human-recorded**, **AI-generated**, **manipulated**, and **inconclusive** audio.

AudioTruth adheres to strict ethical and engineering standards:
- **No False Certainty**: Predictions are probabilistic estimations with calibrated confidence intervals, never presented as absolute proof.
- **Inconclusive Guardrail**: Low-quality, clipped, noisy, or ambiguous audio is responsibly flagged as `INCONCLUSIVE` rather than guessing.
- **Speech-First Focus**: The initial phase exclusively tackles speech authenticity. Placeholder detection for music or environmental audio is deliberately avoided.

---

## Repository Structure

```
AudioTruth/
│
├── docs/                     # Architectural, dataset policy, and evaluation documentation
│   ├── architecture.md       # End-to-end system and audio pipeline architecture
│   ├── dataset_policy.md     # Provenance, licensing, and speaker-isolation rules
│   └── model_evaluation.md   # Evaluation methodology, metrics (EER, AUC), and calibration
│
├── backend/
│   ├── app/                  # FastAPI web application layer
│   │   ├── main.py           # Application entrypoint
│   │   ├── api/              # API route controllers
│   │   ├── core/             # Application config and constants
│   │   ├── schemas/          # Pydantic v2 domain & API schemas
│   │   ├── services/         # Orchestration & business logic services
│   │   └── utils/            # Helper utilities (hashing, file handling)
│   │
│   ├── ml/                   # Machine learning core
│   │   ├── preprocessing/    # Audio loading, canonical resampling, SQA guardrails
│   │   ├── datasets/         # Dataset loaders, manifest parsers, speaker splits
│   │   ├── models/           # Baseline and deep learning model architectures
│   │   ├── evaluation/       # Metrics calculation (EER, ROC-AUC, Brier score)
│   │   └── inference/        # Model prediction, calibration, and verdict engines
│   │
│   ├── tests/                # Automated unit and integration test suite
│   └── requirements.txt      # Python backend dependencies
│
├── frontend/                 # Future Next.js & TypeScript UI
│
├── data/                     # Data directory (ignored in git)
│   ├── raw/                  # Immutable original audio recordings
│   ├── processed/            # Canonical normalized audio and cached features
│   └── manifests/            # Dataset provenance and metadata CSV/JSONL records
│
├── models/                   # Serialized model weights and checkpoints (ignored in git)
├── scripts/                  # Standalone administrative and benchmarking scripts
├── .gitignore                # Git exclusions (audio files, model weights, venv)
├── PROJECT_SPEC.md           # Formal project specification and rules
└── README.md                 # Project documentation and developer guide
```

---

## Quickstart

### Prerequisites
- Python 3.11+
- FFmpeg installed and available in system `PATH`
- Git

### Installation
```bash
# 1. Create and activate virtual environment
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

# 2. Install backend dependencies
pip install -r backend/requirements.txt

# 3. Run test suite
pytest backend/tests/ -v
```

---

## License & Ethics
AudioTruth is developed for research, defensive security, and media authenticity verification. See [docs/dataset_policy.md](docs/dataset_policy.md) for data governance and licensing details.
