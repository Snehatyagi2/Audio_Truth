# AudioTruth - System Architecture

This document describes the software architecture, data flow, and design patterns governing AudioTruth.

---

## 1. High-Level Data Flow

```
  [User Client / API Consumer]
                │
                │ HTTP POST /api/v1/analyze (Audio File)
                ▼
  ┌─────────────────────────────────────────────────────────┐
  │                 FastAPI Application Layer                │
  │  - File validation (size, MIME type)                    │
  │  - Checksum calculation (SHA-256)                       │
  │  - Ingestion to staging                                 │
  └─────────────────────────────┬───────────────────────────┘
                                │
                                ▼
  ┌─────────────────────────────────────────────────────────┐
  │         Audio Ingestion & Normalization Layer           │
  │  - Read audio with SoundFile / Librosa                  │
  │  - Verify container integrity                           │
  │  - Canonical conversion: 16 kHz, Mono, float32 [-1, 1]  │
  │  - Raw file preserved immutably                         │
  └─────────────────────────────┬───────────────────────────┘
                                │
                                ▼
  ┌─────────────────────────────────────────────────────────┐
  │            Signal Quality Assessment (SQA)              │
  │  - Duration check: min 1.0s, max 600s                   │
  │  - Clipping check: fraction of samples >= 0.999         │
  │  - Silence check: RMS energy thresholding               │
  │  - SNR estimation: spectral energy distribution         │
  └──────────────┬───────────────────────────┬──────────────┘
                 │                           │
         [Quality Fails]             [Quality Passes]
                 │                           │
                 ▼                           ▼
  ┌───────────────────────────┐  ┌──────────────────────────┐
  │ Early Verdict:            │  │ Feature Extraction Layer │
  │ - Verdict: INCONCLUSIVE   │  │ - Log-Mel Spectrogram    │
  │ - Flag: Low SNR/Clipping  │  │ - MFCCs & Delta/Delta-D  │
  │ - Reason: Degraded audio  │  │ - Spectral Descriptors   │
  └──────────────┬────────────┘  └───────────┬──────────────┘
                 │                           │
                 │                           ▼
                 │               ┌──────────────────────────┐
                 │               │ Model Inference & Score  │
                 │               │ - PyTorch / Baseline     │
                 │               │ - Logit calibration      │
                 │               │ - Confidence estimation  │
                 │               └───────────┬──────────────┘
                 │                           │
                 ▼                           ▼
  ┌─────────────────────────────────────────────────────────┐
  │                   Verdict Generator                     │
  │  - Combines model score, calibration, and quality flags │
  │  - Assembles structured AnalysisResult response         │
  └─────────────────────────────────────────────────────────┘
```

---

## 2. Architectural Layers

### 2.1 Backend Application Layer (`backend/app/`)
- **`main.py`**: Initializes the FastAPI app, registers middlewares (CORS, error handlers), and mounts route routers.
- **`api/`**: Contains route definitions (e.g., `/api/v1/analyze`, `/api/v1/health`, `/api/v1/models`).
- **`core/`**: Central application settings (Pydantic `BaseSettings`), audio processing constants, and error definitions.
- **`schemas/`**: Pydantic v2 domain models defining request/response structures, validation schemas, and enum types.
- **`services/`**: Business logic orchestration connecting audio loading, feature extraction, ML inference, and response assembly.
- **`utils/`**: General utility functions such as SHA-256 calculation and safe file-path handling.

### 2.2 Machine Learning Core (`backend/ml/`)
- **`preprocessing/`**:
  - `loader.py`: Audio reading, format parsing, and canonical resampling.
  - `quality.py`: Signal Quality Assessment (SQA) for clipping, silence, SNR, and sample anomalies.
  - `features.py`: Acoustic feature extractors (Log-Mel, MFCC, Spectral Rolloff, Zero-Crossing Rate).
- **`datasets/`**: Dataset abstractions, manifest readers, and speaker-isolated partitioners.
- **`models/`**:
  - `base.py`: Abstract Base Class (`BaseSpeechClassifier`) defining the interface for all models.
  - Model architectures (Baseline logistic/MLP, Deep Spectrogram ResNet).
- **`evaluation/`**: Metric implementations (Equal Error Rate, ROC-AUC, Brier score, calibration curves).
- **`inference/`**: Inference wrappers, probability calibration, and verdict decision logic.

---

## 3. Core Technical Decisions

### Canonical Audio Representation
All audio entering the ML pipeline is standardized to:
- **Sample Rate**: 16,000 Hz (16 kHz). This captures frequencies up to 8 kHz (Nyquist frequency), covering the fundamental speech formant range (F1-F3) while maintaining reasonable computational cost.
- **Channels**: Mono (1 channel). Stereophonic effects in speech are often artificial or irrelevant for vocal tract authenticity.
- **Bit Depth / Format**: 32-bit floating point normalized to $[-1.0, 1.0]$.

### Immutability of Raw Audio
Raw uploaded files are hashed with SHA-256 immediately upon receipt and stored in `data/raw/` (or ephemeral staging). Raw files are opened in read-only mode and are **never** modified, trimmed, or overwritten in place.

### The Inconclusive Gatekeeper
Model inference on degraded audio produces unreliable outputs. To prevent false accusations, the **Signal Quality Assessment (SQA)** gate runs before and alongside model inference. Audio failing any of the following criteria is automatically categorized as `INCONCLUSIVE`:
1. **Duration < 1.0 s**: Insufficient acoustic frames for reliable vocal tract estimation.
2. **Clipping Ratio > 1.0%**: High-amplitude clipping causes harmonic distortion that mimics synthetic vocoder artifacts.
3. **Silence Ratio > 70%**: Insufficient active speech content.
4. **Estimated SNR < 10 dB**: Background noise overwhelms subtle speech characteristics.
