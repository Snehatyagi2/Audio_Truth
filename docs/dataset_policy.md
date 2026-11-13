# AudioTruth - Dataset & Provenance Policy

This document defines the strict policies for acquiring, partitioning, managing, and tracking audio datasets used in AudioTruth.

---

## 1. Zero Data Leakage (Speaker Isolation)

### The Core Problem in Audio Machine Learning
In speech analysis, models can easily memorize **speaker identity** (e.g., vocal timbre, fundamental pitch $F_0$, recording environment) rather than learning **synthetic artifacts** (e.g., vocoder phase inconsistencies, spectral cutoffs).

If recordings from the same speaker appear in both the training set and the test set:
- The model achieves artificially high test accuracy by recognizing the speaker's voice.
- The model fails completely on real-world unseen speakers.

### The Mandatory Partitioning Rule
All dataset partitions (Train, Validation, Test) must be **strictly speaker-disjoint**:
$$\text{Speakers}(\text{Train}) \cap \text{Speakers}(\text{Val}) = \emptyset$$
$$\text{Speakers}(\text{Train}) \cap \text{Speakers}(\text{Test}) = \emptyset$$
$$\text{Speakers}(\text{Val}) \cap \text{Speakers}(\text{Test}) = \emptyset$$

No audio from any speaker in the training or validation splits may ever appear in the test split.

---

## 2. Dataset Sourcing & Licensing

Every external dataset used in AudioTruth must be documented with:
1. **Source Name and Origin**: Exact URL, repository, or institution.
2. **License**: Permitted usage (e.g., Academic/Research, CC-BY, Commercial).
3. **Generation Methods**: For synthetic audio, the exact TTS or voice conversion systems used (e.g., FastSpeech2, VITS, XTTS, ElevenLabs, TorToiSe).
4. **Recording Conditions**: Microphone types, sampling rates, clean studio vs. noisy background.

### Benchmark Datasets for Speech Authenticity
- **ASVspoof (2019/2021 Logical Access)**: Standard academic benchmark containing genuine and spoofed speech using diverse synthesis algorithms.
- **In-the-Wild Audio Deepfake Dataset**: Real-world deepfake audio scraped from public media and social platforms.
- **LibriSpeech / VCTK**: Sources for clean bona fide (human) speech baselines.

---

## 3. Dataset Manifests

Raw audio files are never directly committed to Git. Instead, reproducible **manifest files** (`data/manifests/manifest_<dataset>_<version>.csv` or `.jsonl`) track:

| Field | Type | Description |
| :--- | :--- | :--- |
| `file_id` | string | Unique identifier for the audio file |
| `relative_path` | string | Path relative to `data/raw/` |
| `sha256` | string | Cryptographic hash of the raw audio file |
| `speaker_id` | string | Identifier of the human speaker |
| `label` | string | `bona_fide` (human) or `spoof` (AI-generated / manipulated) |
| `generator` | string | `none` for human, or specific synthesizer name (e.g. `vits`) |
| `duration_sec` | float | Exact duration in seconds |
| `split` | string | `train`, `val`, or `test` |
| `dataset_name` | string | Name and version of parent dataset |
| `license` | string | License under which the sample was obtained |
