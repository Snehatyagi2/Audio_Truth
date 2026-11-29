# Phase 0 Completion Report: Research Verification & Repository Audit
*Repo: AudioTruth*  
*Date: November 30, 2026*  
*Role: Principal ML Engineer & Audio Forensics Researcher*

---

## 1. Executive Summary
Phase 0 ("Learn") has been completed. Eight key academic literature sources were thoroughly verified, cross-checked against empirical realities, and documented in `docs/research_notes.md`. In addition, a comprehensive forensic audit of the existing AudioTruth repository was conducted, identifying foundational architectural strengths alongside severe real-world vulnerabilities (notably the 21/29 feature-flip phenomenon on in-the-wild audio, the absence of Indic languages, and hardcoded heuristic fusion rules).

---

## 2. Research Findings & Verifications

1. **Academic vs. Real-World Divergence (Deepfake-Eval-2024: arXiv:2503.02857)**:
   - On in-the-wild data (56.5 hours across 52 languages and 88 platforms), audio deepfake detectors suffer a **48% reduction in AUC**.
   - Background music, variable ambient noise, silence/framing artifacts, and non-English phonetics are the primary failure modes.
   - Access is gated on Hugging Face until May 2027 requiring institutional credential verification; we will use open real-world benchmarks (In-the-Wild, ASVspoof5, WaveFake, Indic-CodecFake, SEA-Spoof) while applying legitimately for access.

2. **Foundation Models & Licensing (AntiDeepfake: arXiv:2506.21090)**:
   - State-of-the-art post-trained SSL models (wav2vec 2.0, HuBERT, MMS, XLS-R) trained over 74,000 hours of multilingual speech.
   - **Critical Verification**: The model checkpoints on Hugging Face (`nii-yamagishilab`) are governed by **CC BY-NC-SA 4.0 (NonCommercial ShareAlike)**. Commercial deployment requires either licensing or training an equivalent architecture on open permissible data (e.g. Apache-2.0 / MIT foundation weights).

3. **Transmission Channel Reality (RTCFake: arXiv:2604.23742)**:
   - Evaluates audio deepfakes subjected to real-time communication (RTC) channels: Opus, AMR-NB, G.711, acoustic echo cancellation, and packet-loss concealment.
   - *Phoneme-Guided Consistency Learning (PCL)* was verified as a critical training technique to achieve cross-platform channel invariance.

4. **Indic & Low-Resource Language Frontier (Indic-CodecFake: arXiv:2604.19949, SEA-Spoof: arXiv:2509.19865, IndicSynth, IndieFake, HAV-DF)**:
   - Western-trained detectors fail when encountering South-Asian phonetics (retroflex stops, aspirates) and neural audio codecs (NACs).
   - Inclusion of Hindi, Tamil, Telugu, and Indian-accented English is mandatory for protecting Indian senior citizens from WhatsApp/phone scams.

5. **The "Feature Flip" Phenomenon (Norman & Barrington, UC Berkeley, arXiv:2609.09489)**:
   - **21 of 29 hand-crafted statistical features reversed their discriminative direction** between controlled training sets and real-world deployment.
   - Hand-crafted acoustic thresholds (e.g., fixed jitter/shimmer thresholds) become counter-productive in the wild due to lossy codec artifacts.

6. **Layer-Fusion SSL Architectures (HierCon: arXiv:2602.01032 & BreathNet: arXiv:2602.13596)**:
   - SSL layer-fusion with hierarchical contrastive attention (HierCon) and physiological respiration cues (BreathNet) achieves state-of-the-art generalization on In-the-Wild benchmarks (6.87% and 4.70% EER).

7. **Watermarking Limits (AudioSeal: arXiv:2401.17264, AudioMarkBench: arXiv:2406.06979, SoK: arXiv:2503.19176)**:
   - Watermarking is strictly **positive evidence only**: detected = likely AI; absent = inconclusive. It must never be used to declare audio "REAL".

8. **Shortcut Learning & Leakage**:
   - Audio models frequently learn non-speech shortcuts: leading/trailing silence length, loudness offsets, or codec sample rate headers.

---

## 3. Current AudioTruth Repository Audit

| Subsystem | File Location | Current State | Audit Verdict / Weakness Identified |
| :--- | :--- | :--- | :--- |
| **Baseline Model** | `backend/ml/models/baseline.py` | Logistic Regression + Platt Scaling on 252-dim features | Shallow linear model; lacks contextual SSL embeddings; vulnerable to noise. |
| **Forensic Ensemble** | `backend/ml/models/forensic_ensemble.py` | Multi-signal rules (spectral cliff, glottal, prosody, bicoherence, slope, LFCC) | **Hardcoded heuristic weights** (`0.15 * p + 0.85 * max(...)`). High vulnerability to feature-flip in the wild. |
| **Feature Extraction** | `backend/ml/preprocessing/features.py`, `forensics.py` | Mel-spectrogram, MFCCs, HOS bicoherence, spectral slope | Acoustic invariants are useful as auxiliary inputs, but dangerous as hard standalone gates. |
| **Training Pipeline** | `scripts/train.py` | Trained on tiny 34-segment manifest (`dataset_manifest.csv`) | Severe data starvation; no data diversity; no Indic languages; no phone codecs. |
| **Model Registry** | `models/model_card.json` | Baseline v1.0.0 metadata recorded | Accuracy: 0.33, ROC-AUC: 0.08, EER: 0.95 (due to toy dataset split). This is the baseline number to beat. |
| **Quality & Preprocessing** | `backend/ml/preprocessing/quality.py`, `audio_loader.py` | 16kHz mono resampling, 4s chunks, SNR/clipping checks | Lacks Voice Activity Detection (VAD), loudness normalization (EBU R128), and codec simulation. |
| **Safety / Scam Layer** | *Non-existent* | No behavioral or intent analysis | Scammers will bypass acoustic checks if conversational urgency and fraud cues are ignored. |

---

## 4. Proposed Plan for Phase 1 (Honest Evaluation Harness)
Before touching model weights or training pipelines, Phase 1 will build an evaluation harness runnable with one command:
1. **Config-Driven & Seeded CLI Harness**: `python -m backend.ml.evaluation.harness --config configs/eval_harness.yaml`.
2. **Real-World Held-Out Evaluation Benchmark**:
   - Public held-out sets: In-the-Wild, ASVspoof5 eval, WaveFake, CodecFake.
   - Indic benchmark: SEA-Spoof (Hindi/Tamil subsets), Indic-CodecFake, IndieFake.
   - Fresh generator test split: Latest TTS tools (F5-TTS, Kokoro, XTTS-v2, ChatterBox).
   - Channel test split: Audio transmitted through WhatsApp voice notes, Zoom, and 8 kHz G.711 / AMR-NB telephone codecs.
3. **Comprehensive Metric Suite**:
   - Equal Error Rate (EER), ROC-AUC, minDCF, Brier score, Expected Calibration Error (ECE).
   - Fine-grained breakdowns: by Language (Hindi, Tamil, English), Channel/Codec (Clean, WhatsApp, 8kHz Phone), SNR, Duration, and Background Music (Yes/No).
4. **Shortcut & Leakage Probe**:
   - Train a shallow classifier solely on non-speech features: silence length, loudness/LUFS, sample rate, and bitrate.
   - Must achieve near-chance performance (AUC $\approx 0.50 \pm 0.05$) to prove no metadata/framing leakage.
5. **Baseline Measurement**:
   - Benchmark the existing `AudioTruth-Baseline-Acoustic-v1` and `ForensicAuthenticityEnsemble` on every held-out split to establish the true reference numbers to beat.

---

## 5. Gate Approval Request
Phase 0 is complete. In accordance with the project work protocol, I am pausing for your review and approval of `docs/research_notes.md` and this audit before proceeding to Phase 1.
