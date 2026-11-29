# AudioTruth: Audio Deepfake Forensics Research Notes (Phase 0)
*Author: Principal ML Engineer & Audio Forensics Researcher*  
*Date: November 30, 2026 | Target: Voice-Clone Scam Protection (Indian Languages & Phone/WhatsApp Channels)*

---

### 1. In-the-Wild Benchmark Realities (Deepfake-Eval-2024: arXiv:2503.02857)
- **The Empirical Reality**: Traditional academic benchmarks (ASVspoof 2019/2021) heavily overestimate model accuracy. On the *Deepfake-Eval-2024* benchmark (56.5 hours of in-the-wild audio, 88 platforms, 52 languages), state-of-the-art open-source audio deepfake detectors experienced a **48% catastrophic drop in AUC**.
- **Primary Failure Vectors**:
  1. *Background Music & Environmental Ambience*: Models latch onto spectral continuity in the background rather than speech synthesis artifacts.
  2. *Silence and Non-Speech Padding*: Leading/trailing silence or chunk boundary framing triggers false positives or false negatives.
  3. *Linguistic & Phonetic Diversity*: Severe performance collapse on non-English speech due to unfamiliar retroflex sounds, aspiration, and tone contours.
  4. *Aggressive Lossy Compression*: Social media and messaging platforms re-encode audio via dynamic Opus, AAC, and AMR codecs.
- **Access Gating Details**: The dataset is strictly access-gated on Hugging Face (`nuriachandra/Deepfake-Eval-2024`) until **May 2027**. Researchers must apply with institutional verification, demonstrating legitimate defensive detection research. In May 2027, access transitions to standard terms-of-use agreement.
  - *Operational Rule*: We do NOT bypass this gate. We use open held-out sets (In-the-Wild, ASVspoof5, WaveFake, CodecFake, SEA-Spoof, Indic-CodecFake) while applying through proper academic channels.

---

### 2. Post-Trained SSL Models & Licensing (AntiDeepfake: arXiv:2506.21090)
- **Architecture**: Developed by NII Yamagishi Lab (`nii-yamagishilab/AntiDeepfake`), AntiDeepfake introduces domain-specific post-training between general SSL pre-training and task fine-tuning. Models span 5M to 2B parameters (wav2vec 2.0, HuBERT, MMS, XLS-R) trained across 74,000 hours (56k real, 18k synthetic) across 100+ languages.
- **License Constraint (CRITICAL)**: The pre-trained model weights are published under **CC BY-NC-SA 4.0 (Creative Commons NonCommercial ShareAlike)**.
  - *Commercial Implication*: These checkpoints cannot be deployed in a closed commercial product without negotiation. If AudioTruth is commercialized, we must train an equivalent backbone on permissible data (e.g., Apache 2.0 / MIT speech foundations like WavLM / MMS) and document all licenses in `LICENSES.md`.

---

### 3. Real-Time Communication & Channel Degradation (RTCFake: arXiv:2604.23742)
- **The Domain Shift**: Scams occur over cellular phone lines (PSTN / 8 kHz G.711 / AMR-NB) and VoIP (WhatsApp, Zoom, Telegram). RTC platforms apply adaptive jitter buffers, packet-loss concealment (PLC), acoustic echo cancellation (AEC), and automated noise suppression.
- **RTCFake Dataset (600 hours)**: Routes synchronized audio through physical virtual soundcards across live RTC platforms to produce paired offline $\leftrightarrow$ transmitted audio.
- **Key Technique**: *Phoneme-Guided Consistency Learning (PCL)* forces the model's intermediate representations to maintain invariant semantic and acoustic relationships before and after channel transmission.

---

### 4. Indic & Regional Language Frontiers
- **Indic-CodecFake (arXiv:2604.19949)**: Demonstrates that western-trained detectors degrade rapidly when tested against Neural Audio Codecs (NACs) generating Indic languages (Hindi, Tamil, Telugu, Bengali, Marathi). Introduces hyperbolic acoustic-semantic feature routing (*SATYAM*).
- **SEA-Spoof (arXiv:2509.19865)**: 300+ hour South-East Asian and regional Indian language benchmark (Tamil, Hindi, Malay, Indonesian). Confirms a 20-35% absolute EER jump when cross-evaluating English-trained systems on tonal or syllable-timed languages.
- **IndicSynth, IndieFake & HAV-DF**:
  - *IndieFake*: Benchmarks Indian-accented English, isolating ethnic acoustic priors.
  - *IndicSynth*: Tests XTTS-v2, VITS, and FreeVC across 10+ Indian low-resource languages.
  - *HAV-DF*: Multimodal Hindi audio-video deepfake benchmark focusing on rural and semi-urban fraud vulnerability.

---

### 5. Hand-Crafted Feature Inversion ("Feature Flip": arXiv:2609.09489)
- **Norman & Barrington (UC Berkeley)**: Evaluated 29 traditional hand-crafted acoustic and statistical forensic features across controlled vs. in-the-wild datasets.
- **The "Feature Flip" Finding**: **21 of 29 features reversed their discriminative direction** between laboratory training sets and real-world audio!
  - *Example*: In controlled datasets, synthetic audio often exhibits lower jitter/shimmer (robotic stability). In-the-wild, vocoder reconstruction noise across lossy codecs causes synthetic audio to have *higher* jitter than compressed natural speech.
- **Mandate**: Hand-crafted features (jitter, shimmer, bicoherence, spectral slope) must **never** drive hardcoded heuristic thresholds. They are demoted to low-weight auxiliary inputs in a learned, calibrated stacking head, and retained *only* if held-out ablation proves non-zero gain.

---

### 6. Layer-Fusion SSL Detectors (HierCon: arXiv:2602.01032 & BreathNet: arXiv:2602.13596)
- **HierCon**: Proves that different transformer layers of SSL models capture distinct abstractions (lower layers = pitch and channel; middle layers = phonetics and formants; upper layers = semantic coherence). Hierarchical contrastive attention across layer clusters achieved 1.93% EER on ASVspoof21 and 6.87% on In-The-Wild.
- **BreathNet**: Exploits biological respiration cues via BreathFiLM (feature-wise linear modulation with XLS-R), achieving 4.70% EER on In-The-Wild.

---

### 7. Watermarking Limitations (AudioSeal: arXiv:2401.17264, AudioMarkBench: arXiv:2406.06979, SoK: arXiv:2503.19176)
- **Asymmetric Evidence Rule**:
  - **Watermark Detected $\rightarrow$ Positive Evidence of AI Generation**.
  - **Watermark NOT Detected $\rightarrow$ Inconclusive (NEVER Evidence of Human Origin)**.
- **Why**: Scammers run open-source voice cloning tools (Bark, XTTS, F5-TTS, Kokoro, ChatterBox) that do not embed watermarks, or strip watermarks via pitch shifts, lossy transcoding, or vocoder re-synthesis.

---

### 8. Audio-LLM Detectors & Shortcut Learning
- Audio-LLMs and deep classifiers easily latch onto **spurious shortcuts**:
  1. *Silence Length*: Deepfake generators often output fixed leading/trailing silence buffers.
  2. *Loudness / RMS Disparities*: Real speech varying in volume vs. peak-normalized TTS output.
  3. *Bitrate / Sample Rate Clues*: Synthetic audio exported at 24kHz/48kHz vs. telephone audio at 8kHz/16kHz.
- **Harness Requirement**: Phase 1 must implement a **Shortcut & Leakage Probe** (a shallow classifier trained solely on metadata, silence duration, and RMS). The probe must stay near chance (AUC $\approx 0.50$); otherwise, the benchmark is contaminated.

---

### 9. Repo Audit: AudioTruth State of the Art & Baseline Weaknesses

| Component | Current Implementation | Critical Vulnerabilities / Gaps |
| :--- | :--- | :--- |
| **Model** | `SpeechAuthenticityClassifier` (Logistic Regression + Platt Scaling on 252-dim features). | Shallow linear model; lacks deep contextual representations; unable to model long-range temporal dependencies. |
| **Ensemble** | `ForensicAuthenticityEnsemble` in `forensic_ensemble.py`. | **Heuristic, hand-crafted weights** (`0.15 * p + 0.85 * max(...)`). High vulnerability to "feature flip" (arXiv:2609.09489). |
| **Features** | MFCCs, Spectral Descriptors, Bicoherence, Spectral Decay Slope, LFCC, Jitter/Shimmer. | Hand-crafted; non-adaptive to transmission noise or WhatsApp Opus transcoding. |
| **Data & Splits** | Tiny toy manifest (`data/manifests/dataset_manifest.csv`) with 11 train, 8 val, 15 test segments. | Severe data starvation; no Indian languages (Hindi/Tamil/etc.); no phone/WhatsApp codecs. |
| **Pre-processing** | Basic 16kHz mono resampling; 4s chunking. | No Voice Activity Detection (VAD); no loudness normalization (EBU R128); silence leaks through. |
| **Safety / Scam** | None. Pure acoustic probability only. | No transcript awareness, no urgency/scam intent analysis for vulnerable elderly users. |

*Verified and audited for Phase 0 completion.*
