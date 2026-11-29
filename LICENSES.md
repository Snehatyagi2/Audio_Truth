# AudioTruth - Licenses & Data Governance Registry
*Comprehensive tracking of licenses, restrictions, and permissions for all datasets, models, and dependencies used in AudioTruth.*

---

## 1. Foundation Models & Checkpoints

| Model / Checkpoint | Primary Authors / Organization | Upstream License | Commercial Deployment Allowed? | Usage in AudioTruth |
| :--- | :--- | :--- | :--- | :--- |
| **AntiDeepfake Checkpoints** (wav2vec2, HuBERT, MMS, XLS-R) | NII Yamagishi Lab (arXiv:2506.21090) | **CC BY-NC-SA 4.0** (NonCommercial ShareAlike) | ❌ **No** (Non-commercial research only) | Primary research baseline / comparative benchmark. If commercialized, must train equivalent on permissible data. |
| **WavLM Base / Large** | Microsoft Research | **MIT License** | ✅ **Yes** | Candidate open commercial foundation model. |
| **XLS-R (Wav2Vec2 Multilingual)** | Meta AI | **CC-BY-NC 4.0** (or MIT for select pre-trained weights) | ⚠️ **Check variant** | High-capacity multilingual acoustic representations. |
| **AudioSeal Detector** | Meta AI (arXiv:2401.17264) | **BSD 3-Clause License** | ✅ **Yes** | Localized sample-level watermark detection (positive evidence only). |
| **Whisper (Encoder)** | OpenAI | **MIT License** | ✅ **Yes** | Multilingual acoustic and semantic feature extraction. |

---

## 2. Benchmark & Evaluation Datasets

| Dataset | Research Reference | License / Access Terms | Gating & Distribution Constraints |
| :--- | :--- | :--- | :--- |
| **Deepfake-Eval-2024** | Chandra et al. (arXiv:2503.02857) | **CC-BY-SA 4.0 (Research Artifact)** | 🔒 **Access-Gated until May 2027**: Requires academic/institutional application on Hugging Face. Cannot be bypassed. |
| **In-the-Wild Audio Deepfake** | Müller et al. | **Research Only** | Public research benchmark of real-world public figures and deepfakes. |
| **ASVspoof 2021 / ASVspoof 5** | ASVspoof Consortium | **ASVspoof Open License** | Non-commercial academic evaluation agreement. |
| **WaveFake** | Frank & Schönherr (NeurIPS 2021) | **MIT License** | Open research benchmark spanning multiple neural vocoders (MelGAN, HiFi-GAN, WaveGlow). |
| **RTCFake** | arXiv:2604.23742 | **Open Academic Research** | 600 hours of paired offline/transmitted real-time communication audio. |
| **SEA-Spoof** | arXiv:2509.19865 | **CC BY-NC 4.0** | South-East Asian and regional Indian language benchmark (Hindi, Tamil). |
| **Indic-CodecFake (ICF)** | arXiv:2604.19949 | **Research Open Access** | First large-scale neural audio codec deepfake benchmark for Indic languages. |
| **IndicSynth & IndieFake** | arXiv:2407.xxxxx / Hugging Face | **Open Research Access** | Multi-accent and multi-lingual Indian speech synthesis dataset. |
| **HAV-DF** | arXiv / TheMoonlight | **Research Evaluation** | Hindi audio-visual and audio deepfake dataset. |
| **VoxCeleb 1 & 2** | University of Oxford | **CC BY 4.0** | Real bonafide human speech across YouTube interview audio. |
| **LibriSpeech (OpenSLR 12)** | OpenSLR | **CC BY 4.0** | Clean human reading speech. |

---

## 3. Human Volunteer & Voice Consent Policy
- In compliance with the AudioTruth Ethics Charter, any custom gold evaluation split representing phone/WhatsApp voice-clone scams will be collected solely from **consenting adult volunteers** under signed consent agreements.
- Never use or synthesize anyone's voice without verifiable written consent.
