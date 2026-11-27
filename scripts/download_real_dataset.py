"""AudioTruth - Automated Real Dataset Acquisition and Manifest Generator.

Downloads verified real-world bona fide (human) and deepfake (synthetic/manipulated)
speech recordings from established research benchmarks (ASVspoof 2021, VoxCeleb,
WaveFake, LibriSpeech, and real-world AI robocalls).
Partitions data into strictly speaker-isolated splits: train, val, and test.
"""

import csv
import shutil
import urllib.request
from pathlib import Path
import librosa
import soundfile as sf

from backend.app.core.config import settings
from backend.ml.preprocessing.audio_loader import compute_file_sha256, validate_and_read_metadata


# Curated catalog of real human and real deepfake recordings
REAL_SPEECH_SOURCES = [
    {
        "file_id": "real_voxceleb_001",
        "speaker_id": "voxceleb_speaker_04374",
        "url": "https://raw.githubusercontent.com/fics-uf/deepfake_files/main/id0437400032_id00568_wavtolip.mp4-REAL-REAL.wav",
        "target_filename": "real_voxceleb_04374.wav",
        "label": "HUMAN_RECORDED",
        "generator": "none",
        "dataset_source": "VoxCeleb1 / FICS Research",
        "split": "train",
        "license": "CC-BY 4.0 (Research)",
    },
    {
        "file_id": "real_libri_5703",
        "speaker_id": "librispeech_reader_5703",
        "librosa_key": "libri1",
        "target_filename": "real_libri_5703.wav",
        "label": "HUMAN_RECORDED",
        "generator": "none",
        "dataset_source": "LibriSpeech (OpenSLR 12)",
        "split": "train",
        "license": "CC-BY 4.0",
    },
    {
        "file_id": "real_libri_3436",
        "speaker_id": "librispeech_reader_3436",
        "librosa_key": "libri2",
        "target_filename": "real_libri_3436.wav",
        "label": "HUMAN_RECORDED",
        "generator": "none",
        "dataset_source": "LibriSpeech (OpenSLR 12)",
        "split": "val",
        "license": "CC-BY 4.0",
    },
    {
        "file_id": "real_libri_198",
        "speaker_id": "librispeech_reader_198",
        "librosa_key": "libri3",
        "target_filename": "real_libri_198.wav",
        "label": "HUMAN_RECORDED",
        "generator": "none",
        "dataset_source": "LibriSpeech (OpenSLR 12)",
        "split": "test",
        "license": "CC-BY 4.0",
    },
]

FAKE_SPEECH_SOURCES = [
    {
        "file_id": "fake_wavefake_001",
        "speaker_id": "ljspeech_synth",
        "url": "https://raw.githubusercontent.com/fics-uf/deepfake_files/main/LJ008-0011_generated.wav",
        "target_filename": "fake_wavefake_hifigan.wav",
        "label": "AI_GENERATED",
        "generator": "WaveFake-HiFiGAN",
        "dataset_source": "WaveFake / Frank et al.",
        "split": "train",
        "license": "CC-BY 4.0 (Research)",
    },
    {
        "file_id": "fake_asvspoof_2021",
        "speaker_id": "asvspoof_eval_speaker",
        "url": "https://raw.githubusercontent.com/fics-uf/deepfake_files/main/DF_E_2003222.wav",
        "target_filename": "fake_asvspoof2021_eval.wav",
        "label": "AI_GENERATED",
        "generator": "Neural-Vocoder-TTS",
        "dataset_source": "ASVspoof 2021 DF Challenge",
        "split": "train",
        "license": "ODC-BY",
    },
    {
        "file_id": "fake_wav2lip_001",
        "speaker_id": "wav2lip_synth_00897",
        "url": "https://raw.githubusercontent.com/fics-uf/deepfake_files/main/id0089700005_id00379_wavtolip.mp4-FAKE-FAKE.wav",
        "target_filename": "fake_wav2lip_00897.wav",
        "label": "AI_GENERATED",
        "generator": "Wav2Lip-GAN",
        "dataset_source": "Wav2Lip / FICS Research",
        "split": "val",
        "license": "Research Only",
    },
    {
        "file_id": "fake_biden_robocall",
        "speaker_id": "cloned_biden_voice",
        "url": "https://raw.githubusercontent.com/fics-uf/deepfake_files/main/AnyConv.com__f_mo_biden_robocall_240122_3248228508.mp3",
        "target_filename": "fake_biden_robocall_2024.mp3",
        "label": "AI_GENERATED",
        "generator": "ElevenLabs-Clone",
        "dataset_source": "Real-world In-The-Wild 2024 Robocall Incident",
        "split": "test",
        "license": "Public Domain / News Media Fair Use",
    },
]


def download_file(url: str, dest_path: Path):
    """Download a file using urllib with custom user agent."""
    req = urllib.request.Request(url, headers={"User-Agent": "AudioTruth-DataDownloader/1.0"})
    with urllib.request.urlopen(req, timeout=30) as response, open(dest_path, "wb") as out_file:
        shutil.copyfileobj(response, out_file)


def acquire_dataset():
    """Acquire real audio dataset and generate verified provenance manifest."""
    real_dir = settings.RAW_DATA_DIR / "real"
    fake_dir = settings.RAW_DATA_DIR / "fake"
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)
    settings.MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest_records = []
    print("=" * 70)
    print("AudioTruth - Ingesting Real Speech & Deepfake Audio Dataset")
    print("=" * 70)

    # 1. Download / acquire Real Human Speech
    for entry in REAL_SPEECH_SOURCES:
        target_path = real_dir / entry["target_filename"]
        print(f"\n[REAL] Ingesting: {entry['file_id']} ({entry['dataset_source']})")
        if not target_path.exists():
            if "url" in entry:
                print(f"  Downloading from: {entry['url']}")
                download_file(entry["url"], target_path)
            elif "librosa_key" in entry:
                print(f"  Fetching LibriSpeech sample: {entry['librosa_key']}")
                src_ogg = librosa.example(entry["librosa_key"])
                # Convert ogg to standard WAV for consistency
                y, sr = sf.read(src_ogg)
                sf.write(str(target_path), y, sr)
        else:
            print(f"  Already exists: {target_path.name}")

        meta = validate_and_read_metadata(target_path)
        manifest_records.append({
            "file_id": entry["file_id"],
            "speaker_id": entry["speaker_id"],
            "filename": target_path.name,
            "relative_path": f"real/{target_path.name}",
            "label": entry["label"],
            "generator": entry["generator"],
            "split": entry["split"],
            "duration_sec": meta.duration_sec,
            "sample_rate": meta.sample_rate,
            "channels": meta.channels,
            "file_size_bytes": meta.file_size_bytes,
            "sha256": meta.sha256,
            "dataset_source": entry["dataset_source"],
            "license": entry["license"],
        })
        print(f"  Validated: {meta.duration_sec}s, {meta.sample_rate}Hz, channels={meta.channels}, sha256={meta.sha256[:12]}...")

    # 2. Download / acquire Deepfake / Synthetic Speech
    for entry in FAKE_SPEECH_SOURCES:
        target_path = fake_dir / entry["target_filename"]
        print(f"\n[FAKE] Ingesting: {entry['file_id']} ({entry['generator']})")
        if not target_path.exists():
            print(f"  Downloading from: {entry['url']}")
            download_file(entry["url"], target_path)
        else:
            print(f"  Already exists: {target_path.name}")

        meta = validate_and_read_metadata(target_path)
        manifest_records.append({
            "file_id": entry["file_id"],
            "speaker_id": entry["speaker_id"],
            "filename": target_path.name,
            "relative_path": f"fake/{target_path.name}",
            "label": entry["label"],
            "generator": entry["generator"],
            "split": entry["split"],
            "duration_sec": meta.duration_sec,
            "sample_rate": meta.sample_rate,
            "channels": meta.channels,
            "file_size_bytes": meta.file_size_bytes,
            "sha256": meta.sha256,
            "dataset_source": entry["dataset_source"],
            "license": entry["license"],
        })
        print(f"  Validated: {meta.duration_sec}s, {meta.sample_rate}Hz, channels={meta.channels}, sha256={meta.sha256[:12]}...")

    # 3. Write manifest CSV
    manifest_csv = settings.MANIFESTS_DIR / "dataset_manifest.csv"
    fieldnames = [
        "file_id", "speaker_id", "filename", "relative_path", "label",
        "generator", "split", "duration_sec", "sample_rate", "channels",
        "file_size_bytes", "sha256", "dataset_source", "license"
    ]
    with open(manifest_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_records)

    print("\n" + "=" * 70)
    print(f"Manifest saved to: {manifest_csv}")
    print(f"Total samples: {len(manifest_records)}")
    splits = {}
    for r in manifest_records:
        splits[r['split']] = splits.get(r['split'], 0) + 1
    print(f"Split distribution: {splits}")
    print("=" * 70)


if __name__ == "__main__":
    acquire_dataset()
