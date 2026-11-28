"""AudioTruth - FastAPI Audio Upload, Analysis, and Benchmark Sample Endpoints."""

import csv
from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse

from backend.app.core.config import settings
from backend.app.schemas.audio import (
    AnalysisResult,
    AudioCorruptedError,
    AudioEmptyError,
    AudioTooShortError,
    IngestionResponse,
    UnsupportedAudioFormatError,
)
from backend.app.services.audio_service import audio_service

router = APIRouter(prefix="/api/v1/audio", tags=["Audio Authenticity"])


@router.post(
    "/upload",
    response_model=IngestionResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload, validate, and segment speech audio",
    description=(
        "Accepts WAV, MP3, or FLAC audio. Preserves original raw audio immutably, "
        "converts to 16 kHz mono canonical format, extracts 4.0s segments (1.0s overlap), "
        "and extracts metadata (duration, sample rate, channels, sha256)."
    ),
)
async def upload_audio(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is missing.",
        )

    try:
        content = await file.read()
        response = audio_service.ingest_audio(content, file.filename)
        return response
    except AudioEmptyError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except UnsupportedAudioFormatError as e:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(e),
        )
    except (AudioCorruptedError, AudioTooShortError) as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Audio ingestion failed: {str(e)}",
        )


@router.post(
    "/analyze",
    response_model=AnalysisResult,
    status_code=status.HTTP_200_OK,
    summary="Analyze speech authenticity",
    description=(
        "Performs complete speech authenticity analysis: Signal Quality Assessment (SQA), "
        "Log-Mel and MFCC feature extraction, calibrated model inference, and returns "
        "a probabilistic verdict (HUMAN_RECORDED, AI_GENERATED, or INCONCLUSIVE)."
    ),
)
async def analyze_audio(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is missing.",
        )

    try:
        content = await file.read()
        result = audio_service.analyze_audio(content, file.filename)
        return result
    except AudioEmptyError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except UnsupportedAudioFormatError as e:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(e),
        )
    except (AudioCorruptedError, AudioTooShortError) as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Audio analysis failed: {str(e)}",
        )


@router.get(
    "/samples",
    summary="List curated benchmark audio samples",
    description="Returns preloaded real human and AI-generated speech samples for immediate testing in the UI.",
)
async def list_benchmark_samples():
    manifest_csv = settings.MANIFESTS_DIR / "dataset_manifest.csv"
    if not manifest_csv.exists():
        return {"samples": []}

    samples = []
    with open(manifest_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            samples.append({
                "file_id": r["file_id"],
                "filename": r["filename"],
                "label": r["label"],
                "generator": r["generator"],
                "duration_sec": float(r["duration_sec"]),
                "dataset_source": r["dataset_source"],
                "stream_url": f"/api/v1/audio/samples/{r['file_id']}/stream",
                "analyze_url": f"/api/v1/audio/samples/{r['file_id']}/analyze",
            })
    return {"samples": samples}


@router.get(
    "/samples/{file_id}/stream",
    summary="Stream benchmark audio sample",
)
async def stream_benchmark_sample(file_id: str):
    manifest_csv = settings.MANIFESTS_DIR / "dataset_manifest.csv"
    if not manifest_csv.exists():
        raise HTTPException(status_code=404, detail="Manifest not found.")

    with open(manifest_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r["file_id"] == file_id:
                file_path = settings.RAW_DATA_DIR / r["relative_path"]
                if not file_path.exists():
                    raise HTTPException(status_code=404, detail="Sample audio file not found on disk.")
                media_type = "audio/mpeg" if file_path.suffix.lower() == ".mp3" else "audio/wav"
                return FileResponse(path=file_path, media_type=media_type, filename=file_path.name)

    raise HTTPException(status_code=404, detail=f"Sample '{file_id}' not found.")


@router.post(
    "/samples/{file_id}/analyze",
    response_model=AnalysisResult,
    summary="Analyze a curated benchmark sample directly",
)
async def analyze_benchmark_sample(file_id: str):
    manifest_csv = settings.MANIFESTS_DIR / "dataset_manifest.csv"
    if not manifest_csv.exists():
        raise HTTPException(status_code=404, detail="Manifest not found.")

    with open(manifest_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r["file_id"] == file_id:
                file_path = settings.RAW_DATA_DIR / r["relative_path"]
                if not file_path.exists():
                    raise HTTPException(status_code=404, detail="Sample audio file not found on disk.")
                file_bytes = file_path.read_bytes()
                result = audio_service.analyze_audio(file_bytes, file_path.name)
                return result

    raise HTTPException(status_code=404, detail=f"Sample '{file_id}' not found.")
