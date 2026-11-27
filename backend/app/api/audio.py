"""AudioTruth - FastAPI Audio Upload and Authenticity Analysis Endpoints."""

from fastapi import APIRouter, File, HTTPException, UploadFile, status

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
