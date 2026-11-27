"""AudioTruth - FastAPI Application Entrypoint."""

import json
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.audio import router as audio_router
from backend.app.core.config import settings

app = FastAPI(
    title=f"{settings.APP_NAME} API",
    description="Production-oriented audio authenticity analysis platform for speech deepfake and manipulation detection.",
    version=settings.APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Enable CORS for future frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API Routers
app.include_router(audio_router)


@app.get("/", tags=["Health"])
async def root():
    """Root health check endpoint."""
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "description": "Speech authenticity analysis platform",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Detailed health check endpoint."""
    model_path = settings.MODELS_DIR / "baseline_authenticity_v1.joblib"
    return {
        "status": "ok",
        "components": {
            "api": "operational",
            "audio_pipeline": "ready",
            "model_loaded": model_path.exists(),
        },
    }


@app.get("/api/v1/models/active", tags=["Models"])
async def get_active_model_info():
    """Return model card metadata for the currently active classifier."""
    card_path = settings.MODELS_DIR / "model_card.json"
    if card_path.exists():
        with open(card_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "model_id": "AudioTruth-Baseline-v1",
        "status": "active",
        "description": "Acoustic baseline model with Platt probability calibration",
    }
