"""AudioTruth - FastAPI Application Entrypoint."""

import json
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api.audio import router as audio_router
from backend.app.core.config import settings

app = FastAPI(
    title=f"{settings.APP_NAME} API",
    description="Production-oriented audio authenticity analysis platform for speech deepfake and manipulation detection.",
    version=settings.APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API Routers
app.include_router(audio_router)

# Mount Static Fonts Directory
FONTS_DIR = settings.BASE_DIR / "frontend" / "fonts"
if FONTS_DIR.exists():
    app.mount("/fonts", StaticFiles(directory=str(FONTS_DIR)), name="fonts")

# Path to Byotone-inspired Frontend
FRONTEND_HTML = settings.BASE_DIR / "frontend" / "index.html"


@app.get("/", response_class=HTMLResponse, tags=["Frontend"])
async def root():
    """Serve the Byotone-inspired AudioTruth web application."""
    if FRONTEND_HTML.exists():
        return HTMLResponse(content=FRONTEND_HTML.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>AudioTruth API Online</h1><p>Visit <a href='/docs'>/docs</a></p>")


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
