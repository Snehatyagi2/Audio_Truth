"""AudioTruth - FastAPI Application Entrypoint."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="AudioTruth API",
    description="Production-oriented audio authenticity analysis platform for speech deepfake and manipulation detection.",
    version="0.1.0",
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


@app.get("/", tags=["Health"])
async def root():
    """Root health check endpoint."""
    return {
        "status": "healthy",
        "service": "AudioTruth API",
        "version": "0.1.0",
        "description": "Speech authenticity analysis platform",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Detailed health check endpoint."""
    return {
        "status": "ok",
        "components": {
            "api": "operational",
            "audio_pipeline": "ready",
        },
    }
