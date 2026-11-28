"""AudioTruth - FastAPI Endpoint Tests."""

import io
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_health_endpoints():
    res = client.get("/")
    assert res.status_code == 200
    assert "AudioTruth" in res.text

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["components"]["model_loaded"] is True


def test_models_active_endpoint():
    res = client.get("/api/v1/models/active")
    assert res.status_code == 200
    data = res.json()
    assert "AudioTruth" in data.get("model_id", "") or "Baseline" in data.get("model_id", "")


def test_upload_valid_wav(clean_wav_stereo):
    with open(clean_wav_stereo, "rb") as f:
        res = client.post(
            "/api/v1/audio/upload",
            files={"file": (clean_wav_stereo.name, f, "audio/wav")},
        )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["metadata"]["channels"] == 2
    assert data["segment_count"] == 2
    assert len(data["segments"]) == 2


def test_upload_empty_file_rejected():
    res = client.post(
        "/api/v1/audio/upload",
        files={"file": ("empty.wav", io.BytesIO(b""), "audio/wav")},
    )
    assert res.status_code == 400
    assert "empty" in res.json()["detail"].lower()


def test_upload_unsupported_format_rejected():
    res = client.post(
        "/api/v1/audio/upload",
        files={"file": ("track.ogg", io.BytesIO(b"dummy_ogg"), "audio/ogg")},
    )
    assert res.status_code == 415
    assert "unsupported" in res.json()["detail"].lower()


def test_upload_corrupted_file_rejected(corrupted_audio_file):
    with open(corrupted_audio_file, "rb") as f:
        res = client.post(
            "/api/v1/audio/upload",
            files={"file": (corrupted_audio_file.name, f, "audio/wav")},
        )
    assert res.status_code == 422
    assert "corrupted" in res.json()["detail"].lower()


def test_analyze_endpoint_end_to_end(clean_wav_stereo):
    with open(clean_wav_stereo, "rb") as f:
        res = client.post(
            "/api/v1/audio/analyze",
            files={"file": (clean_wav_stereo.name, f, "audio/wav")},
        )
    assert res.status_code == 200
    data = res.json()
    assert data["verdict"] in ["HUMAN_RECORDED", "AI_GENERATED", "INCONCLUSIVE"]
    assert "synthetic_probability" in data
    assert "confidence_score" in data
    assert "signal_quality" in data
    assert len(data["segment_predictions"]) == 2


def test_analyze_clipped_returns_inconclusive(clipped_audio_wav):
    with open(clipped_audio_wav, "rb") as f:
        res = client.post(
            "/api/v1/audio/analyze",
            files={"file": (clipped_audio_wav.name, f, "audio/wav")},
        )
    assert res.status_code == 200
    data = res.json()
    assert data["verdict"] == "INCONCLUSIVE"
    assert data["is_conclusive"] is False
    assert data["signal_quality"]["is_acceptable"] is False


def test_samples_endpoints():
    res = client.get("/api/v1/audio/samples")
    assert res.status_code == 200
    samples = res.json().get("samples", [])
    if samples:
        sample_id = samples[0]["file_id"]
        # Test streaming
        stream_res = client.get(f"/api/v1/audio/samples/{sample_id}/stream")
        assert stream_res.status_code == 200

        # Test direct sample analysis
        analyze_res = client.post(f"/api/v1/audio/samples/{sample_id}/analyze")
        assert analyze_res.status_code == 200
        assert "verdict" in analyze_res.json()
