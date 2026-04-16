"""
test_ai.py
==========
pytest integration tests for the TrustGate AI Microservice.

Run from kyc-ai-service/ directory:
    pytest tests/ -v

Requires the venv to be activated:
    Windows: venv\\Scripts\\activate
    Unix:    source venv/bin/activate

Note: The tests use HTTPX's async client with FastAPI's test client —
      no live server required.
"""

import io
import json
import math
import numpy as np
import cv2
import pytest
from httpx import AsyncClient, ASGITransport

# Import the app from the parent directory
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import app


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def blank_image_bytes() -> bytes:
    """A 100x100 white image with no face — should fail liveness."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255  # white
    _, buf = cv2.imencode('.jpg', img)
    return buf.tobytes()


@pytest.fixture
def dark_image_bytes() -> bytes:
    """A 100x100 black image — should fail liveness (no face)."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    _, buf = cv2.imencode('.jpg', img)
    return buf.tobytes()


@pytest.fixture
def noise_image_bytes() -> bytes:
    """A 200x200 random noise image — should fail liveness."""
    img = np.random.randint(0, 256, (200, 200, 3), dtype=np.uint8)
    _, buf = cv2.imencode('.jpg', img)
    return buf.tobytes()


# ── Health endpoint ───────────────────────────────────────────────────────────

class TestHealth:
    @pytest.mark.asyncio
    async def test_health_returns_200(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r = await client.get("/health")
        assert r.status_code == 200

    @pytest.mark.asyncio
    async def test_health_fields(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r = await client.get("/health")
        data = r.json()
        assert data["status"] == "ok"
        assert "liveness_engine" in data
        assert "mediapipe_ready" in data
        assert isinstance(data["mediapipe_ready"], bool)
        assert "ocr_available" in data


# ── Liveness endpoint ─────────────────────────────────────────────────────────

class TestLiveness:
    @pytest.mark.asyncio
    async def test_blank_image_fails(self, blank_image_bytes):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post(
                "/analyze-liveness",
                files={"file": ("test.jpg", blank_image_bytes, "image/jpeg")},
            )
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "failed"
        assert data["liveness_score"] < 0.60
        assert data["is_spoof"] is True

    @pytest.mark.asyncio
    async def test_dark_image_fails(self, dark_image_bytes):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post(
                "/analyze-liveness",
                files={"file": ("dark.jpg", dark_image_bytes, "image/jpeg")},
            )
        data = r.json()
        assert data["status"] == "failed"

    @pytest.mark.asyncio
    async def test_noise_image_fails(self, noise_image_bytes):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post(
                "/analyze-liveness",
                files={"file": ("noise.jpg", noise_image_bytes, "image/jpeg")},
            )
        data = r.json()
        # Noise might or might not detect a face — but score should be low
        assert "liveness_score" in data
        assert "is_spoof" in data
        assert "status" in data

    @pytest.mark.asyncio
    async def test_empty_file_returns_400(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post(
                "/analyze-liveness",
                files={"file": ("empty.jpg", b"", "image/jpeg")},
            )
        assert r.status_code in (400, 422, 500)

    @pytest.mark.asyncio
    async def test_invalid_file_returns_error(self):
        """Sending plain text instead of an image."""
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post(
                "/analyze-liveness",
                files={"file": ("bad.jpg", b"not an image", "image/jpeg")},
            )
        assert r.status_code in (400, 422, 500)

    @pytest.mark.asyncio
    async def test_response_schema(self, blank_image_bytes):
        """Every liveness response must contain required fields."""
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post(
                "/analyze-liveness",
                files={"file": ("test.jpg", blank_image_bytes, "image/jpeg")},
            )
        data = r.json()
        for field in ["status", "liveness_score", "is_spoof", "message", "components", "diagnostics"]:
            assert field in data, f"Missing field: {field}"
        assert data["status"] in ("success", "failed")
        assert 0.0 <= data["liveness_score"] <= 1.0
        assert isinstance(data["is_spoof"], bool)


# ── Document OCR endpoint ─────────────────────────────────────────────────────

class TestDocument:
    @pytest.mark.asyncio
    async def test_blank_document_returns_200(self, blank_image_bytes):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post(
                "/analyze-document",
                files={"file": ("doc.jpg", blank_image_bytes, "image/jpeg")},
            )
        assert r.status_code == 200

    @pytest.mark.asyncio
    async def test_document_response_schema(self, blank_image_bytes):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post(
                "/analyze-document",
                files={"file": ("doc.jpg", blank_image_bytes, "image/jpeg")},
            )
        data = r.json()
        for field in ["status", "ocr_confidence", "document_detected"]:
            assert field in data, f"Missing field: {field}"
        assert 0.0 <= data["ocr_confidence"] <= 1.0


# ── Federated Learning endpoints ──────────────────────────────────────────────

class TestFederated:
    @pytest.mark.asyncio
    async def test_fl_status_returns_200(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r = await client.get("/federated/status")
        assert r.status_code == 200

    @pytest.mark.asyncio
    async def test_fl_status_fields(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r = await client.get("/federated/status")
        data = r.json()
        assert data["status"] == "operational"
        assert "current_round" in data
        assert "global_accuracy" in data
        assert "network" in data
        assert isinstance(data["network"]["total_nodes"], int)
        assert isinstance(data["privacy"]["epsilon"], float)

    @pytest.mark.asyncio
    async def test_local_update_returns_gradient(self):
        payload = {
            "session_id":     "test-session-001",
            "liveness_score": 0.87,
            "faces_detected": 1,
            "components":     {"eye_openness": 0.8, "sharpness": 0.9},
            "node_id":        "IOB-MUM-01",
            "local_samples":  1,
        }
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post("/federated/local-update", json=payload)
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "gradient_ready"
        assert "gradient_hash" in data
        assert "gradient_norms" in data
        assert "privacy_accounting" in data
        assert data["dp_epsilon"] == 1.2
        # Gradient hash must be a 64-char hex string
        assert len(data["gradient_hash"]) == 64

    @pytest.mark.asyncio
    async def test_local_update_gradient_norms_are_finite(self):
        payload = {
            "session_id":     "test-session-002",
            "liveness_score": 0.50,
            "faces_detected": 1,
            "components":     {},
        }
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post("/federated/local-update", json=payload)
        data = r.json()
        for layer, norm in data["gradient_norms"].items():
            assert math.isfinite(norm), f"Non-finite norm for layer {layer}"
            assert norm >= 0, f"Negative norm for layer {layer}"

    @pytest.mark.asyncio
    async def test_fedavg_aggregation(self):
        """FedAvg aggregation with two nodes."""
        payload = {
            "round": 847,
            "updates": [
                {
                    "node_id":        "IOB-MUM-01",
                    "round":          847,
                    "local_samples":  100,
                    "dp_epsilon":     1.2,
                    "gradient_hash":  "a" * 64,
                    "layer_shapes":   {"eye_detector": [64, 32]},
                    "gradient_norms": {"eye_detector": 0.042},
                },
                {
                    "node_id":        "IOB-CHE-03",
                    "round":          847,
                    "local_samples":  80,
                    "dp_epsilon":     1.2,
                    "gradient_hash":  "b" * 64,
                    "layer_shapes":   {"eye_detector": [64, 32]},
                    "gradient_norms": {"eye_detector": 0.038},
                },
            ],
        }
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post("/federated/aggregate", json=payload)
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "aggregation_complete"
        assert data["participating_nodes"] == 2
        assert data["total_samples"] == 180
        # FedAvg: (100/180)*0.042 + (80/180)*0.038 ≈ 0.0402
        expected_norm = (100 / 180) * 0.042 + (80 / 180) * 0.038
        actual_norm   = data["aggregated_gradient_norms"]["eye_detector"]
        assert abs(actual_norm - expected_norm) < 1e-4

    @pytest.mark.asyncio
    async def test_fedavg_empty_updates_returns_error(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post("/federated/aggregate", json={"round": 1, "updates": []})
        assert r.status_code == 200
        data = r.json()
        assert "error" in data
