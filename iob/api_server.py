"""
KYC Verification API
====================
POST /verify-kyc
  - Accepts  : kyc_image (file) + live_image (file)
  - Returns  : JSON with face match score, deepfake probability, ACCEPT/REJECT
"""

import io
import logging
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import sys
sys.path.insert(0, str(Path(__file__).parent / "core"))
sys.path.insert(0, str(Path(__file__).parent / "models"))
from kyc_pipeline import KYCPipeline

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ─────────────────────────────────────────────
#  Initialise pipeline (loaded once at startup)
# ─────────────────────────────────────────────
pipeline = KYCPipeline(
    deepfake_model_path = "checkpoints/best_deepfake_model.pt",
    face_model_path     = "checkpoints/best_face_model.pt",
    lightweight         = False,
)

# ─────────────────────────────────────────────
#  App
# ─────────────────────────────────────────────
app = FastAPI(
    title       = "KYC Verification API",
    description = "Face matching + Deepfake detection for identity verification",
    version     = "1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# Serve the static directory for the frontend HTML interface
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def serve_index():
    return FileResponse("static/index.html")

MAX_FILE_SIZE = 10 * 1024 * 1024   # 10 MB


# ─────────────────────────────────────────────
#  Response schema
# ─────────────────────────────────────────────
class KYCResponse(BaseModel):
    decision:              str
    reject_reason:         str
    face_match:            bool
    face_match_score:      float
    face_confidence:       str
    is_deepfake:           bool
    deepfake_probability:  float
    deepfake_risk:         str
    processing_time_ms:    float
    model_used:            str


# ─────────────────────────────────────────────
#  Helper: decode uploaded file → BGR array
# ─────────────────────────────────────────────
async def _read_image(upload: UploadFile) -> np.ndarray:
    data = await upload.read()
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(413, "File too large (max 10 MB)")
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, f"Cannot decode image: {upload.filename}")
    return img


# ─────────────────────────────────────────────
#  Main endpoint
# ─────────────────────────────────────────────
@app.post("/verify-kyc", response_model=KYCResponse, summary="Verify KYC identity")
async def verify_kyc(
    kyc_image:  UploadFile = File(..., description="KYC document photo (passport / Aadhaar)"),
    live_image: UploadFile = File(..., description="Live webcam capture of the user"),
):
    """
    Performs:
    1. Face detection on both images
    2. Face embedding + cosine similarity matching
    3. Deepfake detection on the live image
    4. Returns final ACCEPT / REJECT decision
    """
    kyc_bgr  = await _read_image(kyc_image)
    live_bgr = await _read_image(live_image)

    result = pipeline.verify(kyc_bgr, live_bgr)

    return KYCResponse(
        decision             = result.decision,
        reject_reason        = result.reject_reason,
        face_match           = result.face_match,
        face_match_score     = result.face_match_score,
        face_confidence      = result.face_confidence,
        is_deepfake          = result.is_deepfake,
        deepfake_probability = result.deepfake_probability,
        deepfake_risk        = result.deepfake_risk,
        processing_time_ms   = result.processing_time_ms,
        model_used           = result.model_used,
    )


@app.get("/health")
def health():
    return {"status": "ok", "model": pipeline.deepfake.model_name}


# ─────────────────────────────────────────────
#  Run
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=False)
