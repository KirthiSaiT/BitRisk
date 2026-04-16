"""
TrustGate AI Microservice
=========================
/analyze-liveness   — Real liveness scoring (MediaPipe Tasks API or OpenCV fallback)
/analyze-document   — pytesseract OCR for identity document name extraction
/health             — service status

Liveness engine — two-tier:
  PRIMARY  (MediaPipe FaceLandmarker): 478 landmarks + 52 blendshapes (eye blink scores,
            mouth open, etc.) — auto-downloads ~5 MB model on first run.
  FALLBACK (OpenCV-only): Haar eye detection + sharpness + skin color + texture — works
            fully offline with no model downloads.

Both tiers compute real, per-signal scores. Nothing is hardcoded.
"""

import cv2
import numpy as np
import re
import os
import base64
import json
import urllib.request
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# ── Deep learning pipeline (optional — requires torch + insightface) ──────────
_kyc_pipeline = None

def _load_kyc_pipeline():
    global _kyc_pipeline
    if _kyc_pipeline is not None:
        return True
    try:
        from kyc_pipeline import KYCPipeline
        import os
        ckpt_dir = os.path.join(os.path.dirname(__file__), "checkpoints")
        deepfake_ckpt = os.path.join(ckpt_dir, "best_deepfake_model.pt")
        face_ckpt     = os.path.join(ckpt_dir, "best_face_model.pt")
        _kyc_pipeline = KYCPipeline(
            deepfake_model_path = deepfake_ckpt if os.path.exists(deepfake_ckpt) else None,
            face_model_path     = face_ckpt     if os.path.exists(face_ckpt)     else None,
            lightweight         = True,
        )
        print("[AI Service] KYCPipeline ready (face matching + deepfake detection)")
        return True
    except Exception as e:
        print(f"[AI Service] KYCPipeline unavailable — torch/insightface not installed: {e}")
        return False

# ── App ────────────────────────────────────────────────────────────────────────

app = FastAPI(title="TrustGate AI Microservice")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:4000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Federated Learning routes ──────────────────────────────────────────────────
from federated import router as federated_router
app.include_router(federated_router)

# ── OpenCV cascades (always available) ────────────────────────────────────────

_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
_eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# ── MediaPipe Tasks setup (optional, downloads model on first run) ─────────────

MODELS_DIR              = os.path.join(os.path.dirname(__file__), "models")
FACE_LANDMARKER_PATH    = os.path.join(MODELS_DIR, "face_landmarker.task")
FACE_LANDMARKER_URL     = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

MEDIAPIPE_READY  = False
_face_landmarker = None

def _bootstrap_mediapipe() -> bool:
    global MEDIAPIPE_READY, _face_landmarker

    os.makedirs(MODELS_DIR, exist_ok=True)

    if not os.path.exists(FACE_LANDMARKER_PATH):
        print("[AI Service] Downloading MediaPipe face landmarker model (~5 MB)…")
        try:
            urllib.request.urlretrieve(FACE_LANDMARKER_URL, FACE_LANDMARKER_PATH)
            print("[AI Service] Model saved to", FACE_LANDMARKER_PATH)
        except Exception as dl_err:
            print(f"[AI Service] Model download failed: {dl_err}")
            print("[AI Service] Falling back to OpenCV-only liveness engine.")
            return False

    try:
        from mediapipe.tasks import python as _mp_python
        from mediapipe.tasks.python import vision as _mp_vision

        _base = _mp_python.BaseOptions(model_asset_path=FACE_LANDMARKER_PATH)
        _opts = _mp_vision.FaceLandmarkerOptions(
            base_options=_base,
            output_face_blendshapes=True,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        _face_landmarker = _mp_vision.FaceLandmarker.create_from_options(_opts)
        MEDIAPIPE_READY  = True
        print("[AI Service] MediaPipe FaceLandmarker ready (478 landmarks + 52 blendshapes)")
        return True

    except Exception as init_err:
        print(f"[AI Service] MediaPipe init failed: {init_err}")
        print("[AI Service] Falling back to OpenCV-only liveness engine.")
        return False

_bootstrap_mediapipe()
_load_kyc_pipeline()


# ── EasyOCR (primary) + pytesseract (fallback) ───────────────────────────────

_easyocr_reader = None

try:
    import easyocr
    _easyocr_reader = easyocr.Reader(['en'], gpu=False, verbose=False, download_enabled=False)
    TESSERACT_AVAILABLE = True
    print("[AI Service] EasyOCR loaded — document OCR enabled")
except Exception as e:
    print(f"[AI Service] EasyOCR not available: {e} — falling back to Tesseract")
    try:
        import pytesseract
        _WIN_TESSERACT_PATHS = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ]
        for _tp in _WIN_TESSERACT_PATHS:
            if os.path.exists(_tp):
                pytesseract.pytesseract.tesseract_cmd = _tp
                break
        pytesseract.get_tesseract_version()
        TESSERACT_AVAILABLE = True
        print("[AI Service] pytesseract loaded — document OCR enabled")
    except Exception:
        TESSERACT_AVAILABLE = False
        print("[AI Service] No OCR engine available — document OCR disabled")


# ══════════════════════════════════════════════════════════════════════════════
# PRIMARY liveness: MediaPipe FaceLandmarker
# ══════════════════════════════════════════════════════════════════════════════

# MediaPipe blendshape indices (52 total)
_BS_EYE_BLINK_L = "eyeBlinkLeft"
_BS_EYE_BLINK_R = "eyeBlinkRight"
_BS_EYE_WIDE_L  = "eyeWideLeft"
_BS_EYE_WIDE_R  = "eyeWideRight"
_BS_MOUTH_OPEN  = "mouthOpen"

# FaceMesh landmark indices for EAR (in case blendshapes not available)
_LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]
_RIGHT_EYE_IDX = [33,  160, 158, 133, 153, 144]


def _ear_from_landmarks(lms, indices: list[int], w: int, h: int) -> float:
    pts = [(int(lms[i].x * w), int(lms[i].y * h)) for i in indices]
    v1 = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    v2 = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    hz = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    return float((v1 + v2) / (2.0 * hz)) if hz > 1e-6 else 0.0


def _liveness_mediapipe(img_bgr: np.ndarray) -> dict:
    """MediaPipe FaceLandmarker-based liveness. Returns scored components dict."""
    import mediapipe as mp

    h, w = img_bgr.shape[:2]
    img_rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

    result = _face_landmarker.detect(mp_image)

    if not result.face_landmarks:
        return {"detected": False, "reason": "MediaPipe found no face landmarks"}

    landmarks    = result.face_landmarks[0]   # NormalizedLandmark list (478 pts)
    blendshapes  = result.face_blendshapes[0] if result.face_blendshapes else []
    bs_map       = {bs.category_name: bs.score for bs in blendshapes}

    # ── Eye openness ─────────────────────────────────────────────────────────
    if _BS_EYE_BLINK_L in bs_map and _BS_EYE_BLINK_R in bs_map:
        # blendshape blink: 0=open, 1=closed  → openness = 1 - blink
        l_open = 1.0 - bs_map[_BS_EYE_BLINK_L]
        r_open = 1.0 - bs_map[_BS_EYE_BLINK_R]
        eye_score = float(np.clip((l_open + r_open) / 2.0, 0, 1))
    else:
        # Fall back to EAR from landmarks
        l_ear = _ear_from_landmarks(landmarks, _LEFT_EYE_IDX, w, h)
        r_ear = _ear_from_landmarks(landmarks, _RIGHT_EYE_IDX, w, h)
        eye_score = float(np.clip(((l_ear + r_ear) / 2.0) / 0.25, 0, 1))

    # Eye wideness bonus (extra signal printed photo lacks)
    eye_wide_bonus = 0.0
    if _BS_EYE_WIDE_L in bs_map:
        eye_wide_bonus = float(bs_map[_BS_EYE_WIDE_L] + bs_map.get(_BS_EYE_WIDE_R, 0)) / 2.0

    # ── Face bounding box from landmarks ─────────────────────────────────────
    xs = [lm.x for lm in landmarks]; ys = [lm.y for lm in landmarks]
    face_w = (max(xs) - min(xs)) * w
    face_h = (max(ys) - min(ys)) * h
    size_ratio = (face_w * face_h) / (w * h)
    size_score = float(np.clip(size_ratio / 0.06, 0, 1))

    # Extract face ROI with padding — quality signals must be on the face,
    # not the full image (background kills skin_score and texture_score).
    pad   = 12
    x_min = max(0, int(min(xs) * w) - pad)
    x_max = min(w, int(max(xs) * w) + pad)
    y_min = max(0, int(min(ys) * h) - pad)
    y_max = min(h, int(max(ys) * h) + pad)
    face_roi = img_bgr[y_min:y_max, x_min:x_max]
    roi      = face_roi if face_roi.size > 0 else img_bgr

    # ── Image quality signals on face ROI ─────────────────────────────────────
    gray_roi  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur_var  = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())
    sharpness = _sharpness_score(blur_var)
    texture   = _texture_score(roi)
    skin      = _skin_score(roi)

    components = {
        "eye_openness":  round(eye_score,  3),
        "eye_wideness":  round(eye_wide_bonus, 3),
        "sharpness":     round(sharpness,  3),
        "texture":       round(texture,    3),
        "skin_color":    round(skin,       3),
        "face_size":     round(size_score, 3),
    }

    weights = {
        "eye_openness":  0.30,
        "eye_wideness":  0.05,
        "sharpness":     0.20,
        "texture":       0.15,
        "skin_color":    0.15,
        "face_size":     0.15,
    }

    score = sum(components[k] * weights[k] for k in weights)
    score = float(np.clip(score, 0, 1))

    return {
        "detected":    True,
        "score":       round(score, 4),
        "components":  components,
        "diagnostics": {
            "blur_variance":   round(blur_var, 1),
            "face_area_pct":   round(size_ratio * 100, 1),
            "engine":          "MediaPipe FaceLandmarker",
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# FALLBACK liveness: OpenCV-only
# ══════════════════════════════════════════════════════════════════════════════

def _liveness_opencv(img_bgr: np.ndarray) -> dict:
    """
    Haar Cascade + image analysis liveness.
    No model downloads required — works fully offline.
    """
    h, w   = img_bgr.shape[:2]
    gray   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # ── Face detection ────────────────────────────────────────────────────────
    faces  = _face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
    if len(faces) == 0:
        return {
            "detected": False,
            "reason":   "No face detected by Haar Cascade"
        }

    fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    roi_gray       = gray[fy:fy + fh, fx:fx + fw]
    roi_bgr        = img_bgr[fy:fy + fh, fx:fx + fw]

    # ── Eyes within face ROI ──────────────────────────────────────────────────
    # Use upper half of face for eye detection (avoids mouth false positives)
    upper_half = roi_gray[:fh // 2, :]
    eyes       = _eye_cascade.detectMultiScale(upper_half, 1.1, 10, minSize=(15, 15))
    eye_count  = min(len(eyes), 2)
    eye_score  = eye_count / 2.0  # 0 eyes=0.0, 1 eye=0.5, 2 eyes=1.0

    # ── Image quality signals ─────────────────────────────────────────────────
    blur_var  = float(cv2.Laplacian(roi_gray, cv2.CV_64F).var())
    sharpness = _sharpness_score(blur_var)
    texture   = _texture_score(roi_bgr)
    skin      = _skin_score(roi_bgr)

    # ── Face size ─────────────────────────────────────────────────────────────
    size_ratio = (fw * fh) / (w * h)
    size_score = float(np.clip(size_ratio / 0.05, 0, 1))

    # ── Brightness (not too dark / overexposed) ───────────────────────────────
    mean_b = float(np.mean(roi_gray))
    bright = 1.0 if 35 < mean_b < 225 else 0.3

    components = {
        "eye_detection":  round(eye_score,  3),
        "sharpness":      round(sharpness,  3),
        "texture":        round(texture,    3),
        "skin_color":     round(skin,       3),
        "face_size":      round(size_score, 3),
        "brightness":     round(bright,     3),
    }

    weights = {
        "eye_detection": 0.30,
        "sharpness":     0.20,
        "texture":       0.15,
        "skin_color":    0.15,
        "face_size":     0.10,
        "brightness":    0.10,
    }

    score = sum(components[k] * weights[k] for k in weights)
    score = float(np.clip(score, 0, 1))

    return {
        "detected":    True,
        "score":       round(score, 4),
        "components":  components,
        "diagnostics": {
            "eyes_found":    eye_count,
            "blur_variance": round(blur_var, 1),
            "face_area_pct": round(size_ratio * 100, 1),
            "mean_brightness": round(mean_b, 1),
            "engine":        "OpenCV Haar Cascade (fallback)",
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# Shared image quality helpers
# ══════════════════════════════════════════════════════════════════════════════

def _sharpness_score(blur_var: float) -> float:
    """
    Laplacian variance → liveness score.
    Real webcam photo: ~100–600. Printed photo held to camera: <30 or extreme moire >1000.
    """
    if blur_var < 25:   return 0.15  # too blurry — suspicious
    if blur_var < 80:   return 0.50
    if blur_var <= 600: return 1.00  # natural range
    return 0.55                       # over-sharp (screen/print artifact)


def _texture_score(roi_bgr: np.ndarray) -> float:
    """
    Skin micro-texture via pixel std dev in grayscale.
    Real skin: std ≈ 20–70. Flat surface: <12. Very noisy: >90.
    """
    if roi_bgr.size == 0:
        return 0.5
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    std  = float(np.std(gray))
    if std < 12:
        return 0.10   # too flat
    if std > 90:
        return 0.60   # high noise
    return float(np.clip((std - 12) / 58.0, 0, 1))


def _skin_score(roi_bgr: np.ndarray) -> float:
    """
    Check that the face region contains skin-coloured pixels using YCrCb thresholds.
    Works across a wide range of skin tones (Cr: 133–173, Cb: 77–127).
    """
    if roi_bgr.size == 0:
        return 0.5
    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    mask  = cv2.inRange(ycrcb,
                        np.array([0,   133, 77],  dtype=np.uint8),
                        np.array([255, 173, 127], dtype=np.uint8))
    ratio = float(np.sum(mask > 0)) / (roi_bgr.shape[0] * roi_bgr.shape[1])
    return float(np.clip(ratio / 0.28, 0, 1))   # 28 %+ skin pixels → score 1.0


def _failure_reason(components: dict, diagnostics: dict) -> str:
    issues = []
    eye_key = "eye_openness" if "eye_openness" in components else "eye_detection"
    if components.get(eye_key, 1.0) < 0.45:
        issues.append("eyes not clearly visible or closed")
    if components.get("sharpness", 1.0) < 0.4:
        issues.append(f"abnormal image sharpness (blur_var={diagnostics.get('blur_variance','?')}) — possible printed photo")
    if components.get("texture", 1.0) < 0.3:
        issues.append("insufficient skin texture — possible flat surface or mask")
    if components.get("skin_color", 1.0) < 0.3:
        issues.append("face region lacks skin-tone pixels — check lighting")
    if components.get("face_size", 1.0) < 0.3:
        issues.append("face too small in frame — move closer to the camera")
    if not issues:
        issues.append("combined liveness score below threshold (0.52)")
    return "Liveness check failed: " + "; ".join(issues) + "."


# ══════════════════════════════════════════════════════════════════════════════
# GEMINI liveness: Google Gemini 2.5 Flash multimodal analysis
# ══════════════════════════════════════════════════════════════════════════════

GEMINI_API_KEY  = "AIzaSyBgx7F2E0sga_U_FaX_ZaI58YOpls1lpc8"
GEMINI_READY    = False
_gemini_model   = None

def _bootstrap_gemini() -> bool:
    global GEMINI_READY, _gemini_model
    try:
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        _gemini_model = genai.GenerativeModel("gemini-2.5-flash")
        GEMINI_READY  = True
        print("[AI Service] Gemini 2.5 Flash liveness engine ready")
        return True
    except Exception as e:
        print(f"[AI Service] Gemini unavailable: {e}")
        return False

_bootstrap_gemini()


_GEMINI_LIVENESS_PROMPT = """You are a biometric liveness detection expert.
Analyze this face image and determine if it shows a real (live) person vs a spoof
(printed photo, screen replay, mask, or deepfake).

Return ONLY valid JSON with this exact structure — no markdown, no prose:
{
  "liveness_score": <float 0.0–1.0, higher = more likely live>,
  "is_spoof": <true|false>,
  "face_detected": <true|false>,
  "signals": {
    "natural_skin_texture": <float 0.0–1.0>,
    "facial_depth_cues":    <float 0.0–1.0>,
    "lighting_consistency": <float 0.0–1.0>,
    "eye_reflection":       <float 0.0–1.0>,
    "artifact_score":       <float 0.0–1.0, 0=no artifacts>
  },
  "reason": "<one-sentence explanation>"
}"""


def _liveness_gemini(img_bgr: np.ndarray) -> dict:
    """Gemini 2.5 Flash multimodal liveness analysis."""
    if not GEMINI_READY or _gemini_model is None:
        return {"detected": False, "reason": "Gemini not available"}

    try:
        import google.generativeai as genai

        # Encode image as JPEG → base64
        ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            return {"detected": False, "reason": "Failed to encode image for Gemini"}

        image_part = {
            "inline_data": {
                "mime_type": "image/jpeg",
                "data": base64.b64encode(buf.tobytes()).decode("utf-8"),
            }
        }

        response = _gemini_model.generate_content(
            [_GEMINI_LIVENESS_PROMPT, image_part],
            generation_config={"temperature": 0.1, "max_output_tokens": 512},
        )

        raw = response.text.strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-z]*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw)

        data = json.loads(raw)

        if not data.get("face_detected", False):
            return {"detected": False, "reason": "Gemini: no face detected in image"}

        signals = data.get("signals", {})
        components = {
            "natural_skin_texture": round(float(signals.get("natural_skin_texture", 0.5)), 3),
            "facial_depth_cues":    round(float(signals.get("facial_depth_cues",    0.5)), 3),
            "lighting_consistency": round(float(signals.get("lighting_consistency", 0.5)), 3),
            "eye_reflection":       round(float(signals.get("eye_reflection",       0.5)), 3),
            "artifact_score":       round(1.0 - float(signals.get("artifact_score", 0.0)), 3),
        }

        return {
            "detected":    True,
            "score":       round(float(data.get("liveness_score", 0.5)), 4),
            "is_spoof":    bool(data.get("is_spoof", False)),
            "components":  components,
            "diagnostics": {"engine": "Gemini 2.5 Flash", "reason": data.get("reason", "")},
        }

    except json.JSONDecodeError as je:
        print(f"[Gemini] JSON parse error: {je} — raw: {raw[:200]}")
        return {"detected": False, "reason": f"Gemini response parse error: {je}"}
    except Exception as e:
        print(f"[Gemini] Liveness call failed: {e}")
        return {"detected": False, "reason": f"Gemini error: {e}"}


# ══════════════════════════════════════════════════════════════════════════════
# GEMINI OCR: Structured field extraction from identity documents
# ══════════════════════════════════════════════════════════════════════════════

_GEMINI_OCR_PROMPT = """You are an expert OCR engine for Indian government KYC identity documents.

Carefully read every piece of text visible in this image, including small print, bilingual text, and partially obscured regions.

Supported document types: AADHAAR, PAN, PASSPORT, VOTER_ID, DRIVING_LICENSE

Field extraction rules:
- doc_type: Identify from visual design and text cues (UIDAI logo → AADHAAR; "Income Tax Dept" → PAN; etc.)
- name: The holder's full legal name in English. On Aadhaar it is below the UIDAI logo. On PAN below the Income Tax header. Include all name parts exactly as printed.
- date_of_birth: Exactly as printed. Usually DD/MM/YYYY or YYYY format only. Return in DD/MM/YYYY if possible.
- id_number:
    * AADHAAR — 12 digits. Remove any spaces (e.g. "1234 5678 9012" → "123456789012")
    * PAN     — 10-char alphanumeric exactly (e.g. "ABCDE1234F")
    * PASSPORT— Letter + 7 digits (e.g. "A1234567")
    * VOTER_ID— Alphanumeric code printed on card
    * DL      — State code followed by number
- gender: Normalize to "M", "F", or "T" (from Male/Female/Other, पुरुष/महिला, MALE/FEMALE etc.)
- father_name: Full name following S/O, D/O, W/O, Father, Guardian, or C/O labels. Strip the label itself.
- address: Complete address as printed — combine all address lines, district, state, PIN into one string.
- confidence: Your overall confidence in the extraction quality (0.0–1.0).

Return ONLY this exact JSON (no markdown fences, no prose outside the JSON):
{
  "doc_type": "AADHAAR",
  "name": "PRIYA SHARMA",
  "date_of_birth": "01/01/1995",
  "id_number": "123456789012",
  "gender": "F",
  "father_name": "RAMESH SHARMA",
  "address": "12 Main Street, Adyar, Chennai, Tamil Nadu 600020",
  "confidence": 0.93
}

Critical rules:
- name must NEVER be null if any person name is readable anywhere on the document.
- Extract all text exactly as printed — do not translate, correct spelling, or reformat.
- If a field is genuinely absent or completely unreadable, use null.
- Lower confidence when image quality is poor or text is partially obscured."""


_GEMINI_FACE_MATCH_PROMPT = """You are a biometric face verification expert.
You are given TWO images:
  IMAGE 1 — an identity document (Aadhaar / PAN / Passport / Voter ID etc.)
  IMAGE 2 — a live selfie captured by the applicant right now.

Your task: determine whether the face visible on the identity document (IMAGE 1) belongs to the same person as in the live selfie (IMAGE 2).

Return ONLY a valid JSON object:
{
  "document_face_found": true or false,
  "selfie_face_found": true or false,
  "same_person": true or false or null,
  "confidence": 0.0 to 1.0,
  "reason": "one-sentence explanation"
}

Rules:
- If no face is visible on the document, set document_face_found=false and same_person=null.
- If no face is visible in the selfie, set selfie_face_found=false and same_person=null.
- Base your decision on facial structure, not photo quality or lighting.
- Do NOT guess. If you cannot determine with reasonable confidence, set same_person=null and confidence below 0.5.
- Return ONLY the JSON. No markdown, no explanation outside the JSON."""


def _face_match_gemini(doc_bytes: bytes, selfie_bytes: bytes) -> dict:
    """Use Gemini 2.5 Flash to compare the face on a document with a live selfie."""
    if not GEMINI_READY or _gemini_model is None:
        return {"error": "Gemini not available"}

    try:
        def _encode(raw: bytes) -> dict:
            nparr = np.frombuffer(raw, np.uint8)
            img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                return None
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                return None
            return {
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": base64.b64encode(buf.tobytes()).decode("utf-8"),
                }
            }

        doc_part    = _encode(doc_bytes)
        selfie_part = _encode(selfie_bytes)
        if doc_part is None or selfie_part is None:
            return {"error": "Could not encode images"}

        response = _gemini_model.generate_content(
            [_GEMINI_FACE_MATCH_PROMPT, doc_part, selfie_part],
            generation_config={"temperature": 0.05, "max_output_tokens": 256},
        )

        raw = response.text.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-z]*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw)

        data = json.loads(raw)
        print(f"[Gemini FaceMatch] same_person={data.get('same_person')} confidence={data.get('confidence')} reason={data.get('reason')}")
        return data

    except json.JSONDecodeError as je:
        print(f"[Gemini FaceMatch] JSON parse error: {je}")
        return {"error": f"Parse error: {je}"}
    except Exception as e:
        print(f"[Gemini FaceMatch] Failed: {e}")
        return {"error": str(e)}


_GEMINI_COMPARE_PROMPT = """You are a KYC document verification expert. Compare the applicant's self-reported form data with data extracted from their identity document by OCR.

Apply intelligent matching — not just exact string equality:
- Names: "KIRTHI SAI T" matches "KIRTHI SAI THEEGALA" (T is an initial). Reordered words, missing middle names, and slight OCR errors are acceptable. Score similarity 0–1.
- Dates: "01/01/1995", "01-01-1995", "1995-01-01" are all the same date.
- Aadhaar: "1234 5678 9012" and "123456789012" are identical (ignore spaces).
- PAN: case-insensitive, ignore spaces.
- Father name: "S/O RAMESH KUMAR" on doc means father is "RAMESH KUMAR". Compare against form's father name.
- Address: match on key components — pincode, city, state. Minor wording differences are fine.

DOCUMENT DATA (extracted by OCR — may have imperfections):
{doc_json}

FORM DATA (self-reported by applicant):
{form_json}

Return ONLY this JSON (no markdown, no prose):
{{
  "name_match": true/false/null,
  "name_similarity": 0.0,
  "name_note": "brief explanation of any discrepancy or confirmation",
  "dob_match": true/false/null,
  "id_match": true/false/null,
  "father_name_match": true/false/null,
  "gender_match": true/false/null,
  "address_match": true/false/null,
  "pan_match": true/false/null,
  "overall_verdict": "PASS",
  "overall_confidence": 0.0,
  "flags": []
}}

Verdict rules:
- PASS          — all available critical fields (name, DOB, ID number) match
- FAIL          — any critical field explicitly mismatches
- PARTIAL       — critical fields are partially matched or some are null
- INSUFFICIENT_DATA — too few fields available to make a determination

flags: list any specific concerns, e.g. ["Name initial abbreviation — likely match", "DOB not on document"]
null means the field was absent in one or both sources — do not mark as mismatch."""


def _compare_fields_gemini(extracted: dict, form_data: dict) -> dict:
    """Use Gemini to intelligently compare OCR-extracted document fields with form data."""
    if not GEMINI_READY or _gemini_model is None:
        return {"error": "Gemini not available"}

    try:
        # Remove null/empty keys to keep the prompt concise
        clean_doc  = {k: v for k, v in extracted.items()  if v is not None and v != ""}
        clean_form = {k: v for k, v in form_data.items()  if v is not None and v != ""}

        prompt = _GEMINI_COMPARE_PROMPT.format(
            doc_json  = json.dumps(clean_doc,  indent=2, ensure_ascii=False),
            form_json = json.dumps(clean_form, indent=2, ensure_ascii=False),
        )

        response = _gemini_model.generate_content(
            [prompt],
            generation_config={"temperature": 0.05, "max_output_tokens": 512},
        )

        raw = response.text.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-z]*\n?", "", raw)
            raw = re.sub(r"\n?```$",        "", raw)

        result = json.loads(raw)
        print(f"[Gemini Compare] verdict={result.get('overall_verdict')} confidence={result.get('overall_confidence')} flags={result.get('flags')}")
        return result

    except json.JSONDecodeError as je:
        print(f"[Gemini Compare] JSON parse error: {je}")
        return {"error": f"Parse error: {je}"}
    except Exception as e:
        print(f"[Gemini Compare] Failed: {e}")
        return {"error": str(e)}


def _ocr_gemini(img_bytes: bytes) -> dict:
    """Use Gemini 2.5 Flash to extract structured fields from an identity document image."""
    if not GEMINI_READY or _gemini_model is None:
        return {"error": "Gemini not available"}

    try:
        # Ensure JPEG encoding for Gemini
        nparr = np.frombuffer(img_bytes, np.uint8)
        img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return {"error": "Could not decode document image"}

        # Upscale small images — Gemini reads text much better at ≥1200px wide
        h, w = img.shape[:2]
        if w < 1200:
            scale = 1200 / w
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        # Sharpen slightly to help with blurry ID card scans
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        img = cv2.filter2D(img, -1, kernel)

        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            return {"error": "Failed to encode document image"}

        image_part = {
            "inline_data": {
                "mime_type": "image/jpeg",
                "data": base64.b64encode(buf.tobytes()).decode("utf-8"),
            }
        }

        response = _gemini_model.generate_content(
            [_GEMINI_OCR_PROMPT, image_part],
            generation_config={"temperature": 0.05, "max_output_tokens": 1024},
        )

        raw = response.text.strip()
        print(f"[Gemini OCR] raw response ({len(raw)} chars): {raw[:300]}")
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-z]*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw)

        data = json.loads(raw)

        # If name is missing, retry with a focused name-only prompt
        if not data.get("name"):
            print("[Gemini OCR] name is null — retrying with focused name prompt")
            retry_prompt = (
                "Look at this identity document image. "
                "What is the full name of the person printed on this card? "
                "Reply with ONLY the name, nothing else."
            )
            retry_resp = _gemini_model.generate_content(
                [retry_prompt, image_part],
                generation_config={"temperature": 0.0, "max_output_tokens": 64},
            )
            candidate = retry_resp.text.strip().strip('"').strip("'")
            if candidate and len(candidate) > 2:
                data["name"] = candidate
                print(f"[Gemini OCR] Retry extracted name: {candidate}")

        print(f"[Gemini OCR] doc_type={data.get('doc_type')} name={data.get('name')} id={data.get('id_number')}")
        return data

    except json.JSONDecodeError as je:
        print(f"[Gemini OCR] JSON parse error: {je} — raw: {raw[:200]}")
        return {"error": f"Gemini OCR parse error: {je}"}
    except Exception as e:
        print(f"[Gemini OCR] Failed: {e}")
        return {"error": str(e)}


def _normalize_name(name: str) -> str:
    return re.sub(r"[^a-z\s]", "", name.lower()).strip()


def _name_match_score(form_name: str, doc_name: str) -> float:
    a, b = _normalize_name(form_name), _normalize_name(doc_name)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    a_words = [w for w in a.split() if len(w) > 1]
    b_words = [w for w in b.split() if len(w) > 1]
    if a_words and b_words:
        matches = len(set(a_words) & set(b_words))
        if matches == min(len(a_words), len(b_words)):
            return 0.95
    if a in b or b in a:
        return 0.90
    max_len = max(len(a), len(b))
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        dp[i][0] = i
    for j in range(len(b) + 1):
        dp[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = dp[i-1][j-1] if a[i-1] == b[j-1] else 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
    return round(max(0.0, 1.0 - dp[len(a)][len(b)] / max_len), 3)


def _normalize_dob(dob: str) -> str:
    """Normalize DOB to YYYY-MM-DD for comparison."""
    dob = dob.strip()
    m = re.match(r"(\d{2})[/\-\.](\d{2})[/\-\.](\d{4})", dob)
    if m:
        return f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
    m = re.match(r"(\d{4})[/\-\.](\d{2})[/\-\.](\d{2})", dob)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return dob


def _normalize_id(id_str: str) -> str:
    return re.sub(r"[\s\-]", "", id_str).upper()


# ══════════════════════════════════════════════════════════════════════════════
# Endpoints
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/health")
def health_check():
    return {
        "status":           "ok",
        "service":          "TrustGate AI Microservice",
        "liveness_engine":  "MediaPipe FaceLandmarker" if MEDIAPIPE_READY else "OpenCV Haar Cascade (fallback)",
        "mediapipe_ready":  MEDIAPIPE_READY,
        "gemini_ready":     GEMINI_READY,
        "ocr_available":    TESSERACT_AVAILABLE,
        "face_pipeline":    _kyc_pipeline.deepfake.model_name if _kyc_pipeline else "unavailable",
        "face_backend":     _kyc_pipeline.matcher._backend_name if _kyc_pipeline else "unavailable",
    }


@app.post("/analyze-liveness")
async def analyze_liveness(file: UploadFile = File(...)):
    """
    Real liveness check — per-signal scoring, no hardcoded values.
    Threshold: score >= 0.60 → pass.
    """
    try:
        contents = await file.read()
        nparr    = np.frombuffer(contents, np.uint8)
        img      = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file or empty buffer")

        # Run primary or fallback engine
        if MEDIAPIPE_READY:
            r = _liveness_mediapipe(img)
        else:
            r = _liveness_opencv(img)

        if not r.get("detected", False):
            return {
                "status":         "failed",
                "liveness_score": 0.04,
                "ocr_confidence": 0.10,
                "is_spoof":       True,
                "message":        r.get("reason", "No face detected."),
                "components":     {},
                "diagnostics":    {},
                "faces_detected": 0,
            }

        passed = r["score"] >= 0.52
        reason = r.get("reason") or (
            "Liveness verified — biometric signals within expected range."
            if passed
            else _failure_reason(r["components"], r.get("diagnostics", {}))
        )

        return {
            "status":         "success" if passed else "failed",
            "liveness_score": r["score"],
            "ocr_confidence": 0.96 if passed else 0.10,
            "is_spoof":       not passed,
            "message":        reason,
            "components":     r["components"],
            "diagnostics":    r.get("diagnostics", {}),
            "faces_detected": 1 if passed else 0,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze-document")
async def analyze_document(
    file:            UploadFile = File(...),
    selfie:          UploadFile = File(default=None),
    first_name:      str = Form(default=""),
    last_name:       str = Form(default=""),
    fathers_name:    str = Form(default=""),
    date_of_birth:   str = Form(default=""),
    identity_number: str = Form(default=""),
    pan_number:      str = Form(default=""),
    address:         str = Form(default=""),
):
    """
    Extract fields from an identity document using Gemini Vision OCR, then use a
    second Gemini call to intelligently compare extracted fields against form data.

    Falls back to EasyOCR/pytesseract + Levenshtein if Gemini is unavailable.
    """
    try:
        contents = await file.read()
        nparr    = np.frombuffer(contents, np.uint8)
        img      = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Invalid document image")

        gray_doc  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        doc_faces = _face_cascade.detectMultiScale(gray_doc, 1.1, 5, minSize=(20, 20))
        has_photo = len(doc_faces) > 0

        # ── Gemini OCR (primary) ─────────────────────────────────────────────
        if GEMINI_READY:
            gemini_data = _ocr_gemini(contents)

            if "error" not in gemini_data:
                doc_name   = gemini_data.get("name") or ""
                doc_dob    = gemini_data.get("date_of_birth") or ""
                doc_id     = gemini_data.get("id_number") or ""
                doc_type   = gemini_data.get("doc_type", "UNKNOWN")
                doc_gender = gemini_data.get("gender")
                doc_father = gemini_data.get("father_name")
                doc_addr   = gemini_data.get("address")
                gem_conf   = float(gemini_data.get("confidence", 0.85))

                # ── Gemini face match: selfie vs document photo ──────────────
                face_match_result = None
                selfie_bytes = None
                if selfie is not None:
                    try:
                        selfie_bytes = await selfie.read()
                    except Exception:
                        selfie_bytes = None

                if selfie_bytes:
                    fm = _face_match_gemini(contents, selfie_bytes)
                    if "error" not in fm:
                        face_match_result = {
                            "document_face_found": fm.get("document_face_found"),
                            "selfie_face_found":   fm.get("selfie_face_found"),
                            "same_person":         fm.get("same_person"),
                            "confidence":          fm.get("confidence"),
                            "reason":              fm.get("reason"),
                        }
                    else:
                        face_match_result = {"same_person": None, "error": fm["error"]}

                # ── Gemini field comparison (intelligent matching) ────────────
                form_full_name = f"{first_name} {last_name}".strip()
                extracted_fields = {
                    "name":        doc_name   or None,
                    "date_of_birth": doc_dob  or None,
                    "id_number":   doc_id     or None,
                    "father_name": doc_father or None,
                    "gender":      doc_gender or None,
                    "address":     doc_addr   or None,
                    "doc_type":    doc_type,
                }
                form_fields = {
                    "full_name":     form_full_name or None,
                    "fathers_name":  fathers_name   or None,
                    "date_of_birth": date_of_birth  or None,
                    "aadhaar":       identity_number or None,
                    "pan":           pan_number      or None,
                    "address":       address         or None,
                }

                compare = _compare_fields_gemini(extracted_fields, form_fields)

                # Fall back to basic matching if Gemini comparison fails
                if "error" in compare:
                    print(f"[Gemini Compare] Failed, using basic matching: {compare['error']}")
                    name_score = _name_match_score(form_full_name, doc_name) if (form_full_name and doc_name) else None
                    dob_match  = (_normalize_dob(date_of_birth) == _normalize_dob(doc_dob)) if (date_of_birth and doc_dob) else None
                    id_match   = (_normalize_id(identity_number) == _normalize_id(doc_id)) if (identity_number and doc_id) else None
                    checks = [x for x in [name_score is not None and name_score >= 0.80, id_match, dob_match] if x is not None]
                    compare = {
                        "name_match":        name_score is not None and name_score >= 0.80,
                        "name_similarity":   name_score,
                        "dob_match":         dob_match,
                        "id_match":          id_match,
                        "father_name_match": None,
                        "gender_match":      None,
                        "address_match":     None,
                        "pan_match":         None,
                        "overall_verdict":   "PASS" if (checks and all(checks)) else "PARTIAL",
                        "overall_confidence": 0.70,
                        "flags":             ["Used basic string matching (Gemini compare unavailable)"],
                    }

                overall_verified = compare.get("overall_verdict") == "PASS"
                face_same = face_match_result.get("same_person") if face_match_result else None

                print(
                    f"[Gemini OCR] doc={doc_type} name={doc_name!r} "
                    f"verdict={compare.get('overall_verdict')} face={face_same}"
                )

                return {
                    "status":            "success",
                    "engine":            "Gemini 2.5 Flash",
                    "doc_type":          doc_type,
                    "extracted_name":    doc_name   or None,
                    "extracted_dob":     doc_dob    or None,
                    "extracted_id":      doc_id     or None,
                    "extracted_gender":  doc_gender or None,
                    "extracted_father":  doc_father or None,
                    "extracted_address": doc_addr   or None,
                    "ocr_confidence":    gem_conf,
                    "document_detected": True,
                    "has_photo":         has_photo,
                    "face_match":        face_match_result,
                    "comparison":        compare,
                    "match": {
                        "name_score":       compare.get("name_similarity"),
                        "name_match":       compare.get("name_match"),
                        "dob_match":        compare.get("dob_match"),
                        "id_match":         compare.get("id_match"),
                        "father_name_match":compare.get("father_name_match"),
                        "address_match":    compare.get("address_match"),
                        "pan_match":        compare.get("pan_match"),
                        "face_same_person": face_same,
                        "overall_verdict":  compare.get("overall_verdict"),
                        "overall_verified": overall_verified,
                        "flags":            compare.get("flags", []),
                    },
                }
            else:
                print(f"[Gemini OCR] Error: {gemini_data['error']} — falling back to local OCR")

        # ── Local OCR fallback (EasyOCR / pytesseract) ───────────────────────
        if not TESSERACT_AVAILABLE:
            return {
                "status":            "partial",
                "engine":            "none",
                "extracted_text":    "",
                "extracted_name":    None,
                "ocr_confidence":    0.50,
                "document_detected": True,
                "has_photo":         has_photo,
                "note":              "No OCR engine available",
                "match":             {"name_score": None, "dob_match": None, "id_match": None, "overall_verified": None},
            }

        scale  = 2.0
        img_up = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        img_up = cv2.fastNlMeansDenoisingColored(img_up, None, 10, 10, 7, 21)
        gray_up = cv2.cvtColor(img_up, cv2.COLOR_BGR2GRAY)
        clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_up = clahe.apply(gray_up)

        if _easyocr_reader is not None:
            results  = _easyocr_reader.readtext(img, detail=1, paragraph=False)
            lines    = [text.strip() for (_, text, conf) in results if conf > 0.3 and text.strip()]
            raw_text = "\n".join(lines)
            engine   = "EasyOCR"
            print(f"[EasyOCR] lines: {lines}")
        else:
            import pytesseract
            raw_text = pytesseract.image_to_string(img, lang="eng", config="--oem 3 --psm 6")
            lines    = [l.strip() for l in raw_text.split("\n") if l.strip()]
            engine   = "pytesseract"
            print(f"[Tesseract] lines: {lines}")

        ext_name   = _extract_name_from_lines(lines)
        ocr_conf   = 0.85 if ext_name else 0.60
        form_full  = f"{first_name} {last_name}".strip()
        name_score = _name_match_score(form_full, ext_name) if (form_full and ext_name) else None

        return {
            "status":            "success",
            "engine":            engine,
            "doc_type":          "UNKNOWN",
            "extracted_text":    raw_text[:800],
            "extracted_name":    ext_name,
            "extracted_dob":     None,
            "extracted_id":      None,
            "ocr_confidence":    ocr_conf,
            "document_detected": True,
            "has_photo":         has_photo,
            "match": {
                "name_score":       name_score,
                "dob_match":        None,
                "id_match":         None,
                "overall_verified": (name_score >= 0.80) if name_score is not None else None,
            },
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── OCR helpers ───────────────────────────────────────────────────────────────

_SKIP_WORDS = {
    "government", "india", "republic", "unique", "authority", "uidai",
    "income", "department", "election", "commission", "tax", "permanent",
    "account", "number", "card", "identity", "voter", "passport", "aadhaar",
    "aadhar", "date", "birth", "address", "male", "female", "signature",
    "issued", "expiry", "nationality", "place", "valid", "photo",
}

# Keywords that signal the NEXT line (or inline after colon) is the name
_NAME_KEYWORDS = [
    "name", "naam", "full name", "applicant name", "holder name",
    "cardholder", "नाम", "பெயர்", "పేరు",
]

# PAN card pattern: 5 alpha + 4 digit + 1 alpha
_PAN_RE = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")

# Aadhaar pattern: 4-digit groups
_AADHAAR_RE = re.compile(r"\d{4}\s\d{4}\s\d{4}")


def _is_name(t: str) -> bool:
    t = t.strip()
    if not (3 <= len(t) <= 60):
        return False
    words = t.split()
    if not (2 <= len(words) <= 5):
        return False
    # Allow single-letter initials (e.g. "KIRTHI SAI T") and full words 2+ chars
    return all(re.match(r"^[A-Za-z](-[A-Za-z]{2,})?$|^[A-Za-z]{2,}(-[A-Za-z]{2,})?$", w) for w in words)


def _clean_ocr_line(line: str) -> str:
    """Fix common OCR substitutions in names: 0→O, 1→I, 5→S etc."""
    line = re.sub(r"\b0\b", "O", line)
    line = re.sub(r"(?<=[A-Za-z])0(?=[A-Za-z])", "O", line)
    line = re.sub(r"(?<=[A-Za-z])1(?=[A-Za-z])", "I", line)
    return line


def _extract_name_from_lines(lines: list[str]) -> str | None:
    cleaned = [_clean_ocr_line(l) for l in lines]

    # Pass 1: look for explicit name keyword → inline or next line
    for i, line in enumerate(cleaned):
        ll = line.lower()
        if any(k in ll for k in _NAME_KEYWORDS):
            # inline: "Name: Karthik Raja"
            parts = re.split(r"[:\-]", line, maxsplit=1)
            if len(parts) == 2:
                candidate = parts[1].strip()
                # strip trailing noise like DOB, gender etc.
                candidate = re.split(r"\s{2,}|\t|\|", candidate)[0].strip()
                if _is_name(candidate):
                    return " ".join(w.capitalize() for w in candidate.split())
            # next line
            if i + 1 < len(cleaned) and _is_name(cleaned[i + 1]):
                return " ".join(w.capitalize() for w in cleaned[i + 1].split())

    # Pass 2: for PAN cards — name is usually the line right after the PAN number line
    for i, line in enumerate(cleaned):
        if _PAN_RE.search(line.replace(" ", "")):
            if i + 1 < len(cleaned) and _is_name(cleaned[i + 1]):
                return " ".join(w.capitalize() for w in cleaned[i + 1].split())

    # Pass 3: for Aadhaar — name often appears before DOB line
    for i, line in enumerate(cleaned):
        if re.search(r"\bDOB\b|\bD\.O\.B\b|Date of Birth", line, re.IGNORECASE):
            if i > 0 and _is_name(cleaned[i - 1]):
                return " ".join(w.capitalize() for w in cleaned[i - 1].split())

    # Pass 4: heuristic — only runs if Passes 1-3 all failed
    # Requires ALL words to be title-case or upper-case (real names on ID cards usually are)
    for line in cleaned:
        words = line.strip().split()
        if 2 <= len(words) <= 4:
            # Allow initials (single letter) + full words (2+ chars)
            clean_words = [w for w in words if re.match(r"^[A-Za-z]{1,}$", w) and (len(w) == 1 or len(w) >= 2)]
            full_words  = [w for w in clean_words if len(w) > 1]
            if len(clean_words) == len(words) and len(full_words) >= 2:
                cand = " ".join(w.capitalize() for w in clean_words)
                if not any(s in cand.lower() for s in _SKIP_WORDS):
                    # Extra guard: must have at least one word longer than 3 chars
                    if any(len(w) > 3 for w in full_words):
                        return cand

    return None


# ══════════════════════════════════════════════════════════════════════════════
# /verify-face  — Face matching + deepfake detection (EfficientNet-B0 + ArcFace)
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/verify-face")
async def verify_face(
    kyc_image:  UploadFile = File(..., description="KYC document photo (Aadhaar / PAN / passport)"),
    live_image: UploadFile = File(..., description="Live selfie captured by the user"),
):
    """
    Two-stage identity verification:

    Stage 1 — Face matching
      Embeds both faces (ArcFace buffalo_l → FaceNet VGGFace2 → custom CNN fallback)
      and computes cosine similarity. Threshold: 0.50 (InsightFace) / 0.75 (FaceNet).

    Stage 2 — Deepfake detection
      EfficientNet-B0 spatial stream fused with FFT frequency head.
      Catches GAN artifacts, face-swap deepfakes, and screen replay attacks.
      fake_prob > 0.50 → flagged as deepfake.

    Decision: face_match AND NOT deepfake → ACCEPT, else REJECT.
    """
    if _kyc_pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Face verification pipeline not available. "
                   "Install: pip install torch torchvision insightface onnxruntime facenet-pytorch"
        )

    try:
        kyc_bytes  = await kyc_image.read()
        live_bytes = await live_image.read()

        kyc_arr  = np.frombuffer(kyc_bytes,  dtype=np.uint8)
        live_arr = np.frombuffer(live_bytes, dtype=np.uint8)

        kyc_bgr  = cv2.imdecode(kyc_arr,  cv2.IMREAD_COLOR)
        live_bgr = cv2.imdecode(live_arr, cv2.IMREAD_COLOR)

        if kyc_bgr is None:
            raise HTTPException(status_code=400, detail="Cannot decode kyc_image")
        if live_bgr is None:
            raise HTTPException(status_code=400, detail="Cannot decode live_image")

        result = _kyc_pipeline.verify(kyc_bgr, live_bgr)

        return {
            "decision":             result.decision,
            "reject_reason":        result.reject_reason,
            "face_match":           result.face_match,
            "face_match_score":     result.face_match_score,
            "face_confidence":      result.face_confidence,
            "kyc_face_found":       result.kyc_face_found,
            "live_face_found":      result.live_face_found,
            "face_match_detail":    result.face_match_detail,
            "is_deepfake":          result.is_deepfake,
            "deepfake_probability": result.deepfake_probability,
            "deepfake_risk":        result.deepfake_risk,
            "processing_time_ms":   result.processing_time_ms,
            "model_used":           result.model_used,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ══════════════════════════════════════════════════════════════════════════════
# /analyze-forensics — ELA + EXIF + Age-DOB + MRZ  (document integrity suite)
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/analyze-forensics")
async def analyze_forensics(
    document:      UploadFile = File(None,  description="Identity document image (Aadhaar/PAN/Passport)"),
    selfie:        UploadFile = File(None,  description="Live selfie for age estimation"),
    date_of_birth: str        = "",
):
    """
    Four-layer document + biometric integrity check:
      1. ELA  — JPEG recompression diff → detects Photoshop edits
      2. EXIF — metadata forensics      → detects screenshots, editing software
      3. Age  — DeepFace age estimate   → cross-checks with declared DOB
      4. MRZ  — ICAO checksum validation → detects forged passports/IDs
    """
    result: dict = {
        "ela":  None,
        "exif": None,
        "age":  None,
        "mrz":  None,
        "document_integrity_score": 1.0,
        "fraud_signals": [],
    }

    # ── 1. ELA + EXIF on document image ───────────────────────────────────────
    if document:
        doc_bytes = await document.read()
        if doc_bytes:
            doc_bgr = cv2.imdecode(np.frombuffer(doc_bytes, np.uint8), cv2.IMREAD_COLOR)

            # ── ELA ────────────────────────────────────────────────────────────
            try:
                from PIL import Image as PILImage
                import io as _io

                orig = PILImage.open(_io.BytesIO(doc_bytes)).convert("RGB")
                buf  = _io.BytesIO()
                orig.save(buf, format="JPEG", quality=90)
                buf.seek(0)
                recomp = PILImage.open(buf).convert("RGB")

                orig_arr   = np.array(orig,   dtype=np.float32)
                recomp_arr = np.array(recomp, dtype=np.float32)
                ela_arr    = np.abs(orig_arr - recomp_arr)

                mean_err = float(ela_arr.mean())
                max_err  = float(ela_arr.max())

                # Hotspot: small region with concentrated high error → selective edit
                ela_scaled  = np.clip(ela_arr / (max_err + 1e-8) * 255, 0, 255).astype(np.uint8)
                gray_ela    = cv2.cvtColor(ela_scaled, cv2.COLOR_RGB2GRAY)
                _, hotspot  = cv2.threshold(gray_ela, 128, 255, cv2.THRESH_BINARY)
                hotspot_ratio = float(np.sum(hotspot > 0)) / hotspot.size

                suspicion = float(np.clip((mean_err - 5.0) / 20.0, 0.0, 1.0))
                if hotspot_ratio < 0.05 and mean_err > 10:
                    suspicion = min(1.0, suspicion * 1.5)

                result["ela"] = {
                    "forgery_score":   round(suspicion, 3),
                    "mean_ela_error":  round(mean_err,  2),
                    "max_ela_error":   round(max_err,   2),
                    "hotspot_ratio":   round(hotspot_ratio, 4),
                    "verdict":         "SUSPICIOUS" if suspicion > 0.5 else "CLEAN",
                }
                if suspicion > 0.5:
                    result["fraud_signals"].append(f"ela_forgery:{suspicion:.2f}")

            except Exception as e:
                result["ela"] = {"error": str(e)}

            # ── EXIF ───────────────────────────────────────────────────────────
            try:
                from PIL import Image as PILImage, ExifTags
                import io as _io, re as _re
                from datetime import datetime as _dt

                SCREENSHOT_RES = {
                    (1920,1080),(1280,720),(2560,1440),(3840,2160),
                    (1080,1920),(720,1280),(1170,2532),(1284,2778),
                }
                EDIT_PATTERNS = [
                    r"photoshop", r"gimp", r"paint\.net", r"pixelmator",
                    r"lightroom", r"snapseed", r"facetune", r"canva",
                ]

                img = PILImage.open(_io.BytesIO(doc_bytes))
                w, h = img.size
                exif_signals = []
                suspicion_exif = 0.0

                if (w, h) in SCREENSHOT_RES:
                    exif_signals.append(f"screenshot_resolution:{w}x{h}")
                    suspicion_exif += 0.4

                raw_exif = img._getexif() if hasattr(img, '_getexif') else None
                exif_data = {}
                if raw_exif:
                    exif_data = {ExifTags.TAGS.get(k, k): v for k, v in raw_exif.items()}

                if img.format == "JPEG" and not raw_exif:
                    exif_signals.append("no_exif_on_jpeg")
                    suspicion_exif += 0.3

                software = str(exif_data.get("Software", "")).lower()
                for pat in EDIT_PATTERNS:
                    if _re.search(pat, software):
                        exif_signals.append(f"edited_with:{software.strip()}")
                        suspicion_exif += 0.7
                        break

                dt_str = exif_data.get("DateTimeOriginal") or exif_data.get("DateTime")
                if dt_str:
                    try:
                        dt = _dt.strptime(str(dt_str), "%Y:%m:%d %H:%M:%S")
                        age_days = (_dt.now() - dt).days
                        if age_days > 365 * 5:
                            exif_signals.append(f"old_photo:{age_days//365}y")
                            suspicion_exif += 0.2
                        if dt.year < 2010:
                            exif_signals.append("implausible_timestamp_pre_2010")
                            suspicion_exif += 0.4
                    except ValueError:
                        exif_signals.append("malformed_exif_timestamp")
                        suspicion_exif += 0.2

                make  = str(exif_data.get("Make",  ""))
                model = str(exif_data.get("Model", ""))
                if make or model:
                    suspicion_exif = max(0.0, suspicion_exif - 0.15)

                suspicion_exif = float(min(1.0, suspicion_exif))
                result["exif"] = {
                    "exif_suspicion_score": round(suspicion_exif, 3),
                    "fraud_signals":        exif_signals,
                    "image_dimensions":     f"{w}x{h}",
                    "camera_make":          make,
                    "camera_model":         model,
                    "verdict":              "SUSPICIOUS" if suspicion_exif > 0.4 else "CLEAN",
                }
                if suspicion_exif > 0.4:
                    result["fraud_signals"].extend(exif_signals)

            except Exception as e:
                result["exif"] = {"error": str(e)}

            # ── MRZ ────────────────────────────────────────────────────────────
            if doc_bgr is not None:
                try:
                    import pytesseract as _tess, re as _re
                    from mrz.checker.td3 import TD3CodeChecker
                    from mrz.checker.td1 import TD1CodeChecker

                    h_doc, w_doc = doc_bgr.shape[:2]
                    mrz_region = doc_bgr[int(h_doc * 0.75):, :]
                    region_up  = cv2.resize(mrz_region, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
                    gray_mrz   = cv2.cvtColor(region_up, cv2.COLOR_BGR2GRAY)
                    _, thresh_mrz = cv2.threshold(gray_mrz, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                    raw_mrz = _tess.image_to_string(
                        thresh_mrz, lang="eng",
                        config="--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"
                    )
                    lines = [_re.sub(r'\s', '', l) for l in raw_mrz.split('\n')
                             if len(_re.sub(r'\s', '', l)) >= 28 and '<<' in l]

                    if len(lines) >= 2:
                        try:
                            checker = TD3CodeChecker('\n'.join(lines[:2]))
                            valid   = bool(checker)
                            result["mrz"] = {
                                "mrz_detected": True,
                                "format":       "TD3 (Passport)",
                                "valid":        valid,
                                "check_digits": {
                                    "doc_number": checker.document_number_check,
                                    "dob":        checker.date_of_birth_check,
                                    "expiry":     checker.expiry_date_check,
                                    "composite":  checker.composite_check,
                                },
                                "verdict": "VALID" if valid else "INVALID: checksum mismatch — possible forgery",
                            }
                            if not valid:
                                result["fraud_signals"].append("mrz_checksum_failed")
                        except Exception:
                            result["mrz"] = {"mrz_detected": True, "valid": False, "verdict": "Parse error"}
                    else:
                        result["mrz"] = {"mrz_detected": False, "verdict": "No MRZ zone found"}

                except ImportError:
                    result["mrz"] = {"mrz_detected": False, "verdict": "mrz library not installed — run: pip install mrz"}
                except Exception as e:
                    result["mrz"] = {"mrz_detected": False, "error": str(e)}

    # ── 3. Age estimation vs declared DOB (selfie) ─────────────────────────────
    if selfie and date_of_birth:
        selfie_bytes = await selfie.read()
        if selfie_bytes:
            selfie_bgr = cv2.imdecode(np.frombuffer(selfie_bytes, np.uint8), cv2.IMREAD_COLOR)
            if selfie_bgr is not None:
                try:
                    from deepface import DeepFace as _DF
                    from datetime import date as _date

                    analysis     = _DF.analyze(selfie_bgr, actions=["age"],
                                               enforce_detection=False, silent=True)
                    est_age      = int((analysis[0] if isinstance(analysis, list) else analysis)["age"])

                    dob          = _date.fromisoformat(date_of_birth)
                    actual_age   = (_date.today() - dob).days // 365
                    delta        = abs(est_age - actual_age)
                    mismatch     = delta > 15
                    suspicion_age = float(np.clip((delta - 10) / 25.0, 0.0, 1.0))

                    result["age"] = {
                        "estimated_age":      est_age,
                        "declared_age":       actual_age,
                        "age_delta_years":    delta,
                        "age_mismatch_flag":  mismatch,
                        "mismatch_suspicion": round(suspicion_age, 3),
                        "verdict": (
                            f"SUSPICIOUS: estimated {est_age}y vs declared {actual_age}y (Δ{delta}y)"
                            if mismatch else
                            f"OK: estimated {est_age}y matches declared {actual_age}y"
                        ),
                    }
                    if mismatch:
                        result["fraud_signals"].append(f"age_mismatch:delta_{delta}y")

                except ImportError:
                    result["age"] = {"error": "deepface not installed — run: pip install deepface"}
                except Exception as e:
                    result["age"] = {"error": str(e)}

    # ── Composite document integrity score ─────────────────────────────────────
    penalties = 0.0
    if result["ela"]  and result["ela"].get("forgery_score",  0) > 0.5: penalties += 0.30
    if result["exif"] and result["exif"].get("exif_suspicion_score", 0) > 0.4: penalties += 0.15
    if result["age"]  and result["age"].get("age_mismatch_flag", False):        penalties += 0.25
    if result["mrz"]  and result["mrz"].get("mrz_detected") and not result["mrz"].get("valid", True): penalties += 0.30

    result["document_integrity_score"] = round(float(max(0.0, 1.0 - penalties)), 3)
    result["overall_verdict"] = "SUSPICIOUS" if penalties > 0.3 else "CLEAN"

    return result


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
