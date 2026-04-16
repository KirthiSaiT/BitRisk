"""
Face Matching Engine
====================
Compares a LIVE captured photo against a stored KYC document photo.

Backend priority:
  1. InsightFace  (ArcFace / buffalo_l — VGGFace2 + MS1M, 512-d)   ← best
  2. facenet-pytorch InceptionResnetV1 (VGGFace2, 512-d)             ← good
  3. Custom FaceEmbeddingNet with random weights                      ← REJECT-only safe mode

Pipeline per image:
  1. Detect face bounding box (InsightFace SCRFD / OpenCV Haar fallback)
  2. Align + embed face  (ArcFace / FaceNet / custom)
  3. Cosine similarity between embeddings → MATCH / NO MATCH

Returns:
  {
    "match":         True / False,
    "score":         0.0 – 1.0,    (cosine similarity, shifted to [0,1])
    "confidence":    "HIGH" / "MEDIUM" / "LOW",
    "liveness_hint": str,
  }
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
#  Backend tag
# ─────────────────────────────────────────────
BACKEND_INSIGHTFACE = "InsightFace-ArcFace-buffalo_l"
BACKEND_FACENET     = "FaceNet-InceptionResnetV1-VGGFace2"
BACKEND_CUSTOM      = "CustomCNN-RandomWeights-UNSAFE"

# ─────────────────────────────────────────────
#  Per-backend thresholds (cosine sim, [0,1])
#  InsightFace ArcFace embeddings sit higher
#  than FaceNet on same-person pairs.
# ─────────────────────────────────────────────
THRESHOLDS = {
    BACKEND_INSIGHTFACE: dict(match=0.50, high=0.65, low=0.35),
    BACKEND_FACENET:     dict(match=0.75, high=0.88, low=0.60),
    BACKEND_CUSTOM:      dict(match=9.99, high=9.99, low=9.99),   # never matches
}


# ═══════════════════════════════════════════════════════
#  1.  Compact FaceNet-style Embedding Network (fallback)
# ═══════════════════════════════════════════════════════
class InceptionBlock(nn.Module):
    """Mini inception block for multi-scale face feature extraction."""
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        mid = out_c // 4
        self.b1 = nn.Sequential(nn.Conv2d(in_c, mid, 1), nn.BatchNorm2d(mid), nn.ReLU())
        self.b3 = nn.Sequential(nn.Conv2d(in_c, mid, 1), nn.BatchNorm2d(mid), nn.ReLU(),
                                 nn.Conv2d(mid, mid, 3, padding=1), nn.BatchNorm2d(mid), nn.ReLU())
        self.b5 = nn.Sequential(nn.Conv2d(in_c, mid, 1), nn.BatchNorm2d(mid), nn.ReLU(),
                                 nn.Conv2d(mid, mid, 5, padding=2), nn.BatchNorm2d(mid), nn.ReLU())
        self.bp = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1),
                                 nn.Conv2d(in_c, mid, 1), nn.BatchNorm2d(mid), nn.ReLU())

    def forward(self, x):
        return torch.cat([self.b1(x), self.b3(x), self.b5(x), self.bp(x)], dim=1)


class FaceEmbeddingNet(nn.Module):
    """
    Lightweight FaceNet-style network.
    Input : (B, 3, 160, 160)
    Output: (B, 512)  – unit sphere
    """
    def __init__(self, emb_dim: int = 512):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3,  32, 3, stride=2, padding=1, bias=False),  # 80
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),  # 40
            nn.BatchNorm2d(64), nn.ReLU(),
        )
        self.inc1  = InceptionBlock(64,  128)
        self.pool1 = nn.MaxPool2d(2)
        self.inc2  = InceptionBlock(128, 256)
        self.pool2 = nn.MaxPool2d(2)
        self.inc3  = InceptionBlock(256, 256)
        self.head  = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.pool1(self.inc1(x))
        x = self.pool2(self.inc2(x))
        x = self.inc3(x)
        x = self.head(x)
        return F.normalize(x, p=2, dim=1)


# ═══════════════════════════════════════════════════════
#  2.  Face Detector (OpenCV DNN / Haar fallback)
# ═══════════════════════════════════════════════════════
class FaceDetector:
    """
    Detects a face and returns a square crop.
    Uses OpenCV DNN (Res10 SSD) with Haar Cascade as fallback.
    Used only when InsightFace is NOT available (InsightFace has its own detector).
    """
    _HAAR = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

    def __init__(self):
        self.cascade = cv2.CascadeClassifier(self._HAAR)
        prototxt    = Path("models/deploy.prototxt")
        caffemodel  = Path("models/res10_300x300_ssd_iter_140000.caffemodel")
        self.dnn_net = None
        if prototxt.exists() and caffemodel.exists():
            self.dnn_net = cv2.dnn.readNetFromCaffe(str(prototxt), str(caffemodel))
            log.info("FaceDetector: using OpenCV DNN (Res10)")
        else:
            log.info("FaceDetector: using Haar Cascade")

    def detect(self, img_bgr: np.ndarray) -> Optional[Tuple[int,int,int,int]]:
        if self.dnn_net is not None:
            return self._detect_dnn(img_bgr)
        return self._detect_haar(img_bgr)

    def _detect_dnn(self, img_bgr):
        h, w = img_bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(img_bgr, (300, 300)), 1.0,
            (300, 300), (104.0, 177.0, 123.0)
        )
        self.dnn_net.setInput(blob)
        dets = self.dnn_net.forward()
        best_conf, best_box = 0.0, None
        for i in range(dets.shape[2]):
            conf = float(dets[0, 0, i, 2])
            if conf > 0.5 and conf > best_conf:
                best_conf = conf
                box = dets[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)
                best_box = (x1, y1, x2 - x1, y2 - y1)
        return best_box

    def _detect_haar(self, img_bgr):
        gray  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        if len(faces) == 0:
            return None
        return max(faces, key=lambda f: f[2] * f[3])

    def crop_face(self, img_bgr: np.ndarray, margin: float = 0.20) -> Optional[np.ndarray]:
        det = self.detect(img_bgr)
        if det is None:
            return None
        x, y, w, h = det
        H, W = img_bgr.shape[:2]
        pad_x = int(w * margin);  pad_y = int(h * margin)
        x1 = max(0, x - pad_x);  y1 = max(0, y - pad_y)
        x2 = min(W, x + w + pad_x); y2 = min(H, y + h + pad_y)
        return img_bgr[y1:y2, x1:x2]


# ═══════════════════════════════════════════════════════
#  3.  Embedding backends
# ═══════════════════════════════════════════════════════

class _InsightFaceBackend:
    """
    Uses InsightFace's buffalo_l pack:
      • SCRFD face detector
      • ArcFace recognition model (trained on MS1Mv3, ~93.9% LFW)
    Embeddings are already L2-normalised 512-d vectors.
    Cosine similarity is just a dot product.
    """
    def __init__(self):
        import insightface
        from insightface.app import FaceAnalysis
        # ctx_id=-1 → CPU;  ctx_id=0 → GPU (auto-detect later)
        ctx_id = 0 if __import__('torch').cuda.is_available() else -1
        self.app = FaceAnalysis(
            name="buffalo_l",          # VGGFace2 + MS1M ArcFace
            allowed_modules=["detection", "recognition"],
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"] if ctx_id == 0
                      else ["CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))
        log.info(f"InsightFace buffalo_l loaded  (ctx_id={ctx_id})")

    def embed(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Returns L2-normalised 512-d numpy embedding, or None if no face found."""
        faces = self.app.get(img_bgr)
        if not faces:
            return None
        # pick the face with the largest bounding box
        face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
        emb  = face.normed_embedding          # already L2-normalised
        return emb.astype(np.float32)

    def crop_face(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Return a face crop for deepfake detector (uses SCRFD bbox)."""
        faces = self.app.get(img_bgr)
        if not faces:
            return None
        face  = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        H, W = img_bgr.shape[:2]
        pad_x = int((x2-x1)*0.15);  pad_y = int((y2-y1)*0.15)
        x1 = max(0, x1-pad_x);      y1 = max(0, y1-pad_y)
        x2 = min(W, x2+pad_x);      y2 = min(H, y2+pad_y)
        return img_bgr[y1:y2, x1:x2]


class _FaceNetBackend:
    """facenet-pytorch InceptionResnetV1 pretrained on VGGFace2."""
    IMG_SIZE = 160

    def __init__(self, device):
        from facenet_pytorch import InceptionResnetV1, MTCNN
        self.device = device
        self.mtcnn  = MTCNN(image_size=self.IMG_SIZE, margin=20,
                            keep_all=False, device=device)
        self.model  = InceptionResnetV1(pretrained='vggface2').eval().to(device)
        self._transform = transforms.Compose([
            transforms.Resize((self.IMG_SIZE, self.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
        log.info("FaceNet InceptionResnetV1 (VGGFace2) loaded")

    def embed(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        # Try MTCNN-aligned crop first
        face_tensor = self.mtcnn(pil)
        if face_tensor is None:
            # Fallback: resize the whole image
            face_tensor = self._transform(pil)
        face_tensor = face_tensor.unsqueeze(0).to(self.device)
        with torch.no_grad():
            emb = self.model(face_tensor)
            emb = F.normalize(emb, p=2, dim=1)
        return emb.squeeze().cpu().numpy().astype(np.float32)

    def crop_face(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Simple detector for the deepfake pipeline crop."""
        return FaceDetector().crop_face(img_bgr)


class _CustomCNNBackend:
    """Custom FaceEmbeddingNet — SAFE MODE (always returns no-match)."""
    def __init__(self, device, model_path=None):
        self.device = device
        self.model  = FaceEmbeddingNet().to(device).eval()
        self.ready  = False
        if model_path and Path(model_path).exists():
            ckpt = torch.load(model_path, map_location=device, weights_only=False)
            self.model.load_state_dict(ckpt.get("model_state", ckpt))
            self.ready = True
            log.info(f"CustomCNN loaded from {model_path}")
        else:
            log.error("No trained face model. Custom CNN running with RANDOM weights — safe-mode REJECT only.")
        self._transform = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
        self._detector = FaceDetector()

    def embed(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        if not self.ready:
            return None   # force no-match
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        t   = self._transform(pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            emb = self.model(t)
        return emb.squeeze().cpu().numpy().astype(np.float32)

    def crop_face(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        return self._detector.crop_face(img_bgr)


# ═══════════════════════════════════════════════════════
#  4.  MatchResult dataclass
# ═══════════════════════════════════════════════════════
@dataclass
class MatchResult:
    match:           bool
    score:           float          # cosine similarity [0, 1]
    confidence:      str            # HIGH / MEDIUM / LOW
    face_confidence: str            # alias kept for backwards compat
    kyc_face_found:  bool
    live_face_found: bool
    detail:          str


# ═══════════════════════════════════════════════════════
#  5.  FaceMatcher  (main public interface)
# ═══════════════════════════════════════════════════════
class FaceMatcher:
    """
    Main interface — auto-selects best available backend.

    Priority: InsightFace > facenet-pytorch > CustomCNN (safe-mode)

    Usage:
        matcher = FaceMatcher()
        result  = matcher.compare(kyc_img_bgr, live_img_bgr)
        print(result.match, result.score)
    """

    def __init__(self, model_path: Optional[str] = None,
                 device: Optional[str] = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._backend_name = BACKEND_CUSTOM
        self._thresholds   = THRESHOLDS[BACKEND_CUSTOM]

        # ── 1. Try InsightFace ──────────────────────────────────────
        try:
            self._backend      = _InsightFaceBackend()
            self._backend_name = BACKEND_INSIGHTFACE
            self._thresholds   = THRESHOLDS[BACKEND_INSIGHTFACE]
            log.info(f"[FaceMatcher] Backend: {self._backend_name}")
            return
        except Exception as e:
            log.warning(f"InsightFace not available ({e}). Trying facenet-pytorch…")

        # ── 2. Try facenet-pytorch ──────────────────────────────────
        try:
            self._backend      = _FaceNetBackend(self.device)
            self._backend_name = BACKEND_FACENET
            self._thresholds   = THRESHOLDS[BACKEND_FACENET]
            log.info(f"[FaceMatcher] Backend: {self._backend_name}")
            return
        except Exception as e:
            log.warning(f"facenet-pytorch not available ({e}). Falling back to custom CNN (SAFE MODE).")

        # ── 3. Custom CNN (safe mode) ───────────────────────────────
        self._backend = _CustomCNNBackend(self.device, model_path)
        log.error(f"[FaceMatcher] Backend: {self._backend_name} — ALWAYS REJECT")

    # ── Expose detector for deepfake pipeline use ───────────────────
    @property
    def detector(self):
        """Returns an object with a .crop_face(img_bgr) method."""
        return self._backend

    # ── Public API ──────────────────────────────────────────────────
    def compare(self, kyc_bgr: np.ndarray, live_bgr: np.ndarray) -> MatchResult:
        """
        kyc_bgr  : full KYC document image (BGR, uint8)
        live_bgr : live webcam capture (BGR, uint8)
        """
        T = self._thresholds

        # Step 1 – embed faces
        emb_kyc  = self._backend.embed(kyc_bgr)
        emb_live = self._backend.embed(live_bgr)

        kyc_found  = emb_kyc  is not None
        live_found = emb_live is not None

        if not kyc_found:
            return MatchResult(False, 0.0, "LOW", "LOW", False, live_found,
                               "No face detected in KYC document image")
        if not live_found:
            return MatchResult(False, 0.0, "LOW", "LOW", True, False,
                               "No face detected in live capture")

        # Step 2 – cosine similarity (both embeddings are L2-normalised)
        raw_cos = float(np.dot(emb_kyc, emb_live))        # in [-1, 1]
        score   = (raw_cos + 1.0) / 2.0                   # shift to [0, 1]
        score   = round(float(np.clip(score, 0.0, 1.0)), 4)

        # Step 3 – decision
        match      = score >= T["match"]
        confidence = (
            "HIGH"   if score >= T["high"] else
            "MEDIUM" if score >= T["low"]  else
            "LOW"
        )
        detail = (
            f"[{self._backend_name}] "
            f"cosine={raw_cos:.4f}  score={score:.4f} "
            f"({'≥' if match else '<'} threshold {T['match']})"
        )
        return MatchResult(match, score, confidence, confidence,
                           True, True, detail)

    # ── Utility ─────────────────────────────────────────────────────
    @staticmethod
    def load_image(path: str) -> np.ndarray:
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Cannot load image: {path}")
        return img


# ─────────────────────────────────────────────
#  Quick test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python face_matcher.py  kyc.jpg  live.jpg")
        sys.exit(0)

    kyc_path, live_path = sys.argv[1], sys.argv[2]
    matcher  = FaceMatcher()
    kyc_img  = FaceMatcher.load_image(kyc_path)
    live_img = FaceMatcher.load_image(live_path)
    result   = matcher.compare(kyc_img, live_img)

    print("\n══ Face Match Result ══════════════════")
    print(f"  Match      : {'✅ YES' if result.match else '❌ NO'}")
    print(f"  Score      : {result.score:.4f}")
    print(f"  Confidence : {result.confidence}")
    print(f"  Detail     : {result.detail}")
    print("═══════════════════════════════════════\n")
