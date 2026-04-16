"""
KYC Inference Pipeline
=======================
Combines:
  1. Face detection & matching  (live photo  ↔  KYC document)
  2. Deepfake detection         (is the live photo synthetic?)

Final Decision Logic:
  ┌───────────────────┬─────────────────┬──────────────┐
  │  Face Match       │  Deepfake?      │  Decision    │
  ├───────────────────┼─────────────────┼──────────────┤
  │  YES              │  NO  (real)     │  ✅ ACCEPT   │
  │  YES              │  YES (fake)     │  ❌ REJECT   │
  │  NO               │  any            │  ❌ REJECT   │
  └───────────────────┴─────────────────┴──────────────┘

Usage:
    pipeline = KYCPipeline()
    result   = pipeline.verify(kyc_image_path, live_image_path)
    print(result)
"""

import logging
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

# Local modules
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "models"))
sys.path.insert(0, str(Path(__file__).parent))

from deepfake_detector import DeepfakeDetector, LightweightDeepfakeCNN
from face_matcher import FaceMatcher, MatchResult

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")


# ─────────────────────────────────────────────
#  Deepfake decision threshold
# ─────────────────────────────────────────────
DEEPFAKE_THRESHOLD = 0.50   # fake_prob > 0.50 → flagged as deepfake


# ═══════════════════════════════════════════════════════
#  Result dataclass
# ═══════════════════════════════════════════════════════
@dataclass
class KYCResult:
    # ── Final verdict ──────────────────────────────────
    decision:            str          # "ACCEPT" | "REJECT"
    reject_reason:       str          # empty if ACCEPT

    # ── Face matching ──────────────────────────────────
    face_match:          bool
    face_match_score:    float        # 0.0 – 1.0
    face_confidence:     str          # HIGH / MEDIUM / LOW
    kyc_face_found:      bool
    live_face_found:     bool
    face_match_detail:   str

    # ── Deepfake detection ─────────────────────────────
    is_deepfake:         bool
    deepfake_probability: float       # 0.0 – 1.0
    deepfake_risk:       str          # LOW / MEDIUM / HIGH / CRITICAL

    # ── Meta ───────────────────────────────────────────
    processing_time_ms:  float
    model_used:          str

    def __str__(self):
        lines = [
            "╔══════════════════════════════════════════╗",
            f"║  KYC VERIFICATION:  {self.decision:<21} ║",
            "╠══════════════════════════════════════════╣",
            f"║  Face Match    : {'✅' if self.face_match else '❌'}  score={self.face_match_score:.3f}  conf={self.face_confidence:<6} ║",
            f"║  Deepfake Risk : {self.deepfake_risk:<8}  prob={self.deepfake_probability:.3f}          ║",
            f"║  Processed in  : {self.processing_time_ms:.1f} ms                   ║",
        ]
        if self.reject_reason:
            lines.append(f"║  Reason        : {self.reject_reason:<24} ║")
        lines.append("╚══════════════════════════════════════════╝")
        return "\n".join(lines)

    def to_dict(self):
        return asdict(self)


# ═══════════════════════════════════════════════════════
#  Deepfake Inference Wrapper
# ═══════════════════════════════════════════════════════
class DeepfakeInference:
    """Loads the trained DeepfakeDetector and runs inference on a single face crop."""

    _TRANSFORM_FULL  = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    _TRANSFORM_LITE  = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    def __init__(self, model_path: Optional[str] = None,
                 lightweight: bool = False,
                 device: Optional[str] = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.lightweight = lightweight

        if lightweight:
            self.model = LightweightDeepfakeCNN().to(self.device).eval()
            self.transform = self._TRANSFORM_LITE
            self.model_name = "LightweightCNN"
        else:
            self.model = DeepfakeDetector(pretrained=False).to(self.device).eval()
            self.transform = self._TRANSFORM_FULL
            self.model_name = "DeepfakeDetector-EfficientNetB0"

        if model_path and Path(model_path).exists():
            ckpt = torch.load(model_path, map_location=self.device)
            state = ckpt.get("model_state", ckpt)
            self.model.load_state_dict(state)
            log.info(f"✓ Deepfake model loaded from {model_path}")
        else:
            log.warning("No deepfake checkpoint found — using uninitialised weights. "
                        "Run models/train.py to train the model first.")

    def predict(self, face_bgr: np.ndarray) -> float:
        """
        Returns fake_probability ∈ [0, 1].
        face_bgr: BGR numpy array (face crop)
        """
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        t   = self.transform(pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            fake_prob = self.model.fake_probability(t)
        return float(fake_prob.item())

    @staticmethod
    def risk_label(prob: float) -> str:
        if prob < 0.25:  return "LOW"
        if prob < 0.50:  return "MEDIUM"
        if prob < 0.75:  return "HIGH"
        return "CRITICAL"


# ═══════════════════════════════════════════════════════
#  Main KYC Pipeline
# ═══════════════════════════════════════════════════════
class KYCPipeline:
    """
    Single entry-point for the entire KYC flow.

    Parameters
    ----------
    deepfake_model_path : path to trained .pt checkpoint
    face_model_path     : path to face embedding model checkpoint
    lightweight         : use fast/small models (CPU-friendly)
    device              : 'cuda' or 'cpu' (auto-detected if None)
    """

    def __init__(self,
                 deepfake_model_path: Optional[str] = None,
                 face_model_path:     Optional[str] = None,
                 lightweight:         bool = False,
                 device:              Optional[str] = None):

        self.deepfake = DeepfakeInference(deepfake_model_path, lightweight, device)
        self.matcher  = FaceMatcher(face_model_path, device)

    # ── Public API: accept file paths ──────────────────────────────
    def verify(self,
               kyc_path:  Union[str, np.ndarray],
               live_path: Union[str, np.ndarray]) -> KYCResult:
        """
        kyc_path  : path to KYC document image  OR BGR numpy array
        live_path : path to live capture image   OR BGR numpy array
        """
        t0 = time.perf_counter()

        kyc_img  = self._load(kyc_path)
        live_img = self._load(live_path)

        # ── Step 1: Face matching ───────────────────────────────────
        match_result: MatchResult = self.matcher.compare(kyc_img, live_img)

        # ── Step 2: Deepfake detection on the LIVE image ────────────
        live_face = self.matcher.detector.crop_face(live_img)
        if live_face is not None:
            fake_prob  = self.deepfake.predict(live_face)
        else:
            fake_prob  = 1.0   # no face → treat as spoof

        is_deepfake  = fake_prob > DEEPFAKE_THRESHOLD
        risk_label   = DeepfakeInference.risk_label(fake_prob)

        # ── Step 3: Final decision ──────────────────────────────────
        decision, reason = self._decide(match_result, is_deepfake, fake_prob,
                                        live_face is not None)

        elapsed_ms = (time.perf_counter() - t0) * 1000

        return KYCResult(
            decision            = decision,
            reject_reason       = reason,
            face_match          = match_result.match,
            face_match_score    = match_result.score,
            face_confidence     = match_result.confidence,
            kyc_face_found      = match_result.kyc_face_found,
            live_face_found     = match_result.live_face_found,
            face_match_detail   = match_result.detail,
            is_deepfake         = is_deepfake,
            deepfake_probability= round(fake_prob, 4),
            deepfake_risk       = risk_label,
            processing_time_ms  = round(elapsed_ms, 2),
            model_used          = self.deepfake.model_name,
        )

    # ── Decision Logic ──────────────────────────────────────────────
    @staticmethod
    def _decide(match: MatchResult, is_fake: bool,
                fake_prob: float, live_face_ok: bool):
        if not live_face_ok:
            return "REJECT", "No face detected in live image"
        if not match.kyc_face_found:
            return "REJECT", "No face found in KYC document"
        if is_fake:
            return "REJECT", f"Deepfake detected (prob={fake_prob:.2f})"
        if not match.match:
            return "REJECT", f"Face mismatch (score={match.score:.3f})"
        return "ACCEPT", ""

    # ── Helper ──────────────────────────────────────────────────────
    @staticmethod
    def _load(src: Union[str, np.ndarray]) -> np.ndarray:
        if isinstance(src, np.ndarray):
            return src
        img = cv2.imread(str(src))
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {src}")
        return img


# ─────────────────────────────────────────────
#  Batch verification helper
# ─────────────────────────────────────────────
def batch_verify(pipeline: KYCPipeline,
                 pairs: list,          # [(kyc_path, live_path), ...]
                 log_path: str = "verification_log.csv") -> list:
    """
    Runs the pipeline over multiple (kyc, live) pairs and saves a CSV log.
    Returns list of KYCResult objects.
    """
    import csv
    results = []
    with open(log_path, "w", newline="") as f:
        writer = None
        for kyc_p, live_p in pairs:
            try:
                r = pipeline.verify(kyc_p, live_p)
                results.append(r)
                row = r.to_dict()
                row["kyc_path"]  = kyc_p
                row["live_path"] = live_p
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
            except Exception as e:
                log.error(f"Error processing ({kyc_p}, {live_p}): {e}")
    log.info(f"Batch complete. Results saved to {log_path}")
    return results


# ─────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python kyc_pipeline.py  kyc_doc.jpg  live_photo.jpg  [--lightweight]")
        sys.exit(0)

    kyc_p   = sys.argv[1]
    live_p  = sys.argv[2]
    lite    = "--lightweight" in sys.argv

    pipeline = KYCPipeline(
        deepfake_model_path = "checkpoints/best_deepfake_model.pt",
        face_model_path     = "checkpoints/best_face_model.pt",
        lightweight         = lite,
    )
    result = pipeline.verify(kyc_p, live_p)
    print(result)
    print("\nFull JSON output:")
    import json
    print(json.dumps(result.to_dict(), indent=2))
