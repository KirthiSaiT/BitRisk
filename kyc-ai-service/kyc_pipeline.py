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

from deepfake_detector import DeepfakeDetector, LightweightDeepfakeCNN
from face_matcher import FaceMatcher, MatchResult

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")


DEEPFAKE_THRESHOLD = 0.50


@dataclass
class KYCResult:
    decision:             str
    reject_reason:        str
    face_match:           bool
    face_match_score:     float
    face_confidence:      str
    kyc_face_found:       bool
    live_face_found:      bool
    face_match_detail:    str
    is_deepfake:          bool
    deepfake_probability: float
    deepfake_risk:        str
    processing_time_ms:   float
    model_used:           str

    def to_dict(self):
        return asdict(self)


class DeepfakeInference:
    _TRANSFORM_FULL = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    _TRANSFORM_LITE = transforms.Compose([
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
            ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
            state = ckpt.get("model_state", ckpt)
            self.model.load_state_dict(state)
            log.info(f"Deepfake model loaded from {model_path}")
        else:
            log.warning("No deepfake checkpoint — using uninitialised weights (untrained). "
                        "Run iob/train.py to train the model first.")

    def predict(self, face_bgr: np.ndarray) -> float:
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        t   = self.transform(pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            fake_prob = self.model.fake_probability(t)
        return float(fake_prob.item())

    @staticmethod
    def risk_label(prob: float) -> str:
        if prob < 0.25: return "LOW"
        if prob < 0.50: return "MEDIUM"
        if prob < 0.75: return "HIGH"
        return "CRITICAL"


class KYCPipeline:
    def __init__(self,
                 deepfake_model_path: Optional[str] = None,
                 face_model_path:     Optional[str] = None,
                 lightweight:         bool = False,
                 device:              Optional[str] = None):
        self.deepfake = DeepfakeInference(deepfake_model_path, lightweight, device)
        self.matcher  = FaceMatcher(face_model_path, device)

    def verify(self,
               kyc_img:  np.ndarray,
               live_img: np.ndarray) -> KYCResult:
        t0 = time.perf_counter()

        match_result: MatchResult = self.matcher.compare(kyc_img, live_img)

        live_face = self.matcher.detector.crop_face(live_img)
        if live_face is not None:
            fake_prob = self.deepfake.predict(live_face)
        else:
            fake_prob = 1.0

        is_deepfake = fake_prob > DEEPFAKE_THRESHOLD
        risk_label  = DeepfakeInference.risk_label(fake_prob)

        decision, reason = self._decide(match_result, is_deepfake, fake_prob,
                                        live_face is not None)

        elapsed_ms = (time.perf_counter() - t0) * 1000

        return KYCResult(
            decision             = decision,
            reject_reason        = reason,
            face_match           = match_result.match,
            face_match_score     = match_result.score,
            face_confidence      = match_result.confidence,
            kyc_face_found       = match_result.kyc_face_found,
            live_face_found      = match_result.live_face_found,
            face_match_detail    = match_result.detail,
            is_deepfake          = is_deepfake,
            deepfake_probability = round(fake_prob, 4),
            deepfake_risk        = risk_label,
            processing_time_ms   = round(elapsed_ms, 2),
            model_used           = self.deepfake.model_name,
        )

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
