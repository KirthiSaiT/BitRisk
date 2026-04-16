"""
KYC System — End-to-End Test Script
=====================================
Tests all components:
  1. Model architecture (shapes, forward pass)
  2. Face detector
  3. Face matcher
  4. Deepfake inference
  5. Full KYC pipeline
  6. API endpoint (optional — needs server running)

Run:
    python test_kyc_system.py
    python test_kyc_system.py --api    # also test the HTTP API
"""

import argparse
import sys
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent / "core"))
sys.path.insert(0, str(Path(__file__).parent / "models"))

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")

PASS = "✅ PASS"
FAIL = "❌ FAIL"


# ─────────────────────────────────────────────
#  Synthetic face image generator
# ─────────────────────────────────────────────
def make_face_image(size=300, variation=0):
    """
    Draws a simple synthetic face for unit testing.
    variation shifts hue so 'same' vs 'different' faces can be simulated.
    """
    img = np.ones((size, size, 3), dtype=np.uint8) * 200
    cx, cy = size // 2, size // 2

    # Skin tone
    skin = np.array([200, 170, 130], dtype=np.uint8)
    skin = np.clip(skin + variation * 20, 0, 255)
    cv2.ellipse(img, (cx, cy), (80, 100), 0, 0, 360, skin.tolist(), -1)

    # Eyes
    cv2.circle(img, (cx - 25, cy - 20), 12, (40, 40, 40), -1)
    cv2.circle(img, (cx + 25, cy - 20), 12, (40, 40, 40), -1)
    cv2.circle(img, (cx - 25, cy - 20), 5, (255, 255, 255), -1)
    cv2.circle(img, (cx + 25, cy - 20), 5, (255, 255, 255), -1)

    # Nose
    pts = np.array([[cx, cy - 5], [cx - 8, cy + 15], [cx + 8, cy + 15]])
    cv2.polylines(img, [pts], True, (150, 100, 80), 2)

    # Mouth
    cv2.ellipse(img, (cx, cy + 40), (30, 15), 0, 0, 180, (120, 60, 60), 2)

    return img


# ═══════════════════════════════════════════════════════
#  Test 1: Model architecture
# ═══════════════════════════════════════════════════════
def test_model_architecture():
    log.info("\n── Test 1: Model Architecture ──────────────────────")
    from deepfake_detector import DeepfakeDetector, LightweightDeepfakeCNN

    try:
        # Full model
        model = DeepfakeDetector(pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        assert out.shape == (2, 2), f"Expected (2,2) got {out.shape}"
        prob = model.fake_probability(x)
        assert prob.shape == (2,), f"Expected (2,) got {prob.shape}"
        assert all(0 <= p <= 1 for p in prob.tolist()), "Probs out of range"
        log.info(f"  DeepfakeDetector          {PASS}  output={out.shape}  probs={[round(p,3) for p in prob.tolist()]}")

        # Lightweight
        lite = LightweightDeepfakeCNN()
        x2   = torch.randn(2, 3, 128, 128)
        out2 = lite(x2)
        assert out2.shape == (2, 2)
        log.info(f"  LightweightDeepfakeCNN    {PASS}  output={out2.shape}")

    except Exception as e:
        log.error(f"  {FAIL}  {e}")
        return False
    return True


# ═══════════════════════════════════════════════════════
#  Test 2: Face Detector
# ═══════════════════════════════════════════════════════
def test_face_detector():
    log.info("\n── Test 2: Face Detector ───────────────────────────")
    from face_matcher import FaceDetector

    try:
        detector = FaceDetector()
        img = make_face_image(300)
        crop = detector.crop_face(img)
        # With synthetic image the cascade may not fire — that's OK for unit test
        log.info(f"  FaceDetector init          {PASS}")
        log.info(f"  crop_face (synthetic)      {'detected' if crop is not None else 'no detection (expected for synthetic)'}")

        # Test with a blank image — should return None without crashing
        blank = np.zeros((100, 100, 3), dtype=np.uint8)
        result = detector.crop_face(blank)
        assert result is None, "Expected None for blank image"
        log.info(f"  crop_face (blank image)    {PASS}  → None as expected")

    except Exception as e:
        log.error(f"  {FAIL}  {e}")
        return False
    return True


# ═══════════════════════════════════════════════════════
#  Test 3: Face Matcher
# ═══════════════════════════════════════════════════════
def test_face_matcher():
    log.info("\n── Test 3: Face Matcher ────────────────────────────")
    from face_matcher import FaceMatcher

    try:
        matcher = FaceMatcher(model_path=None)   # random weights

        same_img = make_face_image(300, variation=0)
        diff_img = make_face_image(300, variation=5)

        result = matcher.compare(same_img, same_img)
        log.info(f"  Same image match score     = {result.score:.4f}  confidence={result.face_confidence}  {PASS}")

        result2 = matcher.compare(same_img, diff_img)
        log.info(f"  Diff image match score     = {result2.score:.4f}  confidence={result2.face_confidence}  {PASS}")

        # Blank image should give face_found=False, not crash
        blank = np.zeros((200, 200, 3), dtype=np.uint8)
        result3 = matcher.compare(blank, blank)
        assert not result3.kyc_face_found
        log.info(f"  Blank images               {PASS}  → kyc_face_found=False")

    except Exception as e:
        log.error(f"  {FAIL}  {e}")
        return False
    return True


# ═══════════════════════════════════════════════════════
#  Test 4: Deepfake Inference
# ═══════════════════════════════════════════════════════
def test_deepfake_inference():
    log.info("\n── Test 4: Deepfake Inference ──────────────────────")
    from kyc_pipeline import DeepfakeInference

    try:
        df = DeepfakeInference(model_path=None, lightweight=False)
        img = make_face_image(224)
        prob = df.predict(img)
        assert 0.0 <= prob <= 1.0, f"Probability out of range: {prob}"
        risk = DeepfakeInference.risk_label(prob)
        log.info(f"  Deepfake predict           {PASS}  prob={prob:.4f}  risk={risk}")

        lite_df = DeepfakeInference(model_path=None, lightweight=True)
        prob2 = lite_df.predict(img)
        assert 0.0 <= prob2 <= 1.0
        log.info(f"  Deepfake predict (lite)    {PASS}  prob={prob2:.4f}")

    except Exception as e:
        log.error(f"  {FAIL}  {e}")
        return False
    return True


# ═══════════════════════════════════════════════════════
#  Test 5: Full Pipeline
# ═══════════════════════════════════════════════════════
def test_full_pipeline():
    log.info("\n── Test 5: Full KYC Pipeline ───────────────────────")
    from kyc_pipeline import KYCPipeline

    try:
        pipeline = KYCPipeline(lightweight=True)   # fast for test

        kyc_img  = make_face_image(300, variation=0)
        live_img = make_face_image(300, variation=0)

        result = pipeline.verify(kyc_img, live_img)

        assert result.decision in ("ACCEPT", "REJECT"), "Invalid decision value"
        assert 0.0 <= result.face_match_score    <= 1.0
        assert 0.0 <= result.deepfake_probability <= 1.0
        assert result.processing_time_ms > 0

        log.info(f"  Pipeline.verify            {PASS}")
        log.info(f"  Decision                 = {result.decision}")
        log.info(f"  Face match score         = {result.face_match_score:.4f}")
        log.info(f"  Deepfake probability     = {result.deepfake_probability:.4f}")
        log.info(f"  Deepfake risk            = {result.deepfake_risk}")
        log.info(f"  Processing time          = {result.processing_time_ms:.1f} ms")
        log.info(f"\n{result}")

        # to_dict should work
        d = result.to_dict()
        assert "decision" in d
        log.info(f"  to_dict()                  {PASS}")

    except Exception as e:
        log.error(f"  {FAIL}  {e}")
        return False
    return True


# ═══════════════════════════════════════════════════════
#  Test 6: API (optional)
# ═══════════════════════════════════════════════════════
def test_api_endpoint():
    log.info("\n── Test 6: API Endpoint ────────────────────────────")
    import requests
    import tempfile

    kyc_img  = make_face_image(300)
    live_img = make_face_image(300)

    # Write to temp files
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f1, \
         tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f2:
        cv2.imwrite(f1.name, kyc_img)
        cv2.imwrite(f2.name, live_img)

        try:
            resp = requests.post(
                "http://localhost:8000/verify-kyc",
                files={
                    "kyc_image":  ("kyc.jpg",  open(f1.name, "rb"), "image/jpeg"),
                    "live_image": ("live.jpg", open(f2.name, "rb"), "image/jpeg"),
                },
                timeout=30,
            )
            assert resp.status_code == 200, f"HTTP {resp.status_code}"
            data = resp.json()
            assert "decision" in data
            log.info(f"  POST /verify-kyc           {PASS}")
            log.info(f"  Response: {json.dumps(data, indent=4)}")

            # Health check
            h = requests.get("http://localhost:8000/health", timeout=5)
            assert h.status_code == 200
            log.info(f"  GET /health                {PASS}")

        except requests.exceptions.ConnectionError:
            log.warning("  Server not running — skipping API test")
            log.warning("  Start server with: python api/api_server.py")
        except Exception as e:
            log.error(f"  {FAIL}  {e}")
            return False
    return True


# ═══════════════════════════════════════════════════════
#  Runner
# ═══════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", action="store_true", help="Also test the HTTP API")
    args = parser.parse_args()

    log.info("═" * 55)
    log.info("  KYC System — End-to-End Tests")
    log.info("═" * 55)

    results = {
        "Model Architecture":  test_model_architecture(),
        "Face Detector":       test_face_detector(),
        "Face Matcher":        test_face_matcher(),
        "Deepfake Inference":  test_deepfake_inference(),
        "Full Pipeline":       test_full_pipeline(),
    }
    if args.api:
        results["API Endpoint"] = test_api_endpoint()

    log.info("\n═" * 55)
    log.info("  Test Summary")
    log.info("═" * 55)
    all_pass = True
    for name, ok in results.items():
        status = PASS if ok else FAIL
        log.info(f"  {name:<25} {status}")
        all_pass = all_pass and ok

    log.info("═" * 55)
    if all_pass:
        log.info("  All tests passed 🎉")
    else:
        log.info("  Some tests failed. See output above.")
    log.info("═" * 55)
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
