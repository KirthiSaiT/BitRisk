# KYC Deepfake Detection System

## Folder Structure

```
kyc_deepfake/
│
├── models/
│   ├── deepfake_detector.py   ← CNN model architecture (EfficientNet-B0 + FFT head)
│   └── train.py               ← Full training pipeline
│
├── core/
│   ├── face_matcher.py        ← Face detection + embedding + cosine matching
│   └── kyc_pipeline.py        ← Combined inference pipeline (face match + deepfake)
│
├── api/
│   └── api_server.py          ← FastAPI server  POST /verify-kyc
│
├── tests/
│   └── test_kyc_system.py     ← End-to-end test script
│
├── checkpoints/               ← Trained model weights go here
├── data/
│   ├── real/                  ← Real face images for training
│   └── fake/                  ← Deepfake/synthetic images for training
│
└── requirements.txt
```

---

## How It Works

```
KYC Document Photo          Live Webcam Capture
        │                           │
        ▼                           ▼
  ┌─────────────┐           ┌─────────────┐
  │ Face Detect │           │ Face Detect │
  │  + Crop     │           │  + Crop     │
  └──────┬──────┘           └──────┬──────┘
         │                         │
         ▼                         ▼
  ┌─────────────┐           ┌──────────────────┐
  │  512-d Face │           │  512-d Face      │
  │  Embedding  │           │  Embedding       │
  └──────┬──────┘           └──────┬───────────┘
         │                         │
         └──────────┬──────────────┘
                    ▼
           Cosine Similarity
           ─────────────────
           score ≥ 0.65 → MATCH
                    │
                    │     Live Face Crop
                    │           │
                    │           ▼
                    │  ┌─────────────────┐
                    │  │ EfficientNet-B0 │
                    │  │  + FFT Head     │
                    │  │ (Deepfake CNN)  │
                    │  └────────┬────────┘
                    │           │
                    │    fake_prob ∈ [0,1]
                    │           │
                    ▼           ▼
               ┌────────────────────┐
               │   Decision Logic   │
               │ face_match AND     │
               │ NOT deepfake       │
               └────────┬───────────┘
                        │
               ┌────────┴────────┐
               ▼                 ▼
           ACCEPT            REJECT
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the deepfake model
Prepare your data folder:
```
data/
  real/  (real face images)
  fake/  (deepfake images)
```
Then run:
```bash
cd models
python train.py --data_dir ../data --epochs 30 --batch_size 32
# Checkpoint saved to: checkpoints/best_deepfake_model.pt
```

### 3. Run the pipeline directly
```bash
cd core
python kyc_pipeline.py  ../samples/passport.jpg  ../samples/webcam.jpg
```

### 4. Start the API server
```bash
cd api
python api_server.py
# Listening on http://localhost:8000
```

### 5. Call the API
```bash
curl -X POST http://localhost:8000/verify-kyc \
  -F "kyc_image=@passport.jpg" \
  -F "live_image=@webcam.jpg"
```

### 6. Run tests
```bash
cd tests
python test_kyc_system.py          # unit tests
python test_kyc_system.py --api    # + API test (server must be running)
```

---

## Recommended Training Datasets

| Dataset | Size | Notes |
|---|---|---|
| **FaceForensics++** | ~1.5 TB | 4 manipulation types (Deepfakes, F2F, FS, NT) |
| **DFDC** (DeepFake Detection Challenge) | ~470 GB | Facebook/Kaggle, most diverse |
| **CelebDF-v2** | ~3 GB | High-quality celeb deepfakes, easy to start |
| **UADFV** | ~1 GB | Face-swap + GAN deepfakes |
| **FaceShifter** | ~500 MB | High-fidelity identity swaps |

Start with **CelebDF-v2** (smallest, well-labelled, good baseline AUC ~0.90+).

---

## Model Architecture Summary

### DeepfakeDetector (full)
- **Backbone**: EfficientNet-B0 (pretrained ImageNet)
- **Attention**: Squeeze-and-Excitation block (channel-wise)
- **Frequency Head**: 2D FFT → CNN → 128-d  (catches GAN artifacts)
- **Fusion**: Spatial (1280-d) + Frequency (128-d) → MLP classifier
- **Input**: 224×224 RGB
- **Output**: 2 logits → softmax → fake probability

### LightweightCNN (fast/CPU)
- 5-block encoder (Conv → BN → ReLU → MaxPool)
- Global average pool → Linear → 2 logits
- **Input**: 128×128 RGB
- ~10× faster than full model

### FaceEmbeddingNet
- Stem: 2× Conv stride-2
- 3× InceptionBlocks (multi-scale: 1×1, 3×3, 5×5 kernels)
- L2-normalised 512-d output (unit sphere)
- Similarity: cosine distance (threshold 0.65)

---

## Security Considerations

1. **Rate limiting** — add `slowapi` to the FastAPI server
2. **Image validation** — check EXIF, reject suspiciously small images
3. **Liveness check** — add blink/head-movement challenge before capture
4. **Audit logging** — log all REJECT decisions with timestamp + IP
5. **Model versioning** — store model hash alongside checkpoint
6. **TLS** — always serve the API over HTTPS in production
