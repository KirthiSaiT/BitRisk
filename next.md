# TrustGate — Next Steps

## 1. Train the Deepfake Model (Immediate)

Dataset downloaded from Kaggle (140k Real and Fake Faces).
Structure expected:
```
iob/data/<dataset-folder>/train/real/
iob/data/<dataset-folder>/train/fake/
```

Run training:
```bash
cd C:\KYC_IOB\iob
python train.py --data_dir "./data/<dataset-folder>/train" --epochs 15 --batch_size 8 --lightweight
```

After training completes:
```bash
mkdir C:\KYC_IOB\kyc-ai-service\checkpoints
copy C:\KYC_IOB\iob\checkpoints\best_deepfake_model.pt C:\KYC_IOB\kyc-ai-service\checkpoints\
```

Restart `kyc-ai-service` — `/verify-face` endpoint will use trained weights.

---

## 2. Install Face Pipeline Dependencies

```bash
cd kyc-ai-service
venv\Scripts\activate
pip install torch torchvision insightface onnxruntime facenet-pytorch
```

This enables:
- `POST /verify-face` — ArcFace face matching + deepfake detection
- Auto-downloads InsightFace `buffalo_l` model on first run

---

## 3. Document Forensics (Already Implemented — Needs Testing)

Four checks wired into `/analyze-forensics` and risk scoring:

| Check | Weight | What it catches |
|---|---|---|
| ELA forgery | +25 pts | Photoshop edits on documents |
| EXIF forensics | +10 pts | Screenshots, editing software |
| Age vs DOB | +20 pts | Wrong person using someone else's ID |
| MRZ validation | +30 pts | Forged passport/ID checksums |

Test by submitting a document image during onboarding — forensics results appear in API response under `forensics` key.

---

## 4. PAN Validation (Already Implemented)

5 structural rules active in `risk.ts`:
1. Format check (AAAAA9999A)
2. Taxpayer type (char 4)
3. Sequence ≠ 0000 (char 6-9)
4. Surname initial cross-match (char 5 vs last name)
5. Check digit weighted sum mod 36 (char 10)

---

## 5. Frontend — Show Forensics Results on Dashboard

Add a new card on the frontend dashboard showing:
- Document integrity score
- ELA verdict
- Age match result
- MRZ status

File to update: `kyc-frontend/src/app/page.tsx`

---

## 6. Hackathon Demo Preparation

### Services to run:
```bash
# Terminal 1 — Infrastructure
docker-compose up -d

# Terminal 2 — Blockchain
cd kyc-blockchain && npm run node

# Terminal 3 — Deploy contract
cd kyc-blockchain && npm run deploy

# Terminal 4 — Gateway
cd kyc-gateway && npm run dev

# Terminal 5 — AI Service
cd kyc-ai-service && venv\Scripts\activate && python main.py

# Terminal 6 — Frontend
cd kyc-frontend && npm run dev
```

### Demo flow:
1. Open `http://localhost:3000`
2. Fill in name, DOB, Aadhaar, PAN
3. Upload Aadhaar document image + selfie
4. Submit → show ZKP credential, risk score, forensics panel, blockchain tx

### Key pitch points:
- ZKP: bank verifies identity without storing PII
- Federated Learning: fraud detection across banks without sharing data
- EfficientNet-B0 + FFT deepfake detector
- Document forensics: ELA + EXIF + Age + MRZ
- PAN structural validation (no external API)
- Blockchain audit trail (immutable, tamper-proof)
- Neo4j fraud graph (synthetic identity detection)
- Perpetual KYC (pKYC) continuous monitoring

---

## 7. Known Gaps to Address Before Demo

- [ ] Train deepfake model and copy checkpoint
- [ ] Install insightface for face matching
- [ ] Test full onboarding flow end-to-end
- [ ] Verify forensics endpoint responds correctly
- [ ] Check frontend displays all new panels (ZKP, FL, forensics)
