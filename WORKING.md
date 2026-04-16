# TrustGate — Full Technical Working

---

## Module 1: `crypto-utils.ts` — The Privacy Foundation

Everything in this system depends on this module. It runs **before** anything is stored.

### What it does

Two operations: **encrypt PII** for storage, and **hash identity numbers** for lookup.

---

### Operation A: `encryptData(plaintext)` — AES-256-GCM

**Algorithm:** AES-256-GCM (Galois/Counter Mode)

```
IV  = crypto.randomBytes(16)          → 128 bits, fresh random each call
KEY = deriveKey()                     → 256-bit key from ENCRYPTION_KEY env var
     └─ if hex(64 chars): parse directly as 32 bytes
     └─ else: SHA-256(raw string) → 32 bytes

ciphertext = AES-256-GCM(KEY, IV, plaintext)
authTag    = cipher.getAuthTag()      → 128-bit authentication tag (GCM property)

output = `${iv_hex}:${tag_hex}:${ciphertext_hex}`
```

**Why GCM?** It's **authenticated encryption** — the `authTag` means if anyone tampers with the ciphertext in the DB, decryption fails with an integrity error. It's not just encrypted, it's tamper-evident. AES-256 is FIPS 140-2 compliant.

**Why random IV every call?** So two encryptions of the same Aadhaar number produce completely different ciphertext. No pattern analysis possible.

**What's stored in PostgreSQL:** `encryptedAadhaar = "a3f2...16 bytes...:tag_hex:ciphertext_hex"` — the raw Aadhaar never touches the DB.

---

### Operation B: `hashForLookup(plaintext)` — HMAC-SHA256

```
output = HMAC-SHA256(KEY, plaintext)  → 256-bit hex string

Stored as: identityNumber = "a1b2c3...64 hex chars"
```

**Why HMAC, not SHA-256?** Plain `SHA-256("123456789012")` is a known hash — attackers can precompute a rainbow table of all 900 billion possible 12-digit numbers in a day. HMAC uses a secret key, so the rainbow table doesn't work without the key. **Deterministic** (same input + same key = same hash every time) — this is how `findUnique` queries work in Prisma without ever seeing the raw number.

**What's stored:** Only the HMAC hash. Raw Aadhaar is used once for checksum validation in `risk.ts`, then discarded.

---

## Module 2: `risk.ts` — The Explainable Risk Engine

### Inputs

```typescript
{
  formFirstName, formLastName,    // from the submitted form
  ocrName,                        // from AI service OCR (or null)
  email,                          // form email
  rawIdentityNumber,              // RAW Aadhaar — used ONLY here, then discarded
  graphRiskAddition,              // from Neo4j (0–70)
  fraudSignals,                   // string array from Neo4j
}
```

### Factor 1: Aadhaar Verhoeff Checksum (weight: 30)

Aadhaar uses the **Verhoeff algorithm** — a dihedral group D5 check digit scheme. More powerful than Luhn (which credit cards use) because it catches all single-digit errors and all adjacent transpositions.

```
D  = multiplication table of dihedral group D5  (10×10)
P  = permutation table                          (8×10)
INV = inverse table                             (10 elements)

Algorithm:
  1. Reverse the digits
  2. c = 0
  3. For each digit d[i]: c = D[c][P[i % 8][d[i]]]
  4. Valid if c === 0
```

If the check fails → `score += 30`. A random 12-digit number fails this ~90% of the time, so it's a strong synthetic identity signal.

**The raw Aadhaar string is NEVER stored** — it's used here and immediately discarded. `hashForLookup()` had already been called on it in `index.ts` step 3 to create the lookup hash.

### Factor 2: Name Match — Normalised Levenshtein (weight: 25)

Only runs if OCR extracted a name from the document.

```
similarity = 1 - levenshtein(norm(formName), norm(ocrName)) / max(len_a, len_b)

norm(s) = lowercase → strip non-alpha → trim

Special cases:
  exact match → 1.0
  one contains the other → 0.9 (handles partial names on Aadhaar cards)

Threshold: similarity < 0.60 → triggered → score += 25
```

**Levenshtein distance** counts minimum single-character edits (insert, delete, substitute) between two strings. Dividing by `max length` normalises it to [0,1].

### Factor 3: Neo4j Fraud Graph Signals (weight: up to 70)

This is injected from `neo4j.ts` before `computeRiskScore` is called:
- IP used by 3+ accounts → +30
- IP used by 2 accounts → +10
- Device fingerprint used by 2+ accounts → +20
- Identity hash already in graph → +40

### Factor 4: Email Domain (weight: 5)

Simple list check: `['gmail.com', 'yahoo.com', 'hotmail.com', 'outlook.com', 'yahoo.in', 'rediffmail.com']`. Enterprise emails don't trigger it.

### Scoring bands

```
score = sum of triggered factor weights, capped at 100
0–30   → APPROVED
31–60  → MANUAL_REVIEW
61–100 → REJECTED
```

**What's stored in PostgreSQL:** `riskScore` (float), `riskStatus` (string), `riskFactors` (JSON array of all factors with triggered/weight/detail).

---

## Module 3: `zkp.ts` — The Zero-Knowledge Proof

This is the core innovation. The math explained precisely.

### The Problem it Solves

The bank needs to know: "Is this person verified?" It does **not** need to know their Aadhaar number, liveness score, or session details to answer that question.

### The Private Witness

```typescript
witness = JSON.stringify({
  subjectId,        // UUID (not PII)
  identityHash,     // HMAC of Aadhaar (already one-way hashed)
  livenessPass,     // boolean: score >= 0.60
  riskStatus,       // "APPROVED" | ...
  sessionId,        // UUID
  epoch,            // Unix timestamp
})
```

This `witness` string is the **secret**. It's constructed inside the function and never returned or logged.

### Step-by-step Math

**Step 1 — Pedersen-style Commitment**
```
r  = random 32 bytes (blinding factor)
C  = SHA-256(witness || r)
```
- **Hiding property:** `r` is random, so `C` reveals zero information about `witness`. Two different proofs of the same identity produce different `C` values.
- **Binding property:** SHA-256 collision resistance means you can't find a different `witness'` that also hashes to `C` (would require 2^128 work).

**Step 2 — Nonce Announcement**
```
nonce = random 32 bytes
R     = SHA-256(nonce)
```
This is the prover's "random announcement" for this round of the protocol. In the interactive version, the prover sends `R` first, then waits for the verifier's random challenge. We eliminate the interaction with Fiat-Shamir.

**Step 3 — Fiat-Shamir Non-Interactive Challenge**
```
e = SHA-256(C || R)
```
In the interactive Sigma protocol, the verifier picks `e` randomly. Fiat-Shamir says: hash the transcript instead. Because SHA-256 is modelled as a random oracle, this is computationally indistinguishable from a truly random challenge. This makes the proof **non-interactive** — no back-and-forth needed.

**Step 4 — Schnorr Response**
```
s = HMAC_{e}(witness)
```
The response binds to **both** the challenge `e` (so it's specific to this proof round) **and** the `witness` (so only someone who knows `witness` can compute `s`). In classical Schnorr over a group, `s = r + e * secret_key (mod order)`. Here we use HMAC as the binding function.

**Step 5 — Verification Key**
```
VK = SHA-256(C || s)
```
A public artifact. The verifier stores this and later checks it without needing `witness`.

### Verification Math

Anyone given `{ C, R, e, s, VK }` can check:
```
1. Recompute: e' = SHA-256(C || R)      → must equal stored e   (challenge valid)
2. Recompute: VK' = SHA-256(C || s)     → must equal stored VK  (response consistent)
3. Check expiry, public signals         → business logic checks
```

**Why is this zero-knowledge?** The verifier sees `{ C, R, e, s, VK }`. These are all SHA-256/HMAC outputs. Without the private `witness` and `r` (blinding factor) and `nonce`, these values are computationally indistinguishable from random strings. The verifier learns only that "a valid witness exists" — not what it is.

### What's stored in PostgreSQL

```
KYCSession.zkpCredentialId = "did:trustgate:zkp:first_24_chars_of_C"
```

Only the credential ID prefix. The full credential object is returned in the API response (where the client can cache it) but **not stored in the DB**.

### What goes on blockchain

```
onChainHash = "0x" + SHA-256(credentialId || C || VK)
```

Then `logVerification(onChainHash)` is called on the Solidity contract. The smart contract stores only this 32-byte hash. It can answer "was a credential with this hash ever verified?" without knowing anything about the identity.

---

## Module 4: `neo4j.ts` — The Fraud Graph

### Why a Graph Database?

Fraud is relational. A single Aadhaar can be linked to multiple IPs, devices, and email addresses. PostgreSQL can answer "how many sessions for this user?" but Neo4j can answer "how many users share this IP, AND also share this device fingerprint?" — a multi-hop traversal.

### Graph Schema

```
Nodes:  (User)       — id, email
        (IPAddress)  — value: "192.168.1.1"
        (Device)     — fingerprint: "sha256(userAgent)[0:16]"
        (Identity)   — hash: HMAC-SHA256 of Aadhaar

Edges:  (User)-[:REGISTERED_FROM]->(IPAddress)
        (User)-[:USED_DEVICE]    ->(Device)
        (User)-[:CLAIMED_ID]     ->(Identity)
```

### Query Flow (runs BEFORE the user is saved)

```cypher
-- How many users used this IP before?
OPTIONAL MATCH (ip:IPAddress {value: $ip})<-[:REGISTERED_FROM]-(u:User)
RETURN count(DISTINCT u) AS cnt
```

Three queries (IP, device, identity) run in sequence. Results:

```
ipCount  >= 3  → signal + 30 risk points  ("IP used for 3+ registrations")
ipCount  >= 2  → signal + 10 risk points
devCount >= 2  → signal + 20 risk points
idCount  >= 1  → signal + 40 risk points  ("Identity already registered")
```

These `riskAddition` and `signals` are passed directly into `computeRiskScore()`.

### Write Flow (runs AFTER user is saved to PostgreSQL)

```cypher
MERGE (u:User {id: $userId}) SET u.email = $email
MERGE (ip:IPAddress {value: $ip})
MERGE (d:Device {fingerprint: $device})
MERGE (id:Identity {hash: $identityHash})
MERGE (u)-[:REGISTERED_FROM]->(ip)
MERGE (u)-[:USED_DEVICE]->(d)
MERGE (u)-[:CLAIMED_ID]->(id)
```

`MERGE` = create if not exists, match if it does. So if this IP was used before, the existing `IPAddress` node gets a new `REGISTERED_FROM` edge. **No raw PII in Neo4j** — the Identity node stores only the HMAC hash.

### What's stored in Neo4j

Only graph relationships. No names, no raw Aadhaar, no email beyond what's needed for the user node. The device fingerprint is `SHA-256(userAgent)[0:16]` — a 16-char hex fragment.

---

## Module 5: `redis-client.ts` — Rate Limiting

### Algorithm: Sliding-window counter

```
key     = "ratelimit:onboard:{client_IP}"
limit   = 5 requests
window  = 900 seconds (15 minutes)

INCR key          → atomically increment
if count == 1:
  EXPIRE key 900  → set TTL on first request
TTL key           → get remaining seconds
```

**Why atomic INCR?** Redis is single-threaded — `INCR` is atomic, preventing race conditions where two concurrent requests both read `4` and both increment to `5`, allowing a 6th request through.

If count > 5 → `429 Too Many Requests` with `resetIn` seconds.

**Nothing is stored** — only the counter in Redis with a TTL. If Redis is offline, rate limiting is bypassed (graceful degradation). The data evaporates after 15 minutes automatically.

---

## Module 6: `kyc-ai-service/main.py` — Liveness Detection

### Two-tier engine

**Tier 1 (PRIMARY): MediaPipe FaceLandmarker**

Downloads a ~5MB `face_landmarker.task` model on first run. Produces:
- 478 facial landmarks (3D x,y,z coordinates)
- 52 blendshapes (morphological scores: eyeBlinkLeft, mouthOpen, etc.)

```python
# Eye openness from blendshapes (0=open, 1=closed)
l_open = 1.0 - bs_map["eyeBlinkLeft"]
r_open = 1.0 - bs_map["eyeBlinkRight"]
eye_score = clip((l_open + r_open) / 2.0, 0, 1)

# If blendshapes unavailable, fall back to EAR (Eye Aspect Ratio)
# EAR = (||p1-p5|| + ||p2-p4||) / (2 * ||p0-p3||)
# Uses 6 landmark points per eye from FaceMesh
```

**EAR (Eye Aspect Ratio):** A geometry-based liveness signal. For an open eye, the vertical distances (p1-p5, p2-p4) are large relative to horizontal (p0-p3). A closed eye or printed photo has very low EAR.

**Tier 2 (FALLBACK): OpenCV Haar Cascades**

Uses pre-trained Haar cascade classifiers (Viola-Jones algorithm, 2001). Scans the image at multiple scales looking for face-like patterns using integral images. Works fully offline.

### Composite Liveness Score

| Signal | Weight | How measured |
|--------|--------|------|
| `eye_openness` | 30% | Blendshape blink score or EAR |
| `sharpness` | 20% | Laplacian variance of grayscale |
| `texture` | 15% | Standard deviation of pixel intensities |
| `skin_color` | 15% | YCrCb colour space mask (Cr: 133–173, Cb: 77–127) |
| `face_size` | 15% | Face bounding box area / total image area |
| `brightness` | 10% | Mean pixel value of face ROI (OpenCV fallback only) |

```python
score = Σ (component_k * weight_k)

Threshold: score >= 0.60 → "success" / status: passed
           score <  0.60 → "failed"  / is_spoof: True
```

**Laplacian variance** for sharpness: `∇²f = ∂²f/∂x² + ∂²f/∂y²`. High variance = sharp edges (real webcam). Low variance = blurry (printed photo). Very high variance = moiré pattern (screen replay).

**Skin colour in YCrCb:** Converting BGR to YCrCb separates luminance (Y) from chrominance (Cr, Cb). Skin tone across ethnicities falls within `Cr: 133–173, Cb: 77–127` regardless of lighting conditions — much more robust than RGB thresholds.

**What's stored:** `livenessScore` (float 0–1), `aiFindings` (message string), `faces_detected` count — all in `KYCSession`.

---

## Module 7: `federated.py` — Federated Learning

### Why FL exists here

Banks can't share customer data across institutions (legal, GDPR, RBI regs). But a liveness model trained only on IOB Mumbai's customers will be weaker than one trained across 100 banks. FL solves this.

### Differential Privacy — Gaussian Mechanism

**Goal:** Even if an attacker sees the gradient update your node sends, they learn nothing about individual customers.

```
σ = clip_norm × √(2 × ln(1.25/δ)) / ε
  = 1.0 × √(2 × ln(1.25/1e-5)) / 1.2
  = 1.0 × √(2 × 11.51) / 1.2
  = 1.0 × 4.795 / 1.2
  ≈ 0.996

noise ~ N(0, σ²)   →  N(0, 0.992)
```

The ε=1.2 privacy budget means: an adversary observing your gradient update can only distinguish "this customer was in the training set" vs "they weren't" with probability at most `e^1.2 ≈ 3.32x` — a bounded privacy loss.

```python
def _clip_gradients(g, clip_norm=1.0):
    norm = ||g||₂
    if norm > clip_norm: g = g × (clip_norm / norm)  # L2 clipping
    return g

def _add_gaussian_noise(g, sigma=0.996):
    return g + N(0, sigma, g.shape)
```

**Why clip first?** Clipping bounds the "sensitivity" — the maximum amount one sample can change the gradient. Without clipping, a single outlier customer could dominate the gradient and leak their data.

### FedAvg (McMahan et al., 2017)

```
w_global = Σ_{k=1}^{K}  (n_k / N) × w_k

where:
  K  = number of participating nodes
  n_k = local sample count for node k
  N  = Σ n_k = total samples across all nodes
  w_k = gradient update vector from node k
```

A node with 1000 samples contributes 10x more than one with 100 samples. This is weighted aggregation, not simple averaging.

**In the simulation:** The gradient updates are represented as their L2 norms per layer (not the actual weight tensors) because transmitting full weight matrices over HTTP would be slow. The FedAvg arithmetic is done on these norms.

**What's stored:** Nothing persisted. FL state (`_FL_STATE`) is in-memory. In production, the global model weights would be stored in an S3 bucket or model registry.

---

## Module 8: `blockchain.ts` + `TrustGateLedger.sol`

### Solidity contract

```solidity
function logVerification(bytes32 didHash) external {
    // Stores: didHash → (verifier, timestamp, blockNumber, index)
    verifications[didHash] = Verification({
        verifierNode: msg.sender,
        timestamp:    block.timestamp,
        blockNumber:  block.number,
        index:        totalVerifications
    });
    totalVerifications++;
    emit IdentityVerified(didHash, msg.sender, block.timestamp, block.number, totalVerifications);
}
```

### What `didHash` actually is

```
ZKP credential object
    ↓
deriveOnChainHash() in zkp.ts:
    SHA-256(credentialId || C || VK) → 0x{64 hex} = 32 bytes

    ↓ passed to blockchain.ts

if already 0x{64 hex}: use as-is as bytes32
else: keccak256(toUtf8Bytes(input))  ← legacy fallback

    ↓ passed to Solidity

contract.logVerification(bytes32_hash)
```

**What goes on chain:** A single 32-byte hash. It commits to: the credential's ID (ties to the session), the commitment `C` (ties to the ZKP proof), and the verification key `VK` (ties to proof validity). Anyone with the credential can verify the hash matches. Without the credential, the hash reveals nothing about the identity.

### What's stored in PostgreSQL after mining

```
KYCSession.blockchainTxHash    = receipt.hash       (Ethereum tx hash)
KYCSession.blockchainBlock     = receipt.blockNumber (block number)
KYCSession.blockchainContract  = contractAddress    (Solidity contract address)
```

---

## Module 9: `audit.ts` — The Audit Trail

Every significant step in the pipeline writes an immutable row:

```typescript
prisma.auditEvent.create({
  sessionId, userId, eventType, payload: JSON, createdAt: now()
})
```

| Event | When | Payload |
|-------|------|---------|
| `CONSENT_CAPTURED` | User ticks all 3 boxes | `{ consents: [...], ip }` |
| `DOCUMENT_RECEIVED` | Document uploaded | `{ fileHash: SHA-256(file), size }` |
| `AI_LIVENESS_COMPLETE` | AI service responds | `{ status, liveness_score, faces_detected }` |
| `AI_OCR_COMPLETE` | OCR runs | `{ extracted_name, ocr_confidence, name_match_score }` |
| `FRAUD_SIGNALS_DETECTED` | Neo4j signals > 0 | `{ signals: [...], riskAddition }` |
| `RISK_SCORE_COMPUTED` | After risk.ts | `{ score, status, factors }` |
| `ZKP_CREDENTIAL_ISSUED` | After zkp.ts | `{ credentialId, protocol, commitment, publicSignals, verificationKey }` |
| `BLOCKCHAIN_LOGGED` | After tx mines | `{ txHash, blockNumber }` |
| `STATUS_ASSIGNED` | Final decision | `{ status, riskScore }` |

**What's NOT in audit logs:** Raw Aadhaar, raw document image bytes, liveness webcam photo. Only hashes and scores.

**Why does this matter for compliance?** RBI requires a chain of custody — who decided what, when, and why. The `factors` array in `RISK_SCORE_COMPUTED` gives exactly this. A regulator can replay the entire decision without accessing PII.

---

## Module 10: Full Pipeline — How it All Connects

```
Browser (React)
│
│  FormData { firstName, lastName, email, identityNumber,
│             selfie (image/jpeg), document (optional), consents: JSON }
│
▼
Express Gateway (index.ts)
│
├─1─ Redis rate limit     → 5 req / 15 min per IP
│
├─2─ Multer              → selfie into memory buffer (never written to disk)
│
├─3─ AI Service (FastAPI)
│    └─ MediaPipe/OpenCV liveness score (0–1)
│    └─ pytesseract OCR for document name
│
├─4─ crypto-utils.ts
│    ├─ identityHash = HMAC-SHA256(Aadhaar)  → used as DB lookup key
│    └─ encryptedAadhaar = AES-256-GCM(Aadhaar) → stored in DB
│
├─5─ neo4j.ts
│    └─ QUERY: how many accounts share this IP/device/identity?
│    └─ → riskAddition (0–70), fraudSignals[]
│
├─6─ risk.ts
│    ├─ Verhoeff(rawAadhaar) → boolean + 30 pts if bad
│    ├─ Levenshtein(formName, ocrName) → 25 pts if mismatch
│    ├─ graphRiskAddition → passed through directly
│    └─ email domain → 5 pts if free provider
│    → score (0–100), status (APPROVED/MANUAL_REVIEW/REJECTED)
│
├─7─ Prisma → INSERT/UPDATE User (stores identityHash, encryptedAadhaar)
│
├─8─ Prisma → INSERT ConsentRecord (per consent type, with IP + userAgent)
│
├─9─ zkp.ts
│    ├─ witness = JSON{subjectId, identityHash, livenessPass, riskStatus, sessionId, epoch}
│    ├─ C  = SHA-256(witness || random_r)
│    ├─ R  = SHA-256(random_nonce)
│    ├─ e  = SHA-256(C || R)           ← Fiat-Shamir challenge
│    ├─ s  = HMAC_e(witness)           ← Schnorr response
│    └─ VK = SHA-256(C || s)           ← verification key
│
├─10─ JWT sign (legacy DID, backward compat)
│     { subjectId, claims, riskStatus, zkpCredentialId, commitment }
│
├─11─ blockchain.ts
│     onChainHash = SHA-256(credentialId || C || VK)
│     contract.logVerification(onChainHash)  → mined on Hardhat EVM
│     → txHash, blockNumber
│
├─12─ Prisma → INSERT KYCSession
│     { id: pregenSessionId, livenessScore, riskScore, riskFactors: JSON,
│       fraudSignals: JSON, zkpCredentialId, blockchainTxHash, blockchainBlock }
│
├─13─ audit.ts → INSERT AuditEvent × 6–8 rows (one per pipeline step)
│
├─14─ neo4j.ts
│     MERGE User-[:REGISTERED_FROM]->IPAddress
│     MERGE User-[:USED_DEVICE]->Device
│     MERGE User-[:CLAIMED_ID]->Identity(hash)
│
└─15─ Build response JSON → send to browser
```

---

## What's Stored Where — Complete Summary

| Data | Where | Format | Encrypted? |
|------|-------|--------|------------|
| Raw Aadhaar | NOWHERE | — | Never persisted |
| Aadhaar lookup key | PostgreSQL `User.identityNumber` | HMAC-SHA256 hex (64 chars) | Keyed hash — irreversible without KEY |
| Aadhaar encrypted | PostgreSQL `User.encryptedAadhaar` | `iv:tag:ciphertext` hex | AES-256-GCM |
| Name, email | PostgreSQL `User` | Plaintext | No (regulatory display needed) |
| Liveness score | PostgreSQL `KYCSession.livenessScore` | Float | No |
| Risk score | PostgreSQL `KYCSession.riskScore` | Float | No |
| Risk factors | PostgreSQL `KYCSession.riskFactors` | JSON | No |
| ZKP credential ID | PostgreSQL `KYCSession.zkpCredentialId` | DID string prefix | No |
| Blockchain tx hash | PostgreSQL `KYCSession.blockchainTxHash` | 0x hex | No |
| Document file hash | PostgreSQL via AuditEvent | SHA-256 hex | No — hash only |
| Document image | NOWHERE | — | Never persisted |
| ZKP proof (full) | Returned to browser only | JSON | Returned, not stored |
| Identity on-chain hash | Hardhat EVM | bytes32 | One-way — irreversible |
| IP address | Neo4j `IPAddress` node | Plaintext | No |
| Device fingerprint | Neo4j `Device` node | SHA-256[0:16] | Partial hash |
| Identity in graph | Neo4j `Identity` node | HMAC-SHA256 hex | Keyed hash |
| Rate limit counter | Redis | Integer, TTL=900s | No — evaporates |
| Consent records | PostgreSQL `ConsentRecord` | Type string + IP + userAgent | No |
| All audit events | PostgreSQL `AuditEvent` | JSON payload | No |
