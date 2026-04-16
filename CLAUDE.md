# TrustGate KYC — Developer Reference

A Zero-Knowledge Proof (ZKP) based KYC platform for financial institutions combining:
- **ZKP DIDs** — Verify identity without exposing PII
- **AI Liveness Detection** — Deepfake/spoof resistance via OpenCV
- **Blockchain Audit Trail** — Immutable on-chain hash log via Hardhat EVM

---

## Architecture

```
kyc-frontend/       Next.js 16 + React 19 + TypeScript    → localhost:3000
kyc-gateway/        Express 5 + Node.js + TypeScript       → localhost:4000
kyc-ai-service/     FastAPI + Python + OpenCV              → localhost:8000
kyc-blockchain/     Hardhat + Solidity 0.8.24              → localhost:8545
```

**Backing services (Docker):**
- PostgreSQL 15 → `localhost:5432` / db: `kyc_db` / user: `kyc_admin`
- Redis 7 → `localhost:6379`
- Neo4j 5 → `localhost:7474` (HTTP), `localhost:7687` (Bolt)

---

## Dev Setup — Start Order

### 1. Infrastructure
```bash
docker-compose up -d
```

### 2. Blockchain (local Hardhat node + deploy)
```bash
# Terminal A — keep running
cd kyc-blockchain && npm install && npm run node

# Terminal B — deploy contract (writes contract-config.json to kyc-gateway/src/)
cd kyc-blockchain && npm run deploy
```

### 3. API Gateway
```bash
cd kyc-gateway && npm install && npm run dev
```

### 4. AI Microservice
```bash
cd kyc-ai-service
python -m venv venv
# Windows: venv\Scripts\activate | Unix: source venv/bin/activate
pip install -r requirements.txt
python main.py
```

### 5. Frontend
```bash
cd kyc-frontend && npm install && npm run dev
```

---

## Key Files

| File | Purpose |
|------|---------|
| `kyc-frontend/src/app/page.tsx` | Main onboarding form + verification dashboard |
| `kyc-gateway/src/index.ts` | All API routes; orchestrates full KYC flow |
| `kyc-gateway/src/blockchain.ts` | ethers.js integration; hashes & logs DID on-chain |
| `kyc-gateway/prisma/schema.prisma` | DB models: `User`, `KYCSession` |
| `kyc-gateway/.env` | DB URL, JWT secret, port config |
| `kyc-ai-service/main.py` | FastAPI `/analyze-liveness` endpoint |
| `kyc-blockchain/contracts/TrustGateLedger.sol` | Solidity contract: `logVerification(bytes32)` |
| `kyc-blockchain/scripts/deploy.js` | Deploys contract, writes `contract-config.json` |
| `kyc-gateway/src/contract-config.json` | Generated after deploy — contract address + ABI |
| `docker-compose.yml` | PostgreSQL, Redis, Neo4j services |

---

## Core API Flow

`POST /api/onboard` (multipart FormData: `firstName`, `lastName`, `email`, `identityNumber`, `image`)

1. Forward image to AI service → liveness score
2. Upsert `User` in PostgreSQL via Prisma
3. Sign ZKP DID as JWT (`age_over_18`, `aml_cleared`, `liveness_verified`)
4. Hash DID (`keccak256`) → `logVerification()` on-chain
5. Create `KYCSession` record with tx hash + block number
6. Return `{ zkpDid, federatedLogs, blockchainAudit }`

---

## Environment Variables (`kyc-gateway/.env`)

```
DATABASE_URL=postgresql://kyc_admin:secure_password@localhost:5432/kyc_db?schema=public
JWT_SECRET=trustgate_super_secret_zkp_key_2026
PORT=4000
```

---

## Scripts Reference

```bash
# Gateway
npm run dev        # ts-node with nodemon watch
npm run build      # tsc compile
npm run start      # run compiled output

# Frontend
npm run dev        # Next.js dev server
npm run build      # production build
npm run lint       # ESLint

# Blockchain
npm run node       # start local Hardhat node (8545)
npm run deploy     # compile + deploy + write contract-config.json
npm run compile    # compile contracts only
```

---

## Database Schema (Prisma)

**User:** `id`, `firstName`, `lastName`, `email` (unique), `identityNumber` (unique), `encryptedAadhaar`, `status`, `riskScore`, `zkpDid`, `createdAt`, `updatedAt`

**KYCSession:** `id`, `userId` (FK→User), `status`, `livenessScore`, `documentScore`, `aiFindings`, `zkpCredentialId` (unique), `blockchainTxHash`, `blockchainBlock`, `blockchainContract`, `startedAt`, `completedAt`

---

## Smart Contract: TrustGateLedger

- `logVerification(bytes32 didHash)` — stores hash of ZKP DID JWT (never raw JWT)
- `verifyDid(bytes32 didHash)` — check if DID was verified on-chain
- `getTotalVerifications()` — total count
- Emits: `IdentityVerified(didHash, verifier, timestamp, blockNumber, verificationIndex)`

---

## Known Gaps / Production TODOs

- **AI:** Haar Cascade face detection is a mock; needs real liveness SDK (ISO 30107-3)
- **ZKP:** DID is a signed JWT; production requires real circom zk-SNARK proofs
- **Federated Learning:** Flower framework referenced in docs but not implemented
- **Neo4j / Redis:** Integrated in stack but not used in current onboarding flow
- **Key Management:** Uses Hardhat dev private key; production needs AWS KMS or similar
- **Tests:** No test coverage anywhere; no test scripts configured
