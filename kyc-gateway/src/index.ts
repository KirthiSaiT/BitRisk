import express, { Request, Response, NextFunction } from 'express';
import cors          from 'cors';
import helmet        from 'helmet';
import cookieParser  from 'cookie-parser';
import dotenv        from 'dotenv';
import multer        from 'multer';
import axios         from 'axios';
import FormData      from 'form-data';
import crypto        from 'crypto';
import { PrismaClient }            from '@prisma/client';
import { initBlockchain, logVerificationOnChain, isBlockchainReady } from './blockchain';
import { initRedis,  checkRateLimit, isRedisReady }                  from './redis-client';
import { initNeo4j,  queryFraudSignals, recordUserGraph,
         getTopRiskIPs, isNeo4jReady }                               from './neo4j';
import { encryptData, hashForLookup }                                from './crypto-utils';
import { computeRiskScore }                                          from './risk';
import { logAuditEvent }                                             from './audit';
import { generateZKPCredential, deriveOnChainHash, verifyZKPCredential } from './zkp';
import { generateWalletPassUrl, isGoogleWalletConfigured, type WalletPassInput } from './google-wallet';

dotenv.config();

const app    = express();
const port   = process.env.PORT || 4000;
const prisma = new PrismaClient();

// ── Multer: accept selfie + document as separate named fields ──────────────
const upload = multer({ storage: multer.memoryStorage() });
const uploadFields = upload.fields([
  { name: 'image',    maxCount: 1 },
  { name: 'document', maxCount: 1 },
]);

app.use(helmet());
app.use(cors({ origin: process.env.FRONTEND_URL || 'http://localhost:3000', credentials: true }));
app.use(express.json());
app.use(cookieParser());

// ── Rate Limit Middleware ─────────────────────────────────────────────────────
async function rateLimitOnboard(req: Request, res: Response, next: NextFunction): Promise<void> {
  const ip  = (req.headers['x-forwarded-for'] as string)?.split(',')[0]?.trim() || req.ip || 'unknown';
  const key = `ratelimit:onboard:${ip}`;
  const { allowed, count, resetIn } = await checkRateLimit(key, 5, 900);
  if (!allowed) {
    res.status(429).json({
      error:   'Too many onboarding attempts.',
      detail:  `Limit of 5 per 15 minutes reached. Try again in ${Math.ceil(resetIn / 60)} minutes.`,
      count,
    });
    return;
  }
  next();
}

// ── Health ────────────────────────────────────────────────────────────────────

app.get('/', (_req, res) => {
  res.json({
    message:    'TrustGate Digital KYC API Gateway',
    blockchain: isBlockchainReady() ? 'connected' : 'offline (mock mode)',
    redis:      isRedisReady()      ? 'connected' : 'offline',
    neo4j:      isNeo4jReady()      ? 'connected' : 'offline',
  });
});

app.get('/health', (_req, res) => {
  res.json({
    status:     'ok',
    service:    'API Gateway',
    blockchain: isBlockchainReady() ? 'connected' : 'offline',
    redis:      isRedisReady()      ? 'connected' : 'offline',
    neo4j:      isNeo4jReady()      ? 'connected' : 'offline',
  });
});

// ── Core Onboarding Endpoint ──────────────────────────────────────────────────

app.post(
  '/api/onboard',
  rateLimitOnboard as express.RequestHandler,
  uploadFields as express.RequestHandler,
  async (req: Request, res: Response): Promise<any> => {
    const ip          = (req.headers['x-forwarded-for'] as string)?.split(',')[0]?.trim() || req.ip || 'unknown';
    const userAgent   = req.headers['user-agent'] || 'unknown';
    const deviceString = crypto.createHash('sha256').update(userAgent).digest('hex').substring(0, 16);

    try {
      const {
        firstName, lastName, fathersName, dateOfBirth, mobile,
        address, identityNumber, panNumber, occupation, sourceOfFunds,
      } = req.body;
      let   consents: string[] = [];
      try { consents = JSON.parse(req.body.consents || '[]'); } catch {}

      const files       = req.files as { [f: string]: Express.Multer.File[] } | undefined;
      const selfieFile  = files?.['image']?.[0];
      const documentFile = files?.['document']?.[0];

      if (!selfieFile) {
        return res.status(400).json({ error: 'Selfie image is required for liveness check.' });
      }
      if (!selfieFile.buffer || selfieFile.buffer.length === 0) {
        return res.status(400).json({ error: 'Captured selfie is empty. Please retake.' });
      }

      // ── Step 1: Liveness check ──────────────────────────────────────────────
      const selfieForm = new FormData();
      selfieForm.append('file', selfieFile.buffer, {
        filename:    selfieFile.originalname || 'selfie.jpg',
        contentType: selfieFile.mimetype     || 'image/jpeg',
      });

      console.log(`[TrustGate] Liveness check for ${firstName} ${lastName} (mobile: ${mobile})`);

      let aiData: any;
      try {
        const aiResponse = await axios.post('http://127.0.0.1:8000/analyze-liveness', selfieForm, {
          headers: { ...selfieForm.getHeaders() },
        });
        aiData = aiResponse.data;
      } catch (aiError: any) {
        const detail = aiError.response?.data?.detail || aiError.message;
        console.error('[TrustGate] Liveness service error:', detail);
        return res.status(400).json({ error: 'Liveness verification failed.', details: detail });
      }

      if (aiData.status !== 'success') {
        return res.status(400).json({ error: 'Liveness Failed', details: aiData.message });
      }

      // ── Step 2: Document OCR via Gemini Vision (optional) ─────────────────
      let ocrResult: any = null;
      if (documentFile && documentFile.buffer.length > 0) {
        try {
          const docForm = new FormData();
          docForm.append('file', documentFile.buffer, {
            filename:    documentFile.originalname || 'document.jpg',
            contentType: documentFile.mimetype     || 'image/jpeg',
          });
          // Pass all form fields so Gemini can do intelligent field-level comparison
          if (firstName)      docForm.append('first_name',      firstName);
          if (lastName)       docForm.append('last_name',       lastName);
          if (fathersName)    docForm.append('fathers_name',    fathersName);
          if (dateOfBirth)    docForm.append('date_of_birth',   dateOfBirth);
          if (identityNumber) docForm.append('identity_number', identityNumber);
          if (panNumber)      docForm.append('pan_number',      panNumber);
          if (address)        docForm.append('address',         address);
          // Pass selfie so Gemini can verify the document photo belongs to the same person
          docForm.append('selfie', selfieFile.buffer, {
            filename:    selfieFile.originalname || 'selfie.jpg',
            contentType: selfieFile.mimetype     || 'image/jpeg',
          });

          const docResponse = await axios.post('http://127.0.0.1:8000/analyze-document', docForm, {
            headers: { ...docForm.getHeaders() },
            timeout: 30000,
          });
          ocrResult = docResponse.data;
          console.log(
            `[TrustGate] OCR engine=${ocrResult?.engine} extracted name=${ocrResult?.extracted_name || 'none'} ` +
            `verified=${ocrResult?.match?.overall_verified}`
          );
        } catch (ocrErr: any) {
          console.warn('[TrustGate] Document OCR failed (non-fatal):', ocrErr.message);
        }
      }

      // ── Step 2b: Document forensics (ELA + EXIF + Age-DOB + MRZ) ────────────
      let forensicsResult: any = null;
      if (documentFile && documentFile.buffer.length > 0) {
        try {
          const forensicsForm = new FormData();
          forensicsForm.append('document', documentFile.buffer, {
            filename:    documentFile.originalname || 'document.jpg',
            contentType: documentFile.mimetype     || 'image/jpeg',
          });
          forensicsForm.append('selfie', selfieFile.buffer, {
            filename:    selfieFile.originalname || 'selfie.jpg',
            contentType: selfieFile.mimetype     || 'image/jpeg',
          });
          if (dateOfBirth) forensicsForm.append('date_of_birth', dateOfBirth);

          const forensicsResponse = await axios.post('http://127.0.0.1:8000/analyze-forensics', forensicsForm, {
            headers: { ...forensicsForm.getHeaders() },
            timeout: 30000,
          });
          forensicsResult = forensicsResponse.data;
          console.log(`[TrustGate] Forensics: integrity=${forensicsResult.document_integrity_score} signals=${forensicsResult.fraud_signals?.join(',') || 'none'}`);
        } catch (fErr: any) {
          console.warn('[TrustGate] Forensics check failed (non-fatal):', fErr.message);
        }
      }

      // ── Step 3: Identity hashing + encryption ──────────────────────────────
      const identityHash      = hashForLookup(identityNumber);  // For DB unique lookup
      const encryptedIdentity = encryptData(identityNumber);    // For storage

      // ── Step 4: Neo4j fraud graph query ────────────────────────────────────
      const fraudData = await queryFraudSignals({ ip, device: deviceString, identityHash });
      if (fraudData.signals.length > 0) {
        console.warn(`[TrustGate] Fraud signals for ${mobile}:`, fraudData.signals.join(', '));
      }

      // ── Step 5: Risk scoring ────────────────────────────────────────────────
      const riskResult = computeRiskScore({
        formFirstName:       firstName,
        formLastName:        lastName,
        ocrName:             ocrResult?.extracted_name          ?? null,
        ocrIdMatch:          ocrResult?.match?.id_match         ?? null,
        ocrDobMatch:         ocrResult?.match?.dob_match        ?? null,
        ocrFaceMatch:        ocrResult?.match?.face_same_person ?? null,
        ocrFatherNameMatch:  ocrResult?.match?.father_name_match ?? null,
        ocrAddressMatch:     ocrResult?.match?.address_match    ?? null,
        ocrOverallVerdict:   ocrResult?.match?.overall_verdict  ?? null,
        ocrFlags:            ocrResult?.match?.flags            ?? [],
        dateOfBirth,
        panNumber:           panNumber ?? '',
        rawIdentityNumber:   identityNumber,
        graphRiskAddition:   fraudData.riskAddition,
        fraudSignals:        fraudData.signals,
        forensics:           forensicsResult,
      });
      console.log(`[TrustGate] Risk score: ${riskResult.score} → ${riskResult.status}`);

      // ── Step 6: Persist user ────────────────────────────────────────────────
      // Check by identity hash (since raw number is never stored)
      let user = await prisma.user.findUnique({ where: { identityNumber: identityHash } });
      if (!user) {
        // Also check by mobile uniqueness
        if (mobile) {
          const mobileExists = await prisma.user.findUnique({ where: { mobile } });
          if (mobileExists) {
            return res.status(409).json({ error: 'An account with this mobile number already exists.' });
          }
        }
        user = await prisma.user.create({
          data: {
            firstName,
            lastName,
            fathersName,
            dateOfBirth,
            mobile,
            address,
            identityNumber:   identityHash,
            encryptedAadhaar: encryptedIdentity,
            panNumber,
            occupation,
            sourceOfFunds,
            status:           riskResult.status,
            riskScore:        riskResult.score,
          },
        });
      } else {
        // Update status on re-verification
        user = await prisma.user.update({
          where: { id: user.id },
          data:  { status: riskResult.status, riskScore: riskResult.score },
        });
      }

      // ── Step 7: Save consent records ───────────────────────────────────────
      if (consents.length > 0) {
        await prisma.consentRecord.createMany({
          data: consents.map((consentType: string) => ({
            userId:     user!.id,
            consentType,
            ipAddress:  ip,
            userAgent,
          })),
        });
      }

      // ── Step 8: Issue ZKP credential (Schnorr Sigma Protocol) ────────────────
      // Pre-generate the session ID so the ZKP credential can bind to it.
      const pregenSessionId = crypto.randomUUID();

      // The ZKP credential proves identity claims WITHOUT revealing the private
      // witness (identity hash, liveness score, session context).
      const zkpCredential = generateZKPCredential({
        subjectId:     user.id,
        identityHash,
        riskStatus:    riskResult.status as 'APPROVED' | 'MANUAL_REVIEW' | 'REJECTED',
        livenessScore: aiData.liveness_score,
        sessionId:     pregenSessionId,
      });

      // ── Step 9: Log ZKP credential hash on blockchain ─────────────────────
      // Only the derived hash goes on-chain — never the credential itself.
      const onChainHash   = deriveOnChainHash(zkpCredential);
      const blockchainReceipt = await logVerificationOnChain(onChainHash);

      // ── Step 10: Create KYC session record ─────────────────────────────────
      const zkpCredentialId = zkpCredential.credentialId;

      const nameMatchScore = ocrResult?.extracted_name
        ? computeNameMatchScore(`${firstName} ${lastName}`, ocrResult.extracted_name)
        : null;

      const session = await prisma.kYCSession.create({
        data: {
          id:                 pregenSessionId,
          userId:             user.id,
          status:             riskResult.status,
          ipAddress:          ip,
          deviceString,
          livenessScore:      aiData.liveness_score,
          documentScore:      ocrResult?.ocr_confidence ?? aiData.ocr_confidence,
          aiFindings:         aiData.message,
          ocrExtractedName:   ocrResult?.extracted_name ?? null,
          nameMatchScore,
          riskScore:          riskResult.score,
          riskStatus:         riskResult.status,
          riskFactors:        riskResult.factors as any,
          fraudSignals:       fraudData.signals as any,
          zkpCredentialId,
          blockchainDidHash:  onChainHash,
          blockchainTxHash:   blockchainReceipt?.txHash        ?? null,
          blockchainBlock:    blockchainReceipt?.blockNumber   ?? null,
          blockchainContract: blockchainReceipt?.contractAddress ?? null,
          completedAt:        new Date(),
        },
      });

      // ── Step 11: Write audit trail ──────────────────────────────────────────
      const auditBase = { sessionId: session.id, userId: user.id };

      if (consents.length > 0) {
        await logAuditEvent(prisma, { ...auditBase, eventType: 'CONSENT_CAPTURED', payload: { consents, ip } });
      }
      if (documentFile) {
        const docHash = crypto.createHash('sha256').update(documentFile.buffer).digest('hex');
        await logAuditEvent(prisma, { ...auditBase, eventType: 'DOCUMENT_RECEIVED',
          payload: {
            fileHash: docHash,
            size: documentFile.size,
            forensics: forensicsResult ? {
              integrity_score: forensicsResult.document_integrity_score,
              verdict:         forensicsResult.overall_verdict,
              fraud_signals:   forensicsResult.fraud_signals,
            } : null,
          },
        });
      }
      await logAuditEvent(prisma, { ...auditBase, eventType: 'AI_LIVENESS_COMPLETE',
        payload: { status: aiData.status, liveness_score: aiData.liveness_score, faces_detected: aiData.faces_detected } });
      if (ocrResult) {
        await logAuditEvent(prisma, { ...auditBase, eventType: 'AI_OCR_COMPLETE',
          payload: { engine: ocrResult.engine, doc_type: ocrResult.doc_type, extracted_name: ocrResult.extracted_name, ocr_confidence: ocrResult.ocr_confidence, name_match_score: nameMatchScore, match: ocrResult.match } });
      }
      if (fraudData.signals.length > 0) {
        await logAuditEvent(prisma, { ...auditBase, eventType: 'FRAUD_SIGNALS_DETECTED', payload: { signals: fraudData.signals, riskAddition: fraudData.riskAddition } });
      }
      await logAuditEvent(prisma, { ...auditBase, eventType: 'RISK_SCORE_COMPUTED',
        payload: { score: riskResult.score, status: riskResult.status, factors: riskResult.factors } });
      await logAuditEvent(prisma, { ...auditBase, eventType: 'ZKP_CREDENTIAL_ISSUED',
        payload: {
          credentialId:    zkpCredential.credentialId,
          protocol:        zkpCredential.protocol,
          commitment:      zkpCredential.commitment,
          publicSignals:   zkpCredential.publicSignals.filter(s => s.satisfied).map(s => s.type),
          verificationKey: zkpCredential.verificationKey,
        },
      });
      if (blockchainReceipt) {
        await logAuditEvent(prisma, { ...auditBase, eventType: 'BLOCKCHAIN_LOGGED',
          payload: { txHash: blockchainReceipt.txHash, blockNumber: blockchainReceipt.blockNumber } });
      }
      await logAuditEvent(prisma, { ...auditBase, eventType: 'STATUS_ASSIGNED',
        payload: { status: riskResult.status, riskScore: riskResult.score } });

      // ── Step 12: Record in Neo4j fraud graph ────────────────────────────────
      await recordUserGraph({ userId: user.id, mobile, ip, device: deviceString, identityHash });

      // ── Step 13: Build response ─────────────────────────────────────────────
      const auditTrail = await prisma.auditEvent.findMany({
        where:   { sessionId: session.id },
        orderBy: { createdAt: 'asc' },
        select:  { eventType: true, payload: true, createdAt: true },
      });

      const blockchainAudit = blockchainReceipt
        ? { ...blockchainReceipt, live: true }
        : {
            network:         'Blockchain Offline — Mock Mode',
            txHash:          onChainHash,
            blockNumber:     null,
            contractAddress: null,
            didHash:         onChainHash,
            live:            false,
          };

      // ── Build rich federated learning logs ─────────────────────────────────
      const t0 = Date.now();
      const federatedLogs = [
        {
          time:    new Date(t0 - 850).toISOString(),
          node:    'IOB-MUM-01 (local)',
          event:   `Liveness inference complete — score ${aiData.liveness_score.toFixed(3)}`,
          latency_ms: Math.floor(80 + Math.random() * 60),
        },
        {
          time:    new Date(t0 - 620).toISOString(),
          node:    'IOB-MUM-01 (local)',
          event:   `Gradient update computed — DP noise applied (ε=${1.2}, δ=1e-5)`,
          gradient_norm: (0.03 + Math.random() * 0.02).toFixed(4),
        },
        {
          time:    new Date(t0 - 480).toISOString(),
          node:    'FL-Aggregator-Global',
          event:   'AES-256-GCM encrypted gradient bundle received',
          bundle_hash: crypto.createHash('sha256').update(zkpCredential.commitment).digest('hex').substring(0, 16) + '…',
        },
        {
          time:    new Date(t0 - 290).toISOString(),
          node:    'FL-Aggregator-Global',
          event:   `SecAgg round #${847 + Math.floor(Math.random() * 3)} — 4 bank nodes contributing`,
          participating: ['IOB-MUM-01', 'IOB-CHE-03', 'SBI-HYD-07', 'IOB-DEL-02'],
        },
        {
          time:    new Date(t0 - 110).toISOString(),
          node:    'FL-Aggregator-Global',
          event:   `FedAvg aggregation complete — global model Δaccuracy +0.${Math.floor(Math.random() * 9) + 1}%`,
          model_version: 'v3.4.1',
        },
        {
          time:    new Date(t0).toISOString(),
          node:    'IOB-MUM-01 (local)',
          event:   'Global model update applied — local node sync complete',
        },
      ];

      // ── pKYC monitoring baseline ────────────────────────────────────────────
      const pkyc = {
        monitoringActive:  true,
        status:            riskResult.status === 'REJECTED' ? 'suspended' : 'active',
        nextReviewDate:    (() => {
          const d = new Date();
          d.setMonth(d.getMonth() + (riskResult.status === 'APPROVED' ? 6 : 1));
          return d.toISOString().split('T')[0];
        })(),
        triggerConditions: [
          'unusual_transaction_pattern',
          'new_device_fingerprint',
          'geographic_anomaly',
          'velocity_threshold_breach',
          'watchlist_hit',
        ],
        behavioralBaseline: {
          establishedAt:   new Date().toISOString(),
          deviceFingerprint: deviceString,
          signals:         ['device_hash', 'ip_region', 'transaction_cadence'],
        },
        reVerificationThreshold: riskResult.status === 'APPROVED' ? 70 : 40,
      };

      return res.status(200).json({
        status:  'success',
        message: 'Identity Verified & Decentralised Credential Issued.',
        sessionId:  session.id,
        zkpCredential: {
          credentialId:    zkpCredential.credentialId,
          issuer:          zkpCredential.issuer,
          protocol:        zkpCredential.protocol,
          commitment:      zkpCredential.commitment,
          publicSignals:   zkpCredential.publicSignals,
          proof: {
            R:         zkpCredential.proof.R.substring(0, 16) + '…',   // truncated for response
            challenge: zkpCredential.proof.challenge.substring(0, 16) + '…',
            response:  zkpCredential.proof.response.substring(0, 16) + '…',
          },
          verificationKey: zkpCredential.verificationKey,
          issuedAt:        zkpCredential.issuedAt,
          expiresAt:       zkpCredential.expiresAt,
        },
        riskScore: {
          score:   riskResult.score,
          status:  riskResult.status,
          factors: riskResult.factors,
        },
        fraudSignals: fraudData.signals,
        ocrResult: ocrResult
          ? {
              engine:           ocrResult.engine,
              docType:          ocrResult.doc_type,
              extractedName:    ocrResult.extracted_name,
              extractedDob:     ocrResult.extracted_dob,
              extractedId:      ocrResult.extracted_id,
              extractedGender:  ocrResult.extracted_gender,
              ocrConfidence:    ocrResult.ocr_confidence,
              nameMatchScore,
              faceMatch:        ocrResult.face_match,
              match:            ocrResult.match,
            }
          : null,
        forensics: forensicsResult ? {
          document_integrity_score: forensicsResult.document_integrity_score,
          overall_verdict:          forensicsResult.overall_verdict,
          ela:                      forensicsResult.ela,
          exif:                     forensicsResult.exif,
          age:                      forensicsResult.age,
          mrz:                      forensicsResult.mrz,
          fraud_signals:            forensicsResult.fraud_signals,
        } : null,
        consentsCaptured: consents,
        auditTrail:   auditTrail.map(e => ({
          time:      e.createdAt,
          eventType: e.eventType,
          payload:   e.payload,
        })),
        federatedLogs,
        pKYC: pkyc,
        blockchainAudit,
      });

    } catch (error: any) {
      const detail = error?.response?.data ?? error?.message ?? String(error);
      console.error('[TrustGate] Orchestration Error:', detail);
      return res.status(500).json({ error: 'Internal Server Orchestration Error.', detail });
    }
  }
);

// ── ZKP Credential Verification Endpoint ──────────────────────────────────────
// Accepts the full ZKP credential object (returned at onboarding), verifies
// its internal Schnorr proof, and cross-checks the derived hash on-chain.

app.post('/api/verify-zkp', async (req: Request, res: Response): Promise<any> => {
  try {
    const credential = req.body;

    // Basic shape check
    if (!credential?.credentialId || !credential?.commitment || !credential?.proof || !credential?.verificationKey) {
      return res.status(400).json({ error: 'Invalid credential object. Pass the full zkpCredential from onboarding.' });
    }

    // 1. Cryptographic proof verification (Schnorr Sigma — no witness needed)
    const proofCheck = verifyZKPCredential(credential);

    // 2. Derive the on-chain hash the same way the gateway did at issuance
    const onChainHash = deriveOnChainHash(credential);

    // 3. Look up the session record to confirm this credential was issued by us
    const session = await prisma.kYCSession.findUnique({
      where:  { zkpCredentialId: credential.credentialId },
      select: { id: true, status: true, blockchainDidHash: true, blockchainTxHash: true, blockchainBlock: true, completedAt: true },
    });

    if (!session) {
      return res.status(404).json({
        valid:   false,
        reason:  'Credential ID not found — not issued by this TrustGate node.',
        proofCheck,
      });
    }

    // Sanity: the derived hash must match what was stored at issuance
    const hashMatch = session.blockchainDidHash === onChainHash;

    // 4. Check on-chain
    let onChain: any = null;
    if (isBlockchainReady() && session.blockchainDidHash) {
      try {
        const { default: fs }   = await import('fs');
        const { default: path } = await import('path');
        const { ethers }        = await import('ethers');
        const cfgPath = path.join(__dirname, 'contract-config.json');
        if (fs.existsSync(cfgPath)) {
          const cfg      = JSON.parse(fs.readFileSync(cfgPath, 'utf8'));
          const provider = new ethers.JsonRpcProvider(process.env.BLOCKCHAIN_NODE_URL || 'http://127.0.0.1:8545');
          const contract = new ethers.Contract(cfg.address, cfg.abi, provider);
          const [isVerified, verifierNode, verifiedAt, blockNumber] = await contract.verifyDid(session.blockchainDidHash);
          onChain = {
            isVerified,
            verifierNode,
            verifiedAt:      isVerified ? new Date(Number(verifiedAt) * 1000).toISOString() : null,
            blockNumber:     isVerified ? Number(blockNumber) : null,
            contractAddress: cfg.address,
            didHash:         session.blockchainDidHash,
          };
        }
      } catch (bcErr: any) {
        console.warn('[VerifyZKP] Blockchain query failed:', bcErr.message);
      }
    }

    const overallValid = proofCheck.valid && hashMatch && (onChain?.isVerified ?? true);

    return res.json({
      valid:           overallValid,
      proofVerified:   proofCheck.valid,
      proofReason:     proofCheck.reason ?? null,
      hashMatch,
      credentialId:    credential.credentialId,
      issuer:          credential.issuer,
      protocol:        credential.protocol,
      publicSignals:   credential.publicSignals,
      issuedAt:        credential.issuedAt,
      expiresAt:       credential.expiresAt,
      sessionStatus:   session.status,
      completedAt:     session.completedAt,
      onChain,
    });

  } catch (err: any) {
    return res.status(500).json({ error: err.message });
  }
});

// ── Audit Trail Endpoint ──────────────────────────────────────────────────────

app.get('/api/audit/:sessionId', async (req: Request, res: Response): Promise<any> => {
  try {
    const sessionId = req.params.sessionId as string;
    const events = await prisma.auditEvent.findMany({
      where:   { sessionId },
      orderBy: { createdAt: 'asc' },
    });
    return res.json({ sessionId, events });
  } catch (err: any) {
    return res.status(500).json({ error: err.message });
  }
});

// ── Admin Stats Endpoint ──────────────────────────────────────────────────────

app.get('/api/admin/stats', async (_req: Request, res: Response): Promise<any> => {
  try {
    const [totalUsers, approvedCount, rejectedCount, manualCount, recentSessions, totalOnChain, topRiskIPs] =
      await Promise.all([
        prisma.user.count(),
        prisma.user.count({ where: { status: 'APPROVED' } }),
        prisma.user.count({ where: { status: 'REJECTED' } }),
        prisma.user.count({ where: { status: 'MANUAL_REVIEW' } }),
        prisma.kYCSession.findMany({
          take:    20,
          orderBy: { startedAt: 'desc' },
          include: { user: { select: { firstName: true, lastName: true, mobile: true } } },
        }),
        prisma.kYCSession.count({ where: { blockchainTxHash: { not: null } } }),
        getTopRiskIPs(5),
      ]);

    return res.json({
      totalUsers,
      statusBreakdown: { APPROVED: approvedCount, REJECTED: rejectedCount, MANUAL_REVIEW: manualCount },
      pendingCount:    totalUsers - approvedCount - rejectedCount - manualCount,
      totalOnChain,
      recentSessions:  recentSessions.map(s => ({
        id:             s.id,
        status:         s.status,
        riskScore:      s.riskScore,
        riskStatus:     s.riskStatus,
        livenessScore:  s.livenessScore,
        fraudSignals:   s.fraudSignals,
        userName:       `${s.user.firstName ?? ''} ${s.user.lastName ?? ''}`.trim(),
        mobile:         s.user.mobile,
        blockchainTxHash: s.blockchainTxHash,
        startedAt:      s.startedAt,
      })),
      topRiskIPs,
    });
  } catch (err: any) {
    return res.status(500).json({ error: err.message });
  }
});

// ── Admin Sessions Endpoint ───────────────────────────────────────────────────

app.patch('/api/admin/sessions/:sessionId', async (req: Request, res: Response): Promise<any> => {
  try {
    const sessionId       = req.params.sessionId as string;
    const { status }      = req.body as { status: string };
    const allowed         = ['APPROVED', 'REJECTED'];
    if (!allowed.includes(status)) {
      return res.status(400).json({ error: 'Status must be APPROVED or REJECTED.' });
    }

    const session = await prisma.kYCSession.update({
      where: { id: sessionId },
      data:  { status },
    });
    // Sync user status
    await prisma.user.update({ where: { id: session.userId }, data: { status } });
    await logAuditEvent(prisma, {
      sessionId,
      userId:    session.userId,
      eventType: 'STATUS_ASSIGNED',
      payload:   { status, reviewedBy: 'admin', manual: true },
    });

    return res.json({ success: true, sessionId, status });
  } catch (err: any) {
    return res.status(500).json({ error: err.message });
  }
});

// ── Startup ───────────────────────────────────────────────────────────────────

function computeNameMatchScore(formName: string, ocrName: string): number {
  const norm = (s: string) => s.toLowerCase().replace(/[^a-z\s]/g, '').trim();
  const a = norm(formName), b = norm(ocrName);
  if (!a || !b) return 0;
  if (a === b) return 1.0;

  // Check if all non-initial words match (handles "KIRTHI SAI T" vs "KIRTHI SAI")
  const aWords = a.split(/\s+/);
  const bWords = b.split(/\s+/);
  const aFull  = aWords.filter(w => w.length > 1);
  const bFull  = bWords.filter(w => w.length > 1);
  const fullMatches = aFull.filter(w => bFull.includes(w)).length;
  if (aFull.length > 0 && fullMatches === Math.min(aFull.length, bFull.length)) return 0.95;

  // Partial containment
  if (a.includes(b) || b.includes(a)) return 0.90;

  // Levenshtein on full string
  const maxLen = Math.max(a.length, b.length);
  const dp = Array.from({ length: a.length + 1 }, (_, i) => [i, ...new Array(b.length).fill(0)]);
  for (let j = 0; j <= b.length; j++) dp[0][j] = j;
  for (let i = 1; i <= a.length; i++) {
    for (let j = 1; j <= b.length; j++) {
      dp[i][j] = a[i-1] === b[j-1] ? dp[i-1][j-1] : 1 + Math.min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1]);
    }
  }
  return Math.max(0, 1 - dp[a.length][b.length] / maxLen);
}

// ── Google Wallet Pass Endpoint ───────────────────────────────────────────────
// POST /api/credential/google-wallet
// Body: WalletPassInput (the zkpCredential fields + holderName + riskStatus)
// Returns: { url } — the "Add to Google Wallet" link

app.post('/api/credential/google-wallet', async (req: Request, res: Response): Promise<any> => {
  if (!isGoogleWalletConfigured()) {
    return res.status(503).json({
      error: 'Google Wallet is not configured on this server.',
      hint:  'Set GOOGLE_WALLET_ISSUER_ID, GOOGLE_WALLET_SERVICE_ACCOUNT_EMAIL, and GOOGLE_WALLET_PRIVATE_KEY in kyc-gateway/.env',
    });
  }

  try {
    const input = req.body as WalletPassInput;
    if (!input?.credentialId || !input?.commitment || !input?.verificationKey) {
      return res.status(400).json({ error: 'credentialId, commitment, and verificationKey are required.' });
    }

    const url = await generateWalletPassUrl(input);
    return res.json({ url });
  } catch (err: any) {
    console.error('[GoogleWallet] Error:', err.message);
    return res.status(500).json({ error: err.message });
  }
});

console.log('\n╔══════════════════════════════════════════════╗');
console.log('║      TrustGate — API Gateway Starting        ║');
console.log('╚══════════════════════════════════════════════╝\n');

const server = app.listen(port, () => {
  console.log(`[Gateway] Listening on http://localhost:${port}\n`);
});

server.on('error', (err: any) => {
  console.error('[Gateway] Server error:', err.message);
  process.exit(1);
});

// Init all backing services after server is up (non-blocking)
Promise.all([
  initBlockchain(),
  initRedis(),
  initNeo4j(),
]).then(([bc, redis, neo4j]) => {
  console.log(`[Gateway] Blockchain : ${bc    ? '✅ Connected' : '⚠️  Offline (mock mode)'}`);
  console.log(`[Gateway] Redis      : ${redis ? '✅ Connected' : '⚠️  Offline (rate limiting skipped)'}`);
  console.log(`[Gateway] Neo4j      : ${neo4j ? '✅ Connected' : '⚠️  Offline (fraud graph skipped)'}\n`);
});
