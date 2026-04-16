/**
 * audit.ts
 * Granular step-by-step audit logger.
 * Every event in the KYC lifecycle is recorded with a timestamp and payload.
 * This gives regulators a full chain of custody per session.
 *
 * Event types:
 *   CONSENT_CAPTURED        — user consented to data processing
 *   DOCUMENT_RECEIVED       — document image uploaded (file hash logged, not contents)
 *   AI_LIVENESS_COMPLETE    — selfie liveness result
 *   AI_OCR_COMPLETE         — document OCR result
 *   RISK_SCORE_COMPUTED     — risk score + factor breakdown
 *   FRAUD_SIGNALS_DETECTED  — Neo4j returned fraud signals
 *   BLOCKCHAIN_LOGGED       — DID hash committed on-chain
 *   STATUS_ASSIGNED         — final KYC status decision
 */

import { PrismaClient } from '@prisma/client';

export async function logAuditEvent(
  prisma:    PrismaClient,
  params: {
    sessionId?: string;
    userId?:    string;
    eventType:  string;
    payload?:   Record<string, unknown>;
  }
): Promise<void> {
  try {
    await prisma.auditEvent.create({
      data: {
        sessionId: params.sessionId ?? null,
        userId:    params.userId    ?? null,
        eventType: params.eventType,
        payload:   (params.payload ?? {}) as any,
      },
    });
  } catch (err: any) {
    // Audit logging must never crash the main flow
    console.error('[Audit] Failed to write event:', err.message);
  }
}
