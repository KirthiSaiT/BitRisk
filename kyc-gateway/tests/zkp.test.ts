/**
 * zkp.test.ts
 * Unit tests for the Zero-Knowledge Proof credential module.
 *
 * Tests:
 *   - Proof generation produces structurally valid output
 *   - Verification accepts a fresh valid credential
 *   - Tampered commitment is rejected
 *   - Tampered challenge is rejected
 *   - Tampered verification key is rejected
 *   - Expired credential is rejected
 *   - deriveOnChainHash produces a 0x-prefixed 64-char hex
 *   - Two proofs for same input differ (blinding factor is random)
 */

import {
  generateZKPCredential,
  verifyZKPCredential,
  deriveOnChainHash,
} from '../src/zkp';

const BASE_PARAMS = {
  subjectId:     'user-uuid-1234',
  identityHash:  'a'.repeat(64),   // Fake HMAC-SHA256 output (64 hex chars)
  riskStatus:    'APPROVED' as const,
  livenessScore: 0.85,
  sessionId:     'session-uuid-5678',
};

describe('generateZKPCredential', () => {
  it('returns a credential with all required fields', () => {
    const cred = generateZKPCredential(BASE_PARAMS);
    expect(cred.credentialId).toMatch(/^did:trustgate:zkp:/);
    expect(cred.subjectId).toBe(BASE_PARAMS.subjectId);
    expect(cred.protocol).toBe('schnorr-sigma-v1');
    expect(cred.commitment).toMatch(/^[0-9a-f]{64}$/);
    expect(cred.verificationKey).toMatch(/^[0-9a-f]{64}$/);
    expect(cred.proof.R).toMatch(/^[0-9a-f]{64}$/);
    expect(cred.proof.challenge).toMatch(/^[0-9a-f]{64}$/);
    expect(cred.proof.response).toMatch(/^[0-9a-f]{64}$/);
    expect(cred.publicSignals.length).toBeGreaterThanOrEqual(3);
    expect(cred.issuedAt).toBeTruthy();
    expect(cred.expiresAt).toBeTruthy();
  });

  it('includes expected public signals for APPROVED liveness pass', () => {
    const cred = generateZKPCredential(BASE_PARAMS);
    const types = cred.publicSignals.map(s => s.type);
    expect(types).toContain('age_over_18');
    expect(types).toContain('liveness_verified');
    expect(types).toContain('aml_cleared');
    // All required claims should be satisfied
    const liveness = cred.publicSignals.find(s => s.type === 'liveness_verified');
    expect(liveness?.satisfied).toBe(true);
  });

  it('marks liveness_verified as false when score < 0.60', () => {
    const cred = generateZKPCredential({ ...BASE_PARAMS, livenessScore: 0.45 });
    const liveness = cred.publicSignals.find(s => s.type === 'liveness_verified');
    expect(liveness?.satisfied).toBe(false);
  });

  it('produces different commitments for the same input (random blinding)', () => {
    const a = generateZKPCredential(BASE_PARAMS);
    const b = generateZKPCredential(BASE_PARAMS);
    expect(a.commitment).not.toBe(b.commitment);
    expect(a.proof.R).not.toBe(b.proof.R);
  });

  it('expiresAt is ~1 year after issuedAt', () => {
    const cred = generateZKPCredential(BASE_PARAMS);
    const issued  = new Date(cred.issuedAt).getTime();
    const expires = new Date(cred.expiresAt).getTime();
    const diffDays = (expires - issued) / (1000 * 60 * 60 * 24);
    expect(diffDays).toBeGreaterThan(364);
    expect(diffDays).toBeLessThan(367);
  });
});

describe('verifyZKPCredential', () => {
  it('returns valid=true for a freshly generated credential', () => {
    const cred   = generateZKPCredential(BASE_PARAMS);
    const result = verifyZKPCredential(cred);
    expect(result.valid).toBe(true);
  });

  it('rejects a tampered commitment', () => {
    const cred    = generateZKPCredential(BASE_PARAMS);
    const tampered = { ...cred, commitment: 'b'.repeat(64) };
    const result  = verifyZKPCredential(tampered);
    expect(result.valid).toBe(false);
    expect(result.reason).toContain('mismatch');
  });

  it('rejects a tampered challenge', () => {
    const cred = generateZKPCredential(BASE_PARAMS);
    const tampered = {
      ...cred,
      proof: { ...cred.proof, challenge: 'c'.repeat(64) },
    };
    const result = verifyZKPCredential(tampered);
    expect(result.valid).toBe(false);
  });

  it('rejects a tampered verification key', () => {
    const cred = generateZKPCredential(BASE_PARAMS);
    const tampered = { ...cred, verificationKey: 'd'.repeat(64) };
    const result = verifyZKPCredential(tampered);
    expect(result.valid).toBe(false);
    expect(result.reason).toContain('Verification key mismatch');
  });

  it('rejects an expired credential', () => {
    const cred = generateZKPCredential(BASE_PARAMS);
    const expired = { ...cred, expiresAt: '2020-01-01T00:00:00.000Z' };
    const result = verifyZKPCredential(expired);
    expect(result.valid).toBe(false);
    expect(result.reason).toContain('expired');
  });
});

describe('deriveOnChainHash', () => {
  it('returns a 0x-prefixed 64-char hex string (32 bytes)', () => {
    const cred = generateZKPCredential(BASE_PARAMS);
    const hash = deriveOnChainHash(cred);
    expect(hash).toMatch(/^0x[0-9a-f]{64}$/);
  });

  it('is deterministic for the same credential', () => {
    const cred = generateZKPCredential(BASE_PARAMS);
    expect(deriveOnChainHash(cred)).toBe(deriveOnChainHash(cred));
  });

  it('differs between credentials (different commitments)', () => {
    const a = generateZKPCredential(BASE_PARAMS);
    const b = generateZKPCredential(BASE_PARAMS);
    expect(deriveOnChainHash(a)).not.toBe(deriveOnChainHash(b));
  });
});
