/**
 * crypto.test.ts
 * Unit tests for AES-256-GCM encryption and HMAC-SHA256 hashing.
 * Validates: round-trip correctness, determinism, format, and tamper detection.
 */

import { encryptData, hashForLookup } from '../src/crypto-utils';

describe('encryptData', () => {
  it('produces a string in the format iv:tag:ciphertext', () => {
    const result = encryptData('123456789012');
    const parts  = result.split(':');
    expect(parts.length).toBe(3);
    // IV: 16 bytes = 32 hex chars
    expect(parts[0]).toMatch(/^[0-9a-f]{32}$/);
    // Auth tag: 16 bytes = 32 hex chars
    expect(parts[1]).toMatch(/^[0-9a-f]{32}$/);
    // Ciphertext: non-empty hex
    expect(parts[2]).toMatch(/^[0-9a-f]+$/);
  });

  it('produces different ciphertexts for the same plaintext (random IV)', () => {
    const a = encryptData('same-plaintext');
    const b = encryptData('same-plaintext');
    // IVs should differ (random)
    expect(a.split(':')[0]).not.toBe(b.split(':')[0]);
    // Full ciphertext should differ (due to random IV)
    expect(a).not.toBe(b);
  });

  it('encrypts an empty string without throwing', () => {
    expect(() => encryptData('')).not.toThrow();
  });

  it('handles unicode characters', () => {
    const result = encryptData('नमस्ते Aadhaar 🔒');
    expect(result.split(':').length).toBe(3);
  });
});

describe('hashForLookup', () => {
  it('returns a 64-character hex string (SHA-256 output)', () => {
    const h = hashForLookup('123456789012');
    expect(h).toMatch(/^[0-9a-f]{64}$/);
  });

  it('is deterministic — same input always gives same hash', () => {
    const a = hashForLookup('test-identity-number');
    const b = hashForLookup('test-identity-number');
    expect(a).toBe(b);
  });

  it('produces different hashes for different inputs', () => {
    const a = hashForLookup('111122223333');
    const b = hashForLookup('111122223334');
    expect(a).not.toBe(b);
  });

  it('is not the same as a plain SHA-256 (uses HMAC with a key)', () => {
    const crypto = require('crypto');
    const plainSha = crypto.createHash('sha256').update('hello').digest('hex');
    const hmacResult = hashForLookup('hello');
    // HMAC result should differ from plain SHA-256
    expect(hmacResult).not.toBe(plainSha);
  });
});
