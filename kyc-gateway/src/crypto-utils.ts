/**
 * crypto-utils.ts
 * AES-256-GCM encryption for PII fields (identity number / Aadhaar).
 * HMAC-SHA256 for deterministic lookup hashes (uniqueness checks without plaintext).
 */

import crypto from 'crypto';

const ALGORITHM = 'aes-256-gcm';

// Derive a 32-byte key from the env var. If missing, generate one per process
// (warn: encrypted values won't survive restarts — set ENCRYPTION_KEY in .env).
function deriveKey(): Buffer {
  const raw = process.env.ENCRYPTION_KEY;
  if (!raw) {
    console.warn('[Crypto] ENCRYPTION_KEY not set — using ephemeral key. Set it in .env for persistence.');
    return crypto.randomBytes(32);
  }
  // Accept 64-char hex (32 bytes) or arbitrary string (hashed to 32 bytes)
  if (/^[0-9a-fA-F]{64}$/.test(raw)) {
    return Buffer.from(raw, 'hex');
  }
  return crypto.createHash('sha256').update(raw).digest();
}

const KEY = deriveKey();

/**
 * Encrypt plaintext with AES-256-GCM.
 * Returns: "iv_hex:tag_hex:ciphertext_hex"
 */
export function encryptData(plaintext: string): string {
  const iv       = crypto.randomBytes(16);
  const cipher   = crypto.createCipheriv(ALGORITHM, KEY, iv);
  const encrypted = Buffer.concat([cipher.update(plaintext, 'utf8'), cipher.final()]);
  const tag      = cipher.getAuthTag();
  return `${iv.toString('hex')}:${tag.toString('hex')}:${encrypted.toString('hex')}`;
}

/**
 * HMAC-SHA256 of the plaintext — deterministic, used for unique DB lookups.
 * The hash cannot be reversed to recover the original value.
 */
export function hashForLookup(plaintext: string): string {
  return crypto.createHmac('sha256', KEY).update(plaintext).digest('hex');
}
