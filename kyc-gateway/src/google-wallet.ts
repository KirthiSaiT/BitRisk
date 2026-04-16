/**
 * google-wallet.ts — Google Wallet Generic Pass integration
 * ==========================================================
 * Creates a signed "Add to Google Wallet" URL for a ZKP credential.
 *
 * Environment variables required (.env):
 *   GOOGLE_WALLET_ISSUER_ID          — numeric issuer ID from Google Pay & Wallet Console
 *   GOOGLE_WALLET_SERVICE_ACCOUNT_EMAIL — service account e-mail
 *   GOOGLE_WALLET_PRIVATE_KEY        — RSA private key (PEM), newlines as \n
 *
 * Registration: https://pay.google.com/business/console
 * API docs: https://developers.google.com/wallet/generic
 */

import crypto from 'crypto';
import axios  from 'axios';

const WALLET_API = 'https://walletobjects.googleapis.com/walletobjects/v1';
const CLASS_SUFFIX = 'trustgate_kyc_v1';

// ── Types ──────────────────────────────────────────────────────────────────────

export interface WalletPassInput {
  credentialId:    string;   // did:trustgate:zkp:xxx
  holderName:      string;   // shown as card header
  commitment:      string;
  verificationKey: string;
  publicSignals:   { type: string; satisfied: boolean }[];
  issuer:          string;
  issuedAt:        string;
  expiresAt:       string;
  riskStatus:      string;
}

// ── Config check ──────────────────────────────────────────────────────────────

export function isGoogleWalletConfigured(): boolean {
  return !!(
    process.env.GOOGLE_WALLET_ISSUER_ID &&
    process.env.GOOGLE_WALLET_SERVICE_ACCOUNT_EMAIL &&
    process.env.GOOGLE_WALLET_PRIVATE_KEY
  );
}

// ── RS256 JWT signing (no external JWT library needed) ─────────────────────────

function signRS256(payload: object, privateKeyPem: string): string {
  const header  = Buffer.from(JSON.stringify({ alg: 'RS256', typ: 'JWT' })).toString('base64url');
  const body    = Buffer.from(JSON.stringify(payload)).toString('base64url');
  const signer  = crypto.createSign('RSA-SHA256');
  signer.update(`${header}.${body}`);
  const sig     = signer.sign(privateKeyPem, 'base64url');
  return `${header}.${body}.${sig}`;
}

// ── Google OAuth2 access token (service account) ──────────────────────────────

async function getServiceAccountToken(): Promise<string> {
  const email      = process.env.GOOGLE_WALLET_SERVICE_ACCOUNT_EMAIL!;
  const privateKey = process.env.GOOGLE_WALLET_PRIVATE_KEY!.replace(/\\n/g, '\n');
  const scope      = 'https://www.googleapis.com/auth/wallet_object.issuer';

  const now = Math.floor(Date.now() / 1000);
  const claim = {
    iss:   email,
    sub:   email,
    aud:   'https://oauth2.googleapis.com/token',
    iat:   now,
    exp:   now + 3600,
    scope,
  };

  const assertion = signRS256(claim, privateKey);

  const res = await axios.post(
    'https://oauth2.googleapis.com/token',
    new URLSearchParams({
      grant_type: 'urn:ietf:params:oauth:grant-type:jwt-bearer',
      assertion,
    }).toString(),
    { headers: { 'Content-Type': 'application/x-www-form-urlencoded' } }
  );

  return res.data.access_token as string;
}

// ── Pass Class (create once, idempotent) ──────────────────────────────────────

async function ensurePassClass(issuerId: string, token: string): Promise<void> {
  const classId = `${issuerId}.${CLASS_SUFFIX}`;

  const passClass = {
    id:          classId,
    issuerName:  'Indian Overseas Bank — TrustGate KYC',
    reviewStatus: 'UNDER_REVIEW',
    hexBackgroundColor: '#003087',
    multipleDevicesAndHoldersAllowedStatus: 'ONE_USER_ALL_DEVICES',
  };

  try {
    await axios.get(`${WALLET_API}/genericClass/${classId}`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    // Class already exists — nothing to do
  } catch (err: any) {
    if (err?.response?.status === 404) {
      await axios.post(`${WALLET_API}/genericClass`, passClass, {
        headers: { Authorization: `Bearer ${token}` },
      });
    }
    // Ignore other errors (e.g. permission issues in sandbox)
  }
}

// ── Build Pass Object ─────────────────────────────────────────────────────────

function buildPassObject(issuerId: string, input: WalletPassInput): object {
  const classId    = `${issuerId}.${CLASS_SUFFIX}`;
  // Wallet object IDs must be alphanumeric + dot/underscore — sanitize credentialId
  const objectId   = `${issuerId}.${input.credentialId.replace(/[^a-zA-Z0-9_.]/g, '_')}`;
  const satisfiedClaims = input.publicSignals
    .filter(s => s.satisfied)
    .map(s => s.type.replace(/_/g, ' '))
    .join(' · ');

  return {
    id:      objectId,
    classId,
    genericType: 'GENERIC_TYPE_UNSPECIFIED',
    hexBackgroundColor: '#003087',
    cardTitle: {
      defaultValue: { language: 'en-US', value: 'IOB Digital KYC' },
    },
    subheader: {
      defaultValue: { language: 'en-US', value: 'Zero-Knowledge Proof Credential' },
    },
    header: {
      defaultValue: { language: 'en-US', value: input.holderName || 'Verified Holder' },
    },
    barcode: {
      type:  'QR_CODE',
      value: input.credentialId,
      alternateText: input.credentialId,
    },
    textModulesData: [
      {
        id:     'claims',
        header: 'VERIFIED CLAIMS',
        body:   satisfiedClaims || 'None',
      },
      {
        id:     'commitment',
        header: 'COMMITMENT (C)',
        body:   input.commitment.substring(0, 32) + '…',
      },
      {
        id:     'vk',
        header: 'VERIFICATION KEY (VK)',
        body:   input.verificationKey.substring(0, 32) + '…',
      },
      {
        id:     'risk',
        header: 'RISK STATUS',
        body:   input.riskStatus.replace('_', ' '),
      },
      {
        id:     'issued',
        header: 'ISSUED',
        body:   new Date(input.issuedAt).toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' }),
      },
      {
        id:     'expires',
        header: 'EXPIRES',
        body:   new Date(input.expiresAt).toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' }),
      },
      {
        id:     'issuer',
        header: 'ISSUED BY',
        body:   input.issuer,
      },
    ],
    state: 'ACTIVE',
  };
}

// ── Main export ───────────────────────────────────────────────────────────────

/**
 * Generate a signed "Add to Google Wallet" URL for a ZKP credential.
 * Returns the URL the frontend should navigate to.
 */
export async function generateWalletPassUrl(input: WalletPassInput): Promise<string> {
  const issuerId   = process.env.GOOGLE_WALLET_ISSUER_ID!;
  const privateKey = process.env.GOOGLE_WALLET_PRIVATE_KEY!.replace(/\\n/g, '\n');
  const email      = process.env.GOOGLE_WALLET_SERVICE_ACCOUNT_EMAIL!;

  const token = await getServiceAccountToken();
  await ensurePassClass(issuerId, token);

  const passObject = buildPassObject(issuerId, input);

  // Build the "Save to Wallet" JWT — signed with service account key
  const now = Math.floor(Date.now() / 1000);
  const walletJwt = signRS256(
    {
      iss:     email,
      aud:     'google',
      typ:     'savetowallet',
      iat:     now,
      payload: { genericObjects: [passObject] },
    },
    privateKey,
  );

  return `https://pay.google.com/gp/v/save/${walletJwt}`;
}
