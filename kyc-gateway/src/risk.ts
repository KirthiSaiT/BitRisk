/**
 * risk.ts
 * Rule-based risk scoring engine with factor-level explainability.
 *
 * Scoring bands:
 *   0  – 30  → APPROVED
 *   31 – 60  → MANUAL_REVIEW
 *   61+      → REJECTED
 *
 * Each factor carries a weight and records whether it was triggered.
 * This gives regulators a clear, auditable reason for every decision.
 */

export interface RiskFactor {
  factor:    string;
  weight:    number;
  triggered: boolean;
  detail?:   string;
}

export interface RiskResult {
  score:   number;
  status:  'APPROVED' | 'MANUAL_REVIEW' | 'REJECTED';
  factors: RiskFactor[];
}

export interface ForensicsResult {
  ela?:  { forgery_score?: number; verdict?: string } | null;
  exif?: { exif_suspicion_score?: number; fraud_signals?: string[]; verdict?: string } | null;
  age?:  { age_mismatch_flag?: boolean; age_delta_years?: number; verdict?: string } | null;
  mrz?:  { mrz_detected?: boolean; valid?: boolean; verdict?: string } | null;
  document_integrity_score?: number;
}

export interface RiskInput {
  formFirstName:      string;
  formLastName:       string;
  ocrName?:           string | null;
  ocrIdMatch?:        boolean | null;    // Gemini: form ID vs document ID
  ocrDobMatch?:       boolean | null;    // Gemini: form DOB vs document DOB
  ocrFaceMatch?:      boolean | null;    // Gemini: selfie face vs document photo face
  ocrFatherNameMatch?:boolean | null;    // Gemini: father name match
  ocrAddressMatch?:   boolean | null;    // Gemini: address match
  ocrOverallVerdict?: string | null;     // PASS / FAIL / PARTIAL / INSUFFICIENT_DATA
  ocrFlags?:          string[];          // Specific concerns flagged by Gemini
  dateOfBirth:        string;            // ISO date string — for age ≥ 18 check
  panNumber:          string;            // For format validation
  rawIdentityNumber:  string;           // Plain Aadhaar — only for checksum; never stored
  graphRiskAddition:  number;           // Pre-computed from Neo4j fraud signals
  fraudSignals:       string[];
  forensics?:         ForensicsResult | null;
}

export function computeRiskScore(input: RiskInput): RiskResult {
  const factors: RiskFactor[] = [];
  let score = 0;

  // ── 1. Aadhaar Verhoeff checksum (weight: 30) ──────────────────────────────
  const idValid = verhoeffCheck(input.rawIdentityNumber);
  factors.push({
    factor:    'Aadhaar Verhoeff checksum',
    weight:    30,
    triggered: !idValid,
    detail:    idValid ? 'Check digit valid' : 'Check digit invalid — likely synthetic ID',
  });
  if (!idValid) score += 30;

  // ── 2. Name match between form and OCR (weight: 25) ───────────────────────
  if (input.ocrName && input.ocrName.trim().length > 0) {
    const formFull   = `${input.formFirstName} ${input.formLastName}`;
    const similarity = nameSimilarity(formFull, input.ocrName);
    const mismatch   = similarity < 0.60;
    factors.push({
      factor:    'Name match (form vs document OCR)',
      weight:    25,
      triggered: mismatch,
      detail:    `Similarity: ${(similarity * 100).toFixed(0)}%`,
    });
    if (mismatch) score += 25;
  } else {
    factors.push({
      factor:    'Name match (form vs document OCR)',
      weight:    25,
      triggered: false,
      detail:    'Document OCR not available — skipped',
    });
  }

  // ── 2b. Document ID match — Gemini OCR vs form input (weight: 30) ──────────
  if (input.ocrIdMatch !== null && input.ocrIdMatch !== undefined) {
    factors.push({
      factor:    'Document ID number match (Gemini OCR vs form)',
      weight:    30,
      triggered: !input.ocrIdMatch,
      detail:    input.ocrIdMatch
        ? 'ID number on document matches form input'
        : 'ID number on document does NOT match form input — possible identity fraud',
    });
    if (!input.ocrIdMatch) score += 30;
  }

  // ── 2b-2. Gemini face match: selfie vs document photo (weight: 40) ──────────
  if (input.ocrFaceMatch !== null && input.ocrFaceMatch !== undefined) {
    factors.push({
      factor:    'Face match: selfie vs document photo (Gemini)',
      weight:    40,
      triggered: !input.ocrFaceMatch,
      detail:    input.ocrFaceMatch
        ? 'Selfie face matches the photo on the document — same person confirmed'
        : 'Selfie face does NOT match document photo — possible identity theft',
    });
    if (!input.ocrFaceMatch) score += 40;
  }

  // ── 2c. Document DOB match — Gemini OCR vs form input (weight: 15) ──────────
  if (input.ocrDobMatch !== null && input.ocrDobMatch !== undefined) {
    factors.push({
      factor:    'Date of birth match (Gemini OCR vs form)',
      weight:    15,
      triggered: !input.ocrDobMatch,
      detail:    input.ocrDobMatch
        ? 'Date of birth on document matches form input'
        : 'Date of birth on document does NOT match form input',
    });
    if (!input.ocrDobMatch) score += 15;
  }

  // ── 2d. Father name match — Gemini (weight: 10) ────────────────────────────
  if (input.ocrFatherNameMatch !== null && input.ocrFatherNameMatch !== undefined) {
    factors.push({
      factor:    "Father's name match (Gemini OCR vs form)",
      weight:    10,
      triggered: !input.ocrFatherNameMatch,
      detail:    input.ocrFatherNameMatch
        ? "Father's name on document matches form input"
        : "Father's name on document does NOT match — possible identity mismatch",
    });
    if (!input.ocrFatherNameMatch) score += 10;
  }

  // ── 2e. Address match — Gemini (weight: 10) ────────────────────────────────
  if (input.ocrAddressMatch !== null && input.ocrAddressMatch !== undefined) {
    factors.push({
      factor:    'Address match (Gemini OCR vs form)',
      weight:    10,
      triggered: !input.ocrAddressMatch,
      detail:    input.ocrAddressMatch
        ? 'Address on document matches form input'
        : 'Address on document does NOT match form input',
    });
    if (!input.ocrAddressMatch) score += 10;
  }

  // ── 3. Neo4j graph fraud signals (weight: up to 70) ───────────────────────
  const graphTriggered = input.graphRiskAddition > 0;
  factors.push({
    factor:    'Fraud graph signals (IP / device / identity reuse)',
    weight:    70,
    triggered: graphTriggered,
    detail:    graphTriggered
      ? input.fraudSignals.join('; ')
      : 'No graph anomalies detected',
  });
  score += input.graphRiskAddition;

  // ── 4. Age verification — applicant must be ≥ 18 (weight: 20) ───────────────
  const dob      = new Date(input.dateOfBirth);
  const ageYears = (Date.now() - dob.getTime()) / (1000 * 60 * 60 * 24 * 365.25);
  const isAdult  = !isNaN(ageYears) && ageYears >= 18;
  factors.push({
    factor:    'Age verification (≥ 18 years)',
    weight:    20,
    triggered: !isAdult,
    detail:    isAdult
      ? `Age verified ≥ 18 (DOB: ${input.dateOfBirth})`
      : 'Applicant is under 18 — ineligible for account under RBI norms',
  });
  if (!isAdult) score += 20;

  // ── 5. PAN structural validation (weight: 15) ────────────────────────────
  const panResult = validatePan(input.panNumber, input.formLastName, input.formFirstName);
  factors.push({
    factor:    'PAN structural validation',
    weight:    15,
    triggered: !panResult.valid,
    detail:    panResult.reason,
  });
  if (!panResult.valid) score += 15;

  // ── 6. Document forensics (ELA + EXIF + Age-DOB + MRZ) ───────────────────
  if (input.forensics) {
    const f = input.forensics;

    // ELA forgery detection (weight: 25)
    const elaScore     = f.ela?.forgery_score ?? 0;
    const elaTriggered = elaScore > 0.5;
    factors.push({
      factor:    'Document ELA forgery detection',
      weight:    25,
      triggered: elaTriggered,
      detail:    elaTriggered
        ? `JPEG recompression error analysis flagged tampering (score: ${elaScore.toFixed(2)})`
        : `Document pixel integrity clean (score: ${elaScore.toFixed(2)})`,
    });
    if (elaTriggered) score += 25;

    // EXIF metadata forensics (weight: 10)
    const exifScore     = f.exif?.exif_suspicion_score ?? 0;
    const exifSignals   = f.exif?.fraud_signals ?? [];
    const exifTriggered = exifScore > 0.4;
    factors.push({
      factor:    'Document EXIF metadata forensics',
      weight:    10,
      triggered: exifTriggered,
      detail:    exifTriggered
        ? `Suspicious metadata: ${exifSignals.join(', ') || f.exif?.verdict}`
        : 'Document metadata appears genuine',
    });
    if (exifTriggered) score += 10;

    // Age vs DOB biometric cross-check (weight: 20)
    const ageMismatch = f.age?.age_mismatch_flag ?? false;
    factors.push({
      factor:    'Age biometric vs declared DOB',
      weight:    20,
      triggered: ageMismatch,
      detail:    f.age?.verdict ?? (ageMismatch ? 'Age mismatch detected' : 'Age consistent with DOB'),
    });
    if (ageMismatch) score += 20;

    // MRZ ICAO checksum validation (weight: 30)
    const mrzDetected = f.mrz?.mrz_detected ?? false;
    const mrzValid    = f.mrz?.valid ?? true;
    const mrzTriggered = mrzDetected && !mrzValid;
    factors.push({
      factor:    'MRZ ICAO checksum validation',
      weight:    30,
      triggered: mrzTriggered,
      detail:    !mrzDetected
        ? 'No MRZ zone detected (non-passport document)'
        : mrzValid
          ? 'MRZ check digits valid — document genuine'
          : `MRZ checksum failed — ${f.mrz?.verdict}`,
    });
    if (mrzTriggered) score += 30;
  }

  const capped  = Math.min(score, 100);
  const status  = capped <= 30 ? 'APPROVED' : capped <= 60 ? 'MANUAL_REVIEW' : 'REJECTED';

  return { score: capped, status, factors };
}

// ── PAN Structural Validator ──────────────────────────────────────────────────
// Validates the Income Tax Department's structural rules baked into every PAN.
// No external API — pure algorithmic checks, similar to Verhoeff for Aadhaar.
//
// PAN format:  A  A  A  T  S  9  9  9  9  C
//              ↑──┘  ↑  ↑  ↑──────────┘  ↑
//           series  type surname  seq     check
//
// Rules:
//   chars 1–3 : alphabetic series (AAA–ZZZ)
//   char  4   : taxpayer type — one of P C H F A T B L J G
//   char  5   : first letter of surname (type=P) or entity name
//   chars 6–9 : sequential number — must NOT be 0000
//   char  10  : alphabetic check character (A–Z)

const PAN_VALID_TYPES = new Set(['P','C','H','F','A','T','B','L','J','G']);

function validatePan(pan: string, formLastName: string, formFirstName = ''): { valid: boolean; reason: string } {
  const p = pan.toUpperCase().trim();

  // Rule 1 — basic format: 5 letters + 4 digits + 1 letter
  if (!/^[A-Z]{5}[0-9]{4}[A-Z]$/.test(p)) {
    return { valid: false, reason: 'Invalid format — must be AAAAA9999A (5 letters, 4 digits, 1 letter)' };
  }

  // Rule 2 — 4th character must be a recognised taxpayer type
  const taxpayerType = p[3];
  if (!PAN_VALID_TYPES.has(taxpayerType)) {
    return {
      valid:  false,
      reason: `Invalid taxpayer type '${taxpayerType}' at position 4 — must be one of P C H F A T B L J G`,
    };
  }

  // Rule 3 — sequential number (chars 6–9) cannot be 0000
  const seq = p.slice(5, 9);
  if (seq === '0000') {
    return { valid: false, reason: 'Invalid sequential number 0000 — no PAN is issued with this sequence' };
  }

  // Rule 4 — for individual PANs (type = 'P'), 5th char must match first letter of
  // either the surname OR the given name.  Many Indian PANs (esp. South Indian names)
  // are issued with the given name treated as the surname.
  if (taxpayerType === 'P') {
    const lastInitial  = formLastName.trim().toUpperCase()[0];
    const firstInitial = formFirstName.trim().toUpperCase()[0];
    // Accept PAN[4] matching any name initial to handle both naming conventions.
    const validInitials = new Set<string>();
    if (lastInitial  && /^[A-Z]$/.test(lastInitial))  validInitials.add(lastInitial);
    if (firstInitial && /^[A-Z]$/.test(firstInitial)) validInitials.add(firstInitial);
    if (validInitials.size > 0 && !validInitials.has(p[4])) {
      return {
        valid:  false,
        reason: `PAN surname initial '${p[4]}' does not match name initials (${[...validInitials].join('/')}) — possible fake or mismatched PAN`,
      };
    }
  }

  // Rule 5 — check digit (char 10) via reverse-engineered weighted sum
  // Algorithm:
  //   - Map each of the first 9 chars to a numeric value:
  //       A=1, B=2 ... Z=26 | 0=0, 1=1 ... 9=9
  //   - Multiply each value by alternating weights [1, 3, 1, 3 ...]
  //   - Sum all products → mod 36
  //   - 0–9  maps to '0'–'9'
  //   - 10–35 maps to 'A'–'Z'  (10=A, 11=B ... 35=Z)
  const checkResult = panCheckDigit(p);
  if (!checkResult.valid) {
    return {
      valid:  false,
      reason: `Check digit '${p[9]}' invalid — expected '${checkResult.expected}' (weighted sum mod 36)`,
    };
  }

  const typeLabels: Record<string, string> = {
    P: 'Individual', C: 'Company', H: 'HUF', F: 'Firm',
    A: 'AOP/BOI', T: 'Trust', B: 'BOI', L: 'Local Authority',
    J: 'Artificial Juridical Person', G: 'Government',
  };

  return {
    valid:  true,
    reason: `PAN fully valid — type: ${typeLabels[taxpayerType]}, surname initial: ${p[4]}, sequence: ${seq}, check digit: ${p[9]} ✓`,
  };
}

// ── PAN Check Digit (Weighted Sum mod 36) ────────────────────────────────────
// Maps first 9 chars → numeric values → weighted sum → mod 36 → expected char.
//
//  charValue:  A=1 B=2 ... Z=26 | 0=0 1=1 ... 9=9
//  weights:    alternating [1, 3] across positions 1–9
//  remainder:  sum % 36
//  0–9  → '0'–'9'
//  10–35 → 'A'(10) 'B'(11) ... 'Z'(35)

function panCheckDigit(p: string): { valid: boolean; expected: string } {
  const charValue = (c: string): number => {
    if (c >= '0' && c <= '9') return parseInt(c, 10);
    return c.charCodeAt(0) - 'A'.charCodeAt(0) + 1;  // A=1 ... Z=26
  };

  const weights = [1, 3, 1, 3, 1, 3, 1, 3, 1];
  let sum = 0;
  for (let i = 0; i < 9; i++) {
    sum += charValue(p[i]) * weights[i];
  }

  const remainder = sum % 36;
  const expected  = remainder <= 9
    ? String(remainder)
    : String.fromCharCode('A'.charCodeAt(0) + remainder - 10);

  return { valid: p[9] === expected, expected };
}

// ── Verhoeff Algorithm ────────────────────────────────────────────────────────
// Used to validate Aadhaar's last check digit.

const V_D = [
  [0,1,2,3,4,5,6,7,8,9],
  [1,2,3,4,0,6,7,8,9,5],
  [2,3,4,0,1,7,8,9,5,6],
  [3,4,0,1,2,8,9,5,6,7],
  [4,0,1,2,3,9,5,6,7,8],
  [5,9,8,7,6,0,4,3,2,1],
  [6,5,9,8,7,1,0,4,3,2],
  [7,6,5,9,8,2,1,0,4,3],
  [8,7,6,5,9,3,2,1,0,4],
  [9,8,7,6,5,4,3,2,1,0],
];

const V_P = [
  [0,1,2,3,4,5,6,7,8,9],
  [1,5,7,6,2,8,3,0,9,4],
  [5,8,0,3,7,9,6,1,4,2],
  [8,9,1,6,0,4,3,5,2,7],
  [9,4,5,3,1,2,6,8,7,0],
  [4,2,8,6,5,7,3,9,0,1],
  [2,7,9,3,8,0,6,4,1,5],
  [7,0,4,6,9,1,3,2,5,8],
];

function verhoeffCheck(num: string): boolean {
  if (!/^\d{12}$/.test(num)) return false;
  const digits = num.split('').map(Number).reverse();
  let c = 0;
  for (let i = 0; i < digits.length; i++) {
    c = V_D[c][V_P[i % 8][digits[i]]];
  }
  return c === 0;
}

// ── Name Similarity (normalised Levenshtein) ──────────────────────────────────

function nameSimilarity(a: string, b: string): number {
  const norm = (s: string) => s.toLowerCase().replace(/[^a-z\s]/g, '').trim();
  const na = norm(a);
  const nb = norm(b);
  if (!na || !nb) return 0;

  // Exact match after normalisation
  if (na === nb) return 1.0;
  // One contains the other (handles partial names on documents)
  if (na.includes(nb) || nb.includes(na)) return 0.9;

  const maxLen = Math.max(na.length, nb.length);
  const dist   = levenshtein(na, nb);
  return 1 - dist / maxLen;
}

function levenshtein(a: string, b: string): number {
  const m = a.length, n = b.length;
  const dp: number[][] = Array.from({ length: m + 1 }, (_, i) =>
    [i, ...new Array(n).fill(0)]
  );
  for (let j = 0; j <= n; j++) dp[0][j] = j;
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      dp[i][j] = a[i - 1] === b[j - 1]
        ? dp[i - 1][j - 1]
        : 1 + Math.min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1]);
    }
  }
  return dp[m][n];
}
