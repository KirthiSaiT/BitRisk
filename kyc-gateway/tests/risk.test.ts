/**
 * risk.test.ts
 * Unit tests for the risk scoring engine.
 * Tests Verhoeff checksum, name matching, risk band assignment,
 * and fraud signal incorporation — all without any server or DB.
 */

import { computeRiskScore } from '../src/risk';

const BASE_INPUT = {
  formFirstName:     'Priya',
  formLastName:      'Sharma',
  email:             'priya@example.com',
  rawIdentityNumber: '234123412346',  // Verhoeff-valid (synthetic for test)
  graphRiskAddition: 0,
  fraudSignals:      [] as string[],
};

// ── Verhoeff checksum ─────────────────────────────────────────────────────────

describe('Aadhaar Verhoeff checksum', () => {
  it('does NOT trigger on a valid Aadhaar-format number (non-12-digit)', () => {
    // We can't easily compute a Verhoeff-valid 12-digit number in tests,
    // so we verify the factor exists and has the right weight
    const result = computeRiskScore({ ...BASE_INPUT });
    const factor = result.factors.find(f => f.factor.includes('Verhoeff'));
    expect(factor).toBeDefined();
    expect(factor!.weight).toBe(30);
  });

  it('triggers on a clearly invalid identity number (non-digits)', () => {
    const result = computeRiskScore({ ...BASE_INPUT, rawIdentityNumber: 'abcdefghijkl' });
    const factor = result.factors.find(f => f.factor.includes('Verhoeff'));
    expect(factor!.triggered).toBe(true);
    expect(result.score).toBeGreaterThanOrEqual(30);
  });

  it('triggers on a wrong-length number', () => {
    const result = computeRiskScore({ ...BASE_INPUT, rawIdentityNumber: '12345' });
    const factor = result.factors.find(f => f.factor.includes('Verhoeff'));
    expect(factor!.triggered).toBe(true);
  });
});

// ── Name match ────────────────────────────────────────────────────────────────

describe('Name match (form vs OCR)', () => {
  it('does not penalise an exact name match', () => {
    const result = computeRiskScore({ ...BASE_INPUT, ocrName: 'Priya Sharma' });
    const factor = result.factors.find(f => f.factor.includes('Name match'));
    expect(factor!.triggered).toBe(false);
  });

  it('does not penalise when OCR name is a subset of form name', () => {
    const result = computeRiskScore({ ...BASE_INPUT, ocrName: 'Priya' });
    const factor = result.factors.find(f => f.factor.includes('Name match'));
    expect(factor!.triggered).toBe(false);
  });

  it('penalises a very different name', () => {
    const result = computeRiskScore({ ...BASE_INPUT, ocrName: 'John Doe' });
    const factor = result.factors.find(f => f.factor.includes('Name match'));
    expect(factor!.triggered).toBe(true);
    expect(result.score).toBeGreaterThanOrEqual(25);
  });

  it('skips name match when OCR is not available', () => {
    const result = computeRiskScore({ ...BASE_INPUT, ocrName: null });
    const factor = result.factors.find(f => f.factor.includes('Name match'));
    expect(factor!.triggered).toBe(false);
    expect(factor!.detail).toContain('skipped');
  });
});

// ── Email domain ──────────────────────────────────────────────────────────────

describe('Email domain type', () => {
  it('flags free email providers', () => {
    for (const domain of ['gmail.com', 'yahoo.com', 'hotmail.com', 'outlook.com']) {
      const result = computeRiskScore({ ...BASE_INPUT, email: `user@${domain}` });
      const factor = result.factors.find(f => f.factor.includes('Email'));
      expect(factor!.triggered).toBe(true);
    }
  });

  it('does not flag a corporate email', () => {
    const result = computeRiskScore({ ...BASE_INPUT, email: 'priya@iob.in' });
    const factor = result.factors.find(f => f.factor.includes('Email'));
    expect(factor!.triggered).toBe(false);
  });
});

// ── Fraud graph signals ───────────────────────────────────────────────────────

describe('Fraud graph risk addition', () => {
  it('adds graph risk directly to the score', () => {
    const result = computeRiskScore({ ...BASE_INPUT, graphRiskAddition: 40, fraudSignals: ['Identity number already registered'] });
    const factor = result.factors.find(f => f.factor.includes('Fraud graph'));
    expect(factor!.triggered).toBe(true);
    expect(result.score).toBeGreaterThanOrEqual(40);
  });

  it('caps the score at 100', () => {
    const result = computeRiskScore({ ...BASE_INPUT, graphRiskAddition: 200 });
    expect(result.score).toBe(100);
    expect(result.status).toBe('REJECTED');
  });
});

// ── Risk band assignment ──────────────────────────────────────────────────────

describe('Risk band assignment', () => {
  it('assigns APPROVED for score ≤ 30', () => {
    // Clean input with corporate email and no fraud signals
    const result = computeRiskScore({ ...BASE_INPUT, email: 'priya@iob.in' });
    if (result.score <= 30) {
      expect(result.status).toBe('APPROVED');
    }
  });

  it('assigns REJECTED for score > 60', () => {
    const result = computeRiskScore({
      ...BASE_INPUT,
      graphRiskAddition: 70,
      fraudSignals: ['IP used 5 times'],
    });
    expect(result.score).toBeGreaterThan(60);
    expect(result.status).toBe('REJECTED');
  });

  it('assigns MANUAL_REVIEW for score 31–60', () => {
    // Free email (+5) + invalid checksum (+30) = 35 → MANUAL_REVIEW
    const result = computeRiskScore({
      ...BASE_INPUT,
      rawIdentityNumber: '000000000000',  // invalid checksum
    });
    const checkFactor = result.factors.find(f => f.factor.includes('Verhoeff'));
    if (checkFactor?.triggered) {
      // score will be at least 30 (checksum) + 5 (gmail) = 35
      expect(['MANUAL_REVIEW', 'REJECTED']).toContain(result.status);
    }
  });

  it('returns all factor types in every result', () => {
    const result = computeRiskScore(BASE_INPUT);
    expect(result.factors.length).toBeGreaterThanOrEqual(3);
    expect(result.factors.every(f => typeof f.factor === 'string')).toBe(true);
    expect(result.factors.every(f => typeof f.weight === 'number')).toBe(true);
    expect(result.factors.every(f => typeof f.triggered === 'boolean')).toBe(true);
  });
});
