/**
 * blockchain.ts
 * Connects the TrustGate API Gateway to the local Hardhat EVM testnet.
 *
 * Flow:
 *   1. initBlockchain()   — called once at server start
 *   2. logVerificationOnChain(zkpDid)  — called after each successful KYC
 *
 * The ZKP DID JWT is never stored on-chain.
 * Only its keccak256 hash is committed, preserving the zero-knowledge guarantee.
 */

import { ethers } from 'ethers';
import * as fs   from 'fs';
import * as path from 'path';

// ── Well-known Hardhat Account #0 private key ──────────────────────────────
// This key is PUBLIC in every Hardhat project. Safe for local dev only.
const HARDHAT_DEV_KEY = '0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80';

let provider: ethers.JsonRpcProvider | null = null;
let contract:  ethers.Contract         | null = null;
let contractAddress = '';
let blockchainReady = false;

// ── Init ──────────────────────────────────────────────────────────────────────

export async function initBlockchain(): Promise<boolean> {
  try {
    const nodeUrl = process.env.BLOCKCHAIN_NODE_URL || 'http://127.0.0.1:8545';
    provider = new ethers.JsonRpcProvider(nodeUrl);

    // Fail fast — if the node is not running this throws immediately
    const blockNumber = await provider.getBlockNumber();
    console.log(`[Blockchain] Hardhat node reachable — current block: ${blockNumber}`);

    const privateKey = process.env.DEPLOYER_PRIVATE_KEY || HARDHAT_DEV_KEY;
    const signer     = new ethers.Wallet(privateKey, provider);

    const configPath = path.join(__dirname, 'contract-config.json');
    if (!fs.existsSync(configPath)) {
      console.warn('[Blockchain] contract-config.json not found.');
      console.warn('[Blockchain] Run: cd kyc-blockchain && npm run deploy');
      return false;
    }

    const config = JSON.parse(fs.readFileSync(configPath, 'utf8'));
    contract        = new ethers.Contract(config.address, config.abi, signer);
    contractAddress = config.address;
    blockchainReady = true;

    const total = await contract.getTotalVerifications();
    console.log(`[Blockchain] TrustGateLedger at ${contractAddress}`);
    console.log(`[Blockchain] Total on-chain verifications so far: ${total}`);

    return true;
  } catch (err: any) {
    console.warn(`[Blockchain] Unavailable — ${err.message}`);
    console.warn('[Blockchain] Onboarding will continue with mock audit data.');
    return false;
  }
}

// ── Write ─────────────────────────────────────────────────────────────────────

export interface BlockchainReceipt {
  txHash:          string;
  blockNumber:     number;
  contractAddress: string;
  didHash:         string;
  network:         string;
}

/**
 * Log a ZKP credential's on-chain hash.
 * @param onChainHash  Pre-computed `0x`-prefixed 32-byte hex hash (from zkp.ts:deriveOnChainHash)
 *                     This is SHA-256(credentialId || commitment || verificationKey).
 *                     The ZKP credential itself NEVER goes on-chain — only this hash.
 */
export async function logVerificationOnChain(onChainHash: string): Promise<BlockchainReceipt | null> {
  if (!blockchainReady || !contract) return null;

  try {
    // If caller passed a 0x-prefixed 32-byte hash, use it directly as the bytes32 input.
    // Otherwise keccak256 the raw string (legacy fallback).
    const didHash = /^0x[0-9a-fA-F]{64}$/.test(onChainHash)
      ? onChainHash
      : ethers.keccak256(ethers.toUtf8Bytes(onChainHash));

    console.log(`[Blockchain] Submitting ZKP hash: ${didHash.substring(0, 18)}…`);
    const tx      = await contract.logVerification(didHash);
    const receipt = await tx.wait();

    console.log(`[Blockchain] ✅ Mined in block ${receipt.blockNumber} | tx: ${receipt.hash}`);

    return {
      txHash:          receipt.hash,
      blockNumber:     receipt.blockNumber,
      contractAddress: contractAddress,
      didHash:         didHash,
      network:         'Hardhat Local Testnet (chainId 31337)'
    };
  } catch (err: any) {
    console.error('[Blockchain] Transaction failed:', err.message);
    return null;
  }
}

export function isBlockchainReady(): boolean {
  return blockchainReady;
}
