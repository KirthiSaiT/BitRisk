// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/**
 * @title TrustGateLedger
 * @notice Immutable on-chain audit ledger for Zero-Knowledge KYC verifications.
 *
 * Instead of storing raw PII, the gateway submits a keccak256 hash of the
 * ZKP DID credential JWT.  The hash is permanently recorded with the
 * verifier address and timestamp — provable without revealing the identity.
 *
 * Architecture role:
 *   kyc-gateway  →  logVerification(didHash)  →  Hardhat EVM  →  event log
 */
contract TrustGateLedger {

    // ─── Structs ──────────────────────────────────────────────────────────────

    struct KYCRecord {
        address verifierNode;   // Gateway wallet that submitted the proof
        uint256 verifiedAt;     // Block timestamp
        uint256 blockNumber;    // Block where the record was written
        bool    exists;         // Guard against double-registration
    }

    // ─── State ────────────────────────────────────────────────────────────────

    // didHash (keccak256 of the ZKP DID JWT) → immutable record
    mapping(bytes32 => KYCRecord) private _records;

    uint256 private _totalVerifications;

    // ─── Events ───────────────────────────────────────────────────────────────

    event IdentityVerified(
        bytes32 indexed didHash,
        address indexed verifierNode,
        uint256         timestamp,
        uint256         blockNumber,
        uint256         verificationIndex
    );

    // ─── Write ────────────────────────────────────────────────────────────────

    /**
     * @notice Log a new verified ZKP DID hash on-chain.
     * @param  didHash  keccak256(zkpDidJwt) — computed off-chain by the gateway.
     * @return index    Running total of all verifications (1-based).
     */
    function logVerification(bytes32 didHash) external returns (uint256 index) {
        require(didHash != bytes32(0),          "TrustGate: empty hash");
        require(!_records[didHash].exists,      "TrustGate: DID already on-chain");

        _records[didHash] = KYCRecord({
            verifierNode: msg.sender,
            verifiedAt:   block.timestamp,
            blockNumber:  block.number,
            exists:       true
        });

        _totalVerifications++;
        index = _totalVerifications;

        emit IdentityVerified(
            didHash,
            msg.sender,
            block.timestamp,
            block.number,
            index
        );
    }

    // ─── Read ─────────────────────────────────────────────────────────────────

    /**
     * @notice Check whether a DID hash has been verified on-chain.
     */
    function verifyDid(bytes32 didHash)
        external view
        returns (
            bool    isVerified,
            address verifierNode,
            uint256 verifiedAt,
            uint256 blockNumber
        )
    {
        KYCRecord storage r = _records[didHash];
        return (r.exists, r.verifierNode, r.verifiedAt, r.blockNumber);
    }

    /**
     * @notice Total number of identities verified through TrustGate.
     */
    function getTotalVerifications() external view returns (uint256) {
        return _totalVerifications;
    }
}
