"use client";

import { useState } from "react";
import Link from "next/link";
import {
  Building2, Lock, CheckCircle2, XCircle, Hash,
  Shield, AlertTriangle, Fingerprint,
} from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";

// ── Types ─────────────────────────────────────────────────────────────────────

interface ZKPClaim { type: string; satisfied: boolean; }

interface OnChainResult {
  isVerified:      boolean;
  verifierNode:    string;
  verifiedAt:      string | null;
  blockNumber:     number | null;
  contractAddress: string;
  didHash:         string;
}

interface VerifyResponse {
  valid:            boolean;
  proofVerified:    boolean;
  proofReason:      string | null;
  hashMatch:        boolean;
  credentialId:     string;
  issuer:           string;
  protocol:         string;
  publicSignals:    ZKPClaim[];
  issuedAt:         string;
  expiresAt:        string;
  sessionStatus:    string;
  completedAt:      string;
  onChain:          OnChainResult | null;
}

// ── Component ─────────────────────────────────────────────────────────────────

export default function VerifyPage() {
  const [input, setInput]   = useState("");
  const [result, setResult] = useState<VerifyResponse | null>(null);
  const [error, setError]   = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  async function handleVerify() {
    if (!input.trim()) return;
    setLoading(true);
    setError(null);
    setResult(null);

    let credential: object;
    try {
      credential = JSON.parse(input.trim());
    } catch {
      setError("Invalid JSON — paste the full zkpCredential object from the result dashboard.");
      setLoading(false);
      return;
    }

    try {
      const res  = await fetch("http://localhost:4000/api/verify-zkp", {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify(credential),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Verification failed");
      setResult(data);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const statusColour: Record<string, string> = {
    APPROVED:      "bg-emerald-500/20 text-emerald-300 border-emerald-500/40",
    MANUAL_REVIEW: "bg-amber-500/20  text-amber-300  border-amber-500/40",
    REJECTED:      "bg-red-500/20    text-red-300    border-red-500/40",
  };

  return (
    <div className="min-h-screen bg-zinc-950 flex flex-col items-center justify-center p-4">
      <div className="w-full max-w-2xl space-y-6">

        {/* Header */}
        <div className="flex items-center justify-between text-zinc-100">
          <div className="flex items-center gap-3">
            <Fingerprint className="w-7 h-7 text-emerald-500" />
            <h1 className="text-2xl font-bold">ZKP Credential Verifier</h1>
          </div>
          <Link href="/" className="text-sm text-zinc-400 hover:text-zinc-200 underline underline-offset-2">
            ← Onboarding
          </Link>
        </div>

        <p className="text-zinc-400 text-sm">
          Paste the <span className="text-white font-mono">zkpCredential</span> JSON from a completed KYC
          to verify the Schnorr Sigma proof and check the on-chain audit record — without re-doing KYC.
          This demonstrates <span className="text-white">reusable identity</span>.
        </p>

        {/* Input */}
        <Card className="bg-zinc-900 border-zinc-800">
          <CardHeader className="pb-3">
            <CardTitle className="text-white text-base flex items-center gap-2">
              <Lock className="w-4 h-4 text-indigo-400" /> Paste ZKP Credential JSON
            </CardTitle>
            <CardDescription className="text-zinc-400">
              Copy the <span className="font-mono text-zinc-300">zkpCredential</span> object from the result dashboard after a completed KYC.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            <textarea
              value={input}
              onChange={e => setInput(e.target.value)}
              placeholder={'{\n  "credentialId": "did:trustgate:zkp:…",\n  "commitment": "…",\n  "proof": { … },\n  …\n}'}
              rows={7}
              className="w-full bg-zinc-950 border border-zinc-700 rounded-lg p-3 text-xs font-mono text-indigo-300 resize-none focus:outline-none focus:ring-1 focus:ring-indigo-500 placeholder:text-zinc-600"
            />
            <Button onClick={handleVerify} disabled={!input.trim() || loading} className="w-full">
              {loading
                ? <><div className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin mr-2" />Verifying…</>
                : "Verify ZKP Credential"}
            </Button>
          </CardContent>
        </Card>

        {/* Error */}
        {error && (
          <div className="p-4 bg-red-900/30 border border-red-500/30 rounded-lg text-red-300 text-sm flex items-center gap-2">
            <XCircle className="w-4 h-4 flex-shrink-0" /> {error}
          </div>
        )}

        {/* Result */}
        {result && (
          <div className="space-y-4">

            {/* Banner */}
            <Card className={`border-t-4 ${result.valid ? "border-emerald-500" : "border-red-500"} bg-zinc-900 border-zinc-800`}>
              <CardHeader className="flex flex-row items-center gap-3 pb-3">
                {result.valid
                  ? <CheckCircle2 className="w-8 h-8 text-emerald-500" />
                  : <XCircle className="w-8 h-8 text-red-500" />}
                <div>
                  <CardTitle className="text-white text-base">
                    {result.valid ? "Valid ZKP credential — proof verified" : "Invalid credential"}
                  </CardTitle>
                  <CardDescription className="text-zinc-400 text-xs font-mono">
                    {result.credentialId}
                  </CardDescription>
                </div>
              </CardHeader>
            </Card>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">

              {/* Claims + proof checks */}
              <Card className="bg-zinc-900 border-zinc-800 text-zinc-100">
                <CardHeader className="pb-3">
                  <CardTitle className="text-sm flex items-center gap-2">
                    <Shield className="w-4 h-4 text-teal-400" /> Zero-Knowledge Claims
                  </CardTitle>
                </CardHeader>
                <CardContent className="space-y-2">
                  {result.publicSignals?.map(s => (
                    <div key={s.type}
                      className={`flex items-center gap-2 rounded px-3 py-1.5 text-xs font-mono border
                        ${s.satisfied
                          ? "bg-teal-500/10 border-teal-500/20 text-teal-300"
                          : "bg-zinc-800 border-zinc-700 text-zinc-500 line-through"}`}>
                      {s.satisfied ? <CheckCircle2 className="w-3 h-3" /> : <XCircle className="w-3 h-3" />}
                      {s.type}
                    </div>
                  ))}

                  <div className="pt-2 space-y-1.5 text-xs">
                    <div className={`flex items-center gap-2 px-2 py-1 rounded border ${result.proofVerified ? "bg-emerald-500/10 border-emerald-500/20 text-emerald-300" : "bg-red-500/10 border-red-500/20 text-red-300"}`}>
                      {result.proofVerified ? <CheckCircle2 className="w-3 h-3" /> : <XCircle className="w-3 h-3" />}
                      Schnorr Sigma proof {result.proofVerified ? "valid" : "invalid"}
                    </div>
                    <div className={`flex items-center gap-2 px-2 py-1 rounded border ${result.hashMatch ? "bg-emerald-500/10 border-emerald-500/20 text-emerald-300" : "bg-red-500/10 border-red-500/20 text-red-300"}`}>
                      {result.hashMatch ? <CheckCircle2 className="w-3 h-3" /> : <XCircle className="w-3 h-3" />}
                      Credential hash {result.hashMatch ? "matches issuance record" : "mismatch — tampered?"}
                    </div>
                    {result.sessionStatus && (
                      <span className={`inline-flex items-center gap-1 mt-1 px-2 py-0.5 rounded-full border text-xs font-semibold ${statusColour[result.sessionStatus] ?? statusColour.APPROVED}`}>
                        <AlertTriangle className="w-3 h-3" /> Session: {result.sessionStatus.replace("_", " ")}
                      </span>
                    )}
                  </div>

                  <p className="text-zinc-500 text-xs pt-1">
                    Issued {new Date(result.issuedAt).toLocaleString("en-IN")}
                    <br />Expires {new Date(result.expiresAt).toLocaleDateString("en-IN")}
                    <br />{result.issuer}
                  </p>
                </CardContent>
              </Card>

              {/* On-chain proof */}
              <Card className="bg-zinc-900 border-zinc-800 text-zinc-100">
                <CardHeader className="pb-3">
                  <CardTitle className="text-sm flex items-center gap-2">
                    <Hash className="w-4 h-4 text-amber-400" /> On-Chain Audit
                  </CardTitle>
                </CardHeader>
                <CardContent className="font-mono text-xs space-y-2">
                  {result.onChain ? (
                    <>
                      <div className="flex items-center gap-2">
                        {result.onChain.isVerified
                          ? <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                          : <XCircle className="w-4 h-4 text-red-400" />}
                        <span className={result.onChain.isVerified ? "text-emerald-300" : "text-red-300"}>
                          {result.onChain.isVerified ? "Committed on-chain" : "Not found on-chain"}
                        </span>
                      </div>
                      {result.onChain.isVerified && (
                        <>
                          <div>
                            <span className="text-zinc-500 block">Verified At</span>
                            <span className="text-zinc-200">{result.onChain.verifiedAt}</span>
                          </div>
                          <div>
                            <span className="text-zinc-500 block">Block</span>
                            <span className="text-sky-400">#{result.onChain.blockNumber}</span>
                          </div>
                          <div>
                            <span className="text-zinc-500 block">Credential Hash</span>
                            <span className="text-amber-400 break-all">{result.onChain.didHash}</span>
                          </div>
                          <div>
                            <span className="text-zinc-500 block">Contract</span>
                            <span className="text-indigo-400 break-all">{result.onChain.contractAddress}</span>
                          </div>
                          <div>
                            <span className="text-zinc-500 block">Verifier Node</span>
                            <span className="text-zinc-300 break-all">{result.onChain.verifierNode}</span>
                          </div>
                        </>
                      )}
                    </>
                  ) : (
                    <p className="text-zinc-500">Blockchain offline — on-chain check unavailable</p>
                  )}
                </CardContent>
              </Card>

            </div>
          </div>
        )}

      </div>
    </div>
  );
}
