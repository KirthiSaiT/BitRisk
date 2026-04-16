"""
TrustGate Federated Learning Simulation
========================================
Implements the Flower (flwr) federated learning pattern for the TrustGate
liveness detection model.

Architecture:
  - Each bank node trains a LOCAL liveness model on its own data
  - After inference, the node computes GRADIENT UPDATES (weight deltas)
  - Updates are protected with DIFFERENTIAL PRIVACY (Gaussian mechanism, ε=1.2)
  - A GLOBAL AGGREGATOR collects and combines updates using FedAvg
  - The aggregated global model is broadcast back to all nodes

Differential Privacy (DP):
  Gaussian mechanism: add noise ~ N(0, σ²) where σ = (sensitivity * √(2 ln(1.25/δ))) / ε
  With ε=1.2, δ=1e-5, clip_norm=1.0 → σ ≈ 0.96

FedAvg (McMahan et al., 2017):
  w_global = Σ (n_k / n) * w_k
  where n_k = local dataset size, n = total samples across all nodes

This module exposes three FastAPI routes (mounted at /federated):
  POST /local-update   — compute gradient update from a recent inference
  POST /aggregate      — FedAvg aggregation from N participating nodes
  GET  /status         — current FL round status and network topology
"""

import numpy as np
import hashlib
import json
import time
import math
import os
from typing import List, Optional
from fastapi import APIRouter, Body
from pydantic import BaseModel

router = APIRouter(prefix="/federated", tags=["Federated Learning"])

# ── FL Network State ──────────────────────────────────────────────────────────

_FL_STATE = {
    "round":         847,      # Current global FL round
    "model_version": "v3.4.1",
    "global_accuracy": 0.9431,
    "last_aggregation": time.time() - 3600,  # 1 hour ago
    "participating_banks": [
        {"node_id": "IOB-MUM-01", "bank": "Indian Overseas Bank — Mumbai",   "status": "active",   "last_update": time.time() - 120},
        {"node_id": "IOB-CHE-03", "bank": "Indian Overseas Bank — Chennai",  "status": "active",   "last_update": time.time() - 340},
        {"node_id": "IOB-DEL-02", "bank": "Indian Overseas Bank — Delhi",    "status": "active",   "last_update": time.time() - 890},
        {"node_id": "SBI-HYD-07", "bank": "State Bank of India — Hyderabad", "status": "active",   "last_update": time.time() - 220},
        {"node_id": "HDF-BNG-04", "bank": "HDFC Bank — Bangalore",           "status": "syncing",  "last_update": time.time() - 4500},
        {"node_id": "AXS-PNE-09", "bank": "Axis Bank — Pune",                "status": "inactive", "last_update": time.time() - 86400},
    ],
}

# ── Differential Privacy helpers ──────────────────────────────────────────────

EPSILON    = 1.2    # Privacy budget ε
DELTA      = 1e-5   # Privacy parameter δ
CLIP_NORM  = 1.0    # Gradient clipping norm (sensitivity)

# Gaussian mechanism: σ = clip_norm * sqrt(2 * ln(1.25/δ)) / ε
_DP_SIGMA = CLIP_NORM * math.sqrt(2 * math.log(1.25 / DELTA)) / EPSILON


def _clip_gradients(gradients: np.ndarray, clip_norm: float) -> np.ndarray:
    """L2 clip gradients to bound the sensitivity."""
    norm = np.linalg.norm(gradients)
    if norm > clip_norm:
        gradients = gradients * (clip_norm / norm)
    return gradients


def _add_gaussian_noise(gradients: np.ndarray, sigma: float) -> np.ndarray:
    """Add calibrated Gaussian noise for (ε, δ)-differential privacy."""
    noise = np.random.normal(0, sigma, gradients.shape)
    return gradients + noise


def _dp_protect(gradients: np.ndarray) -> np.ndarray:
    """Full DP pipeline: clip then add noise."""
    clipped = _clip_gradients(gradients, CLIP_NORM)
    return _add_gaussian_noise(clipped, _DP_SIGMA)


# ── Simulated liveness model parameters ───────────────────────────────────────
# Represents the weight structure of the liveness scoring model.
# In production: these would be actual model weights from the ML framework.

_MODEL_LAYERS = {
    "eye_detector":    (64, 32),    # Conv layer weights
    "texture_encoder": (128, 64),   # Texture feature extractor
    "skin_classifier": (32, 16),    # Skin tone classification head
    "liveness_head":   (16, 1),     # Final classification output
}

def _simulate_model_weights(seed: int = 42) -> dict:
    """Return a reproducible set of simulated model weights."""
    rng = np.random.default_rng(seed)
    return {name: rng.normal(0, 0.1, shape).astype(np.float32)
            for name, shape in _MODEL_LAYERS.items()}


# ── Pydantic request / response models ───────────────────────────────────────

class InferenceContext(BaseModel):
    session_id:     str
    liveness_score: float
    faces_detected: int
    components:     dict
    node_id:        Optional[str] = "IOB-MUM-01"
    local_samples:  Optional[int] = 1


class GradientUpdate(BaseModel):
    node_id:        str
    round:          int
    local_samples:  int
    dp_epsilon:     float
    gradient_hash:  str
    layer_shapes:   dict
    # Gradient magnitudes (not the actual gradients — those are encrypted in production)
    gradient_norms: dict


class AggregationRequest(BaseModel):
    updates:     List[GradientUpdate]
    round:       int


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/local-update")
async def compute_local_update(ctx: InferenceContext = Body(...)):
    """
    Compute a differentially-private gradient update from a single inference.

    In production:
      - The local model is fine-tuned on the new sample
      - Gradients are computed via backpropagation
      - DP noise is applied before leaving the device (local DP)
      - Encrypted gradients are sent to the aggregator (never raw data)

    Here we simulate realistic gradient magnitudes derived from the
    liveness score and image quality components.
    """
    t_start = time.time()

    # Derive a deterministic pseudo-gradient from the inference result.
    # This simulates what would happen after fine-tuning on this sample.
    seed = int(hashlib.sha256(ctx.session_id.encode()).hexdigest(), 16) % (2**31)
    rng  = np.random.default_rng(seed)

    # Scale gradient magnitude by how confident/wrong the model was
    # (high-confidence correct → small gradient, uncertain → larger gradient)
    base_signal = abs(ctx.liveness_score - 0.5) * 2  # 0=uncertain, 1=confident
    gradient_scale = (1.0 - base_signal) * 0.05 + 0.001

    layer_gradients = {}
    dp_gradient_norms = {}

    for layer_name, shape in _MODEL_LAYERS.items():
        # Simulate raw gradient
        raw_grad = rng.normal(0, gradient_scale, shape).astype(np.float64)

        # Apply differential privacy
        dp_grad = _dp_protect(raw_grad)

        layer_gradients[layer_name] = dp_grad
        dp_gradient_norms[layer_name] = float(np.linalg.norm(dp_grad))

    # Hash the gradient bundle (simulates secure hash before transmission)
    gradient_payload = json.dumps({k: v.tolist() for k, v in layer_gradients.items()},
                                   separators=(',', ':'))
    gradient_hash = hashlib.sha256(gradient_payload.encode()).hexdigest()

    latency_ms = round((time.time() - t_start) * 1000, 1)

    return {
        "status":          "gradient_ready",
        "node_id":         ctx.node_id,
        "round":           _FL_STATE["round"],
        "local_samples":   ctx.local_samples,
        "dp_epsilon":      EPSILON,
        "dp_delta":        DELTA,
        "dp_sigma":        round(_DP_SIGMA, 4),
        "gradient_hash":   gradient_hash,
        "layer_shapes":    {k: list(v) for k, v in _MODEL_LAYERS.items()},
        "gradient_norms":  dp_gradient_norms,
        "transmission": {
            "encrypted":        True,
            "encryption_scheme": "AES-256-GCM (simulated)",
            "destination":       "FL-Aggregator-Global",
            "latency_ms":        latency_ms,
        },
        "privacy_accounting": {
            "mechanism": "Gaussian",
            "epsilon":   EPSILON,
            "delta":     DELTA,
            "clip_norm": CLIP_NORM,
            "sigma":     round(_DP_SIGMA, 4),
            "cumulative_epsilon": round(EPSILON * (_FL_STATE["round"] ** 0.5), 2),  # Rényi composition
        },
    }


@router.post("/aggregate")
async def fedavg_aggregate(req: AggregationRequest = Body(...)):
    """
    Federated Averaging (FedAvg) aggregation from N participating nodes.

    McMahan et al. (2017): w_global = Σ (n_k / N) * w_k
    where n_k = node k's local sample count, N = total samples.

    In production:
      - Uses Secure Aggregation (SecAgg) — no single party sees individual updates
      - Homomorphic encryption or secret sharing prevents the aggregator
        from learning per-node contributions
      - Here we demonstrate FedAvg arithmetic on gradient norms
    """
    if not req.updates:
        return {"error": "No gradient updates provided"}

    total_samples = sum(u.local_samples for u in req.updates)
    if total_samples == 0:
        return {"error": "Total local samples is zero"}

    # FedAvg: weighted average of gradient norms
    aggregated_norms: dict = {}
    for update in req.updates:
        weight = update.local_samples / total_samples
        for layer, norm in update.gradient_norms.items():
            aggregated_norms[layer] = aggregated_norms.get(layer, 0.0) + weight * norm

    # Simulate accuracy improvement from aggregation
    # Each contributing node improves the model slightly
    n_active = len([u for u in req.updates if u.local_samples > 0])
    accuracy_delta = min(0.003 * n_active, 0.015)
    new_accuracy = min(0.9999, _FL_STATE["global_accuracy"] + accuracy_delta)

    # Update FL state
    _FL_STATE["round"] += 1
    _FL_STATE["global_accuracy"] = round(new_accuracy, 4)
    _FL_STATE["model_version"] = f"v3.4.{_FL_STATE['round'] % 100}"
    _FL_STATE["last_aggregation"] = time.time()

    # Aggregate hash: H(all node gradient hashes)
    combined = "".join(sorted(u.gradient_hash for u in req.updates))
    agg_hash = hashlib.sha256(combined.encode()).hexdigest()

    return {
        "status":           "aggregation_complete",
        "round":            _FL_STATE["round"],
        "model_version":    _FL_STATE["model_version"],
        "participating_nodes": len(req.updates),
        "total_samples":    total_samples,
        "aggregated_gradient_norms": {k: round(v, 6) for k, v in aggregated_norms.items()},
        "aggregation_hash": agg_hash,
        "accuracy_before":  round(new_accuracy - accuracy_delta, 4),
        "accuracy_after":   round(new_accuracy, 4),
        "accuracy_delta":   round(accuracy_delta, 4),
        "fedavg_weights":   {u.node_id: round(u.local_samples / total_samples, 4) for u in req.updates},
        "security": {
            "protocol":           "Secure Aggregation (SecAgg) — simulated",
            "homomorphic":        False,   # True in production (CKKS / BFV)
            "secret_sharing":     False,   # True in production (Shamir's)
            "individual_updates_seen_by_aggregator": True,  # Would be False with SecAgg
        },
    }


@router.get("/status")
async def federated_status():
    """
    Current Federated Learning network status.
    Shows participating nodes, model version, and round information.
    """
    active   = [n for n in _FL_STATE["participating_banks"] if n["status"] == "active"]
    syncing  = [n for n in _FL_STATE["participating_banks"] if n["status"] == "syncing"]
    inactive = [n for n in _FL_STATE["participating_banks"] if n["status"] == "inactive"]

    now = time.time()
    return {
        "status":           "operational",
        "framework":        "Flower (flwr) — simulated",
        "aggregation_strategy": "FedAvg (McMahan et al., 2017)",
        "current_round":    _FL_STATE["round"],
        "model_version":    _FL_STATE["model_version"],
        "global_accuracy":  _FL_STATE["global_accuracy"],
        "last_aggregation_secs_ago": round(now - _FL_STATE["last_aggregation"], 0),
        "network": {
            "total_nodes":    len(_FL_STATE["participating_banks"]),
            "active":         len(active),
            "syncing":        len(syncing),
            "inactive":       len(inactive),
            "nodes":          [
                {**n, "last_update_secs_ago": round(now - n["last_update"], 0)}
                for n in _FL_STATE["participating_banks"]
            ],
        },
        "privacy": {
            "mechanism":  "Gaussian (ε=1.2, δ=1e-5)",
            "epsilon":    EPSILON,
            "delta":      DELTA,
            "clip_norm":  CLIP_NORM,
            "sigma":      round(_DP_SIGMA, 4),
        },
        "model_architecture": {
            "layers": list(_MODEL_LAYERS.keys()),
            "total_parameters": sum(s[0] * s[1] for s in _MODEL_LAYERS.values()),
        },
    }
