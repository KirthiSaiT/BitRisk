"""
Deepfake Detection Model for KYC Verification
==============================================
Architecture: EfficientNet-B0 based binary classifier
- Real face  → label 0
- Fake/Deepfake → label 1

The model detects:
  1. GAN-generated faces
  2. Face-swap deepfakes
  3. Printed photo attacks
  4. Screen replay attacks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights


# ─────────────────────────────────────────────
#  1.  Squeeze-and-Excitation Block (attention)
# ─────────────────────────────────────────────
class SEBlock(nn.Module):
    """
    Channel-wise attention block.
    Helps the model focus on artifact-rich channels
    (e.g. subtle colour/texture inconsistencies left by deepfakes).
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        w = self.pool(x).view(b, c)       # (B, C)
        w = self.fc(w).view(b, c, 1, 1)   # (B, C, 1, 1)
        return x * w                       # channel-wise scale


# ─────────────────────────────────────────────
#  2.  Frequency-Domain Head
# ─────────────────────────────────────────────
class FrequencyHead(nn.Module):
    """
    Converts spatial feature maps to frequency domain via FFT
    and extracts high-frequency artifact patterns.

    Deepfakes often show unnatural high-frequency noise that is
    invisible to the human eye but detectable in frequency space.
    """
    def __init__(self, in_channels: int, out_features: int = 128):
        super().__init__()
        self.conv = nn.Conv2d(in_channels * 2, 64, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(4)          # → (B, 64, 4, 4)
        self.fc   = nn.Linear(64 * 4 * 4, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Real + Imaginary components of 2D FFT
        fft = torch.fft.fft2(x, norm="ortho")
        freq = torch.cat([fft.real, fft.imag], dim=1)  # (B, 2C, H, W)
        freq = F.relu(self.conv(freq))
        freq = self.pool(freq)
        freq = freq.flatten(1)
        return F.relu(self.fc(freq))


# ─────────────────────────────────────────────
#  3.  Main Deepfake Detector
# ─────────────────────────────────────────────
class DeepfakeDetector(nn.Module):
    """
    Dual-stream deepfake detector:
      Stream A  → Spatial stream  (EfficientNet-B0 backbone + SE attention)
      Stream B  → Frequency stream (FFT-based artifact detector)

    Both streams are fused and fed into a final binary classifier.

    Input  : (B, 3, 224, 224)  float32, normalised to ImageNet stats
    Output : (B, 2)             raw logits  [real_score, fake_score]
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.4):
        super().__init__()

        # ── Backbone (EfficientNet-B0) ──────────────────────────────
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)

        # Keep all feature layers, remove the final classifier
        self.features    = backbone.features          # outputs (B, 1280, 7, 7)
        self.avgpool     = backbone.avgpool           # AdaptiveAvgPool2d → (B, 1280, 1, 1)
        self.se_block    = SEBlock(channels=1280)

        # ── Probe actual channel count from block 6 ─────────────────
        # EfficientNet-B0 features[6] outputs 112 channels (not 320)
        # We derive this dynamically to be robust to torchvision version changes.
        with torch.no_grad():
            _probe = torch.zeros(1, 3, 224, 224)
            _ch    = None
            def _probe_hook(m, inp, out):
                nonlocal _ch
                _ch = out.shape[1]
            _h = self.features[6].register_forward_hook(_probe_hook)
            self.features(_probe)
            _h.remove()
        freq_channels = _ch  # e.g. 112 for EfficientNet-B0

        # ── Frequency Head ──────────────────────────────────────────
        self.freq_head   = FrequencyHead(in_channels=freq_channels, out_features=128)

        # ── Intermediate channel tap ────────────────────────────────
        self._freq_feat  = None
        self.features[6].register_forward_hook(self._hook_freq)

        # ── Classifier head ─────────────────────────────────────────
        spatial_dim  = 1280
        freq_dim     = 128
        fused_dim    = spatial_dim + freq_dim

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(fused_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),          # [real, fake]
        )

    # ── Hook to capture intermediate feature map ────────────────────
    def _hook_freq(self, module, inp, output):
        self._freq_feat = output          # (B, 320, H, W)

    # ── Forward pass ────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # --- Spatial stream ---
        feat     = self.features(x)       # (B, 1280, 7, 7)
        feat     = self.se_block(feat)
        spatial  = self.avgpool(feat).flatten(1)   # (B, 1280)

        # --- Frequency stream (uses intermediate hook output) ---
        freq     = self.freq_head(self._freq_feat) # (B, 128)

        # --- Fusion + classify ---
        fused    = torch.cat([spatial, freq], dim=1)   # (B, 1408)
        logits   = self.classifier(fused)               # (B, 2)
        return logits

    # ── Convenience: probability of being fake ───────────────────────
    def fake_probability(self, x: torch.Tensor) -> torch.Tensor:
        """Returns scalar probability ∈ [0, 1] that x is a deepfake."""
        with torch.no_grad():
            logits = self.forward(x)
            probs  = F.softmax(logits, dim=1)
        return probs[:, 1]   # fake class probability


# ─────────────────────────────────────────────
#  4.  Lightweight CNN (fallback / fast mode)
# ─────────────────────────────────────────────
class LightweightDeepfakeCNN(nn.Module):
    """
    Fast, CPU-friendly CNN for resource-constrained environments.
    Accuracy is lower than the EfficientNet model but 10× faster.

    Input  : (B, 3, 128, 128)
    Output : (B, 2)
    """

    def __init__(self, dropout: float = 0.3):
        super().__init__()

        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.encoder = nn.Sequential(
            conv_block(3,   32),    # → 64×64
            conv_block(32,  64),    # → 32×32
            conv_block(64,  128),   # → 16×16
            conv_block(128, 256),   # → 8×8
            conv_block(256, 512),   # → 4×4
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))

    def fake_probability(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            probs = F.softmax(self.forward(x), dim=1)
        return probs[:, 1]


# ─────────────────────────────────────────────
#  5.  Quick sanity-check
# ─────────────────────────────────────────────
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on: {device}\n")

    # Full model
    model = DeepfakeDetector(pretrained=False).to(device)
    dummy = torch.randn(2, 3, 224, 224).to(device)
    out   = model(dummy)
    prob  = model.fake_probability(dummy)
    print(f"[DeepfakeDetector]   logits shape : {out.shape}")
    print(f"[DeepfakeDetector]   fake prob    : {prob.tolist()}\n")

    # Lightweight model
    lite  = LightweightDeepfakeCNN().to(device)
    dummy2 = torch.randn(2, 3, 128, 128).to(device)
    out2  = lite(dummy2)
    prob2 = lite.fake_probability(dummy2)
    print(f"[LightweightCNN]     logits shape : {out2.shape}")
    print(f"[LightweightCNN]     fake prob    : {prob2.tolist()}")
