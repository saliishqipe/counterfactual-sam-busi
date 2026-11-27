"""
lesion_adapter_v2.py

Block 4 (Lesion-Specialized Adapter) updated to match the diagram's 4
named stages:

    1. Lesion Representation Learning  (context & structure encoding)  <- NEW
    2. Contrast & Boundary Enhancement (edge-aware convolution)        <- existing
       (implemented as the original low_contrast + boundary_modeling)
    3. Multi-Lesion Disambiguation     (context aggregation)           <- existing
       (implemented as the original multi_lesion_context)
    4. Feature Refinement              (lesion-aware adaptation)       <- NEW

The original 3 blocks (low_contrast, boundary_modeling, multi_lesion_context)
keep their exact original class definitions, for continuity with the
existing codebase's naming. All 4 blocks are trained together FROM
SCRATCH (see train_lsam_v2_from_scratch.py), alongside the new
preprocessing pipeline -- this checkpoint is a new, independent model,
not a modification of lsam_full_best.pth.
"""
import torch
import torch.nn as nn


# ---- unchanged from train_lsam_full.py (kept identical for checkpoint compat) ----
class LowContrastEnhancementBlock(nn.Module):
    def __init__(self, channels=256):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        weight = self.attention(x)
        return x + x * weight


class IrregularBoundaryBlock(nn.Module):
    def __init__(self, channels=256):
        super().__init__()
        self.edge_refine = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        )

    def forward(self, x):
        return x + self.edge_refine(x)


class MultiLesionContextBlock(nn.Module):
    def __init__(self, channels=256):
        super().__init__()
        self.context = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1)
        )

    def forward(self, x):
        return x + self.context(x)


class MaskRefinementHead(nn.Module):
    """Diagram Block 5: "Mask Decoder (SAM Decoder + Refinement)". SAM's
    stock decoder is fine-tuned as before, but its raw low-res mask logits
    are now passed through a small residual refinement CNN before being
    used -- a distinct trainable component, not just "fine-tuned SAM
    decoder" relabeled. Operates directly in logit space (1-channel),
    kept small since its job is local cleanup (thin gaps, speckled false
    positives), not re-deciding lesion location."""

    def __init__(self, hidden_channels=16):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(1, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1),
        )

    def forward(self, mask_logits):
        return mask_logits + self.refine(mask_logits)  # residual refinement


class BoundaryHead(nn.Module):
    def __init__(self, channels=256):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(channels, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, kernel_size=1)
        )

    def forward(self, x):
        return self.head(x)


# ---- NEW: diagram Block 4, stage 1 ----
class LesionRepresentationLearning(nn.Module):
    """Context & structure encoding, applied first, directly on the
    frozen SAM feature map. Deliberately simple (2-conv residual) --
    this is a warm-startable addition, not a redesign; more capacity can
    be added later once it's confirmed to help."""

    def __init__(self, channels=256):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return x + self.encode(x)


# ---- NEW: diagram Block 4, stage 4 ----
class FeatureRefinement(nn.Module):
    """Lesion-aware adaptation, applied last, right before the decoders.
    Squeeze-excite style channel recalibration + a 1x1 projection."""

    def __init__(self, channels=256, reduction=8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x):
        b, c, _, _ = x.shape
        w = self.pool(x).flatten(1)
        w = self.fc(w).view(b, c, 1, 1)
        x = x * w
        return self.proj(x)


class LesionSpecializedAdapterV2(nn.Module):
    """4-stage adapter matching the diagram exactly. Trained from scratch
    (see train_lsam_v2_from_scratch.py) alongside the real preprocessing
    pipeline, rather than warm-started from the old 3-block checkpoint --
    simpler and avoids stitching pretrained + randomly-initialized blocks
    that never trained together."""

    def __init__(self, channels=256):
        super().__init__()
        self.lesion_representation = LesionRepresentationLearning(channels)   # diagram block 1
        self.low_contrast = LowContrastEnhancementBlock(channels)             # diagram block 2 (part a)
        self.boundary_modeling = IrregularBoundaryBlock(channels)             # diagram block 2 (part b)
        self.multi_lesion_context = MultiLesionContextBlock(channels)         # diagram block 3
        self.feature_refinement = FeatureRefinement(channels)                 # diagram block 4

    def forward(self, x):
        x = self.lesion_representation(x)
        x = self.low_contrast(x)
        x = self.boundary_modeling(x)
        x = self.multi_lesion_context(x)
        x = self.feature_refinement(x)
        return x
