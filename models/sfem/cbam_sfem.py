import torch
import torch.nn as nn
from models.attention.cbam import CBAM


class CBAM_SFEM(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        # 1. Feature fusion (concat → compress)
        self.fusion_conv = nn.Conv2d(
            in_channels * 2, in_channels, kernel_size=1
        )

        # 2. CBAM
        self.cbam = CBAM(in_channels)

        # 3. Task-specific gates
        self.seg_gate = nn.Conv2d(
            in_channels, in_channels, kernel_size=1
        )
        self.sr_gate = nn.Conv2d(
            in_channels, in_channels, kernel_size=1
        )

    def forward(self, f_seg, f_sr):
        """
        Args:
            f_seg: segmentation features [B, C, H, W]
            f_sr : super-resolution features [B, C, H, W]
        Returns:
            refined f_seg, refined f_sr
        """

        # ---- Stage 1: Feature fusion ----
        fused = torch.cat([f_seg, f_sr], dim=1)
        fused = self.fusion_conv(fused)

        # ---- Stage 2 & 3: CBAM ----
        shared = self.cbam(fused)

        # ---- Stage 4: Cross-gating ----
        a_seg = torch.sigmoid(self.seg_gate(shared))
        a_sr = torch.sigmoid(self.sr_gate(shared))

        f_seg_refined = f_seg + a_seg * f_seg
        f_sr_refined = f_sr + a_sr * f_sr

        return f_seg_refined, f_sr_refined
