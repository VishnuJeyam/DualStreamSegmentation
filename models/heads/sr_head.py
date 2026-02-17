import torch
import torch.nn as nn


class SuperResolutionHead(nn.Module):
    def __init__(self, in_channels=64, out_channels=3, scale_factor=2):
        """
        Args:
            in_channels: feature channels from SR decoder
            out_channels: image channels (RGB = 3)
            scale_factor: upscaling factor (2, 4, etc.)
        """
        super().__init__()

        self.upsample = nn.Upsample(
            scale_factor=scale_factor,
            mode="bilinear",
            align_corners=False
        )

        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, padding=1
        )

    def forward(self, x):
        x = self.upsample(x)
        x = self.conv(x)
        return x
