import torch
import torch.nn as nn
from models.encoder.unet_encoder import ConvBlock


class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2
        )

        self.conv = ConvBlock(
            in_channels=out_channels + skip_channels,
            out_channels=out_channels
        )

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x


class SegmentationDecoder(nn.Module):
    def __init__(self, base_channels=64):
        super().__init__()

        self.up4 = UpBlock(1024, 512, 512)
        self.up3 = UpBlock(512, 256, 256)
        self.up2 = UpBlock(256, 128, 128)
        self.up1 = UpBlock(128, 64, 64)

    def forward(self, bottleneck, skip_features):
        # skip_features order:
        # [64@256, 128@128, 256@64, 512@32]

        x = self.up4(bottleneck, skip_features[3])
        x = self.up3(x, skip_features[2])
        x = self.up2(x, skip_features[1])
        x = self.up1(x, skip_features[0])

        return x  # F_seg
