import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = ConvBlock(in_channels, out_channels)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        features = self.conv(x)
        down = self.pool(features)
        return features, down


class UNetEncoder(nn.Module):
    def __init__(self, in_channels=3, base_channels=64):
        super().__init__()

        self.down1 = DownBlock(in_channels, base_channels)        # 64
        self.down2 = DownBlock(base_channels, base_channels * 2) # 128
        self.down3 = DownBlock(base_channels * 2, base_channels * 4) # 256
        self.down4 = DownBlock(base_channels * 4, base_channels * 8) # 512

        self.bottleneck = ConvBlock(
            base_channels * 8,
            base_channels * 16
        )  # 1024

    def forward(self, x):
        skip_features = []

        f1, x = self.down1(x)
        skip_features.append(f1)

        f2, x = self.down2(x)
        skip_features.append(f2)

        f3, x = self.down3(x)
        skip_features.append(f3)

        f4, x = self.down4(x)
        skip_features.append(f4)

        bottleneck = self.bottleneck(x)

        return bottleneck, skip_features
