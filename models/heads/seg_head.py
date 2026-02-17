import torch
import torch.nn as nn


class SegmentationHead(nn.Module):
    def __init__(self, in_channels=64, num_classes=1):
        """
        Args:
            in_channels: number of input feature channels (from decoder)
            num_classes: number of segmentation classes
                          1 → binary (vessel)
                          >1 → lesion segmentation
        """
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels, num_classes, kernel_size=1
        )

    def forward(self, x):
        return self.conv(x)
