import torch
import torch.nn as nn

from models.encoder.unet_encoder import UNetEncoder
from models.decoders.seg_decoder import SegmentationDecoder
from models.heads.seg_head import SegmentationHead


class DS2F_Inference(nn.Module):
    def __init__(self, num_classes=1, base_channels=64):
        super().__init__()

        self.encoder = UNetEncoder(
            in_channels=3,
            base_channels=base_channels
        )

        self.seg_decoder = SegmentationDecoder(base_channels)

        self.seg_head = SegmentationHead(
            in_channels=base_channels,
            num_classes=num_classes
        )

    def forward(self, x):
        bottleneck, skips = self.encoder(x)
        f_seg = self.seg_decoder(bottleneck, skips)
        o_seg = self.seg_head(f_seg)
        return o_seg
