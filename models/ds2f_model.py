import torch
import torch.nn as nn

from models.encoder.unet_encoder import UNetEncoder
from models.decoders.seg_decoder import SegmentationDecoder
from models.decoders.sr_decoder import SuperResolutionDecoder
from models.heads.seg_head import SegmentationHead
from models.heads.sr_head import SuperResolutionHead
from models.sfem.cbam_sfem import CBAM_SFEM


class DS2F(nn.Module):
    def __init__(
        self,
        num_classes=1,
        scale_factor=2,
        base_channels=64
    ):
        super().__init__()

        # Shared encoder
        self.encoder = UNetEncoder(
            in_channels=3,
            base_channels=base_channels
        )

        # Task-specific decoders
        self.seg_decoder = SegmentationDecoder(base_channels)
        self.sr_decoder = SuperResolutionDecoder(base_channels)

        # SFEM
        self.sfem = CBAM_SFEM(in_channels=base_channels)

        # Heads
        self.seg_head = SegmentationHead(
            in_channels=base_channels,
            num_classes=num_classes
        )

        self.sr_head = SuperResolutionHead(
            in_channels=base_channels,
            out_channels=3,
            scale_factor=scale_factor
        )

    def forward(self, x):
        """
        Args:
            x: low-resolution input image
        Returns:
            dict of outputs
        """

        # ---- Shared Encoder ----
        bottleneck, skips = self.encoder(x)

        # ---- Decoders ----
        f_seg = self.seg_decoder(bottleneck, skips)
        f_sr = self.sr_decoder(bottleneck, skips)

        # ---- Main outputs ----
        o_seg = self.seg_head(f_seg)
        o_sr = self.sr_head(f_sr)

        # ---- SFEM interaction ----
        f_seg_ref, f_sr_ref = self.sfem(f_seg, f_sr)

        o_fuse_seg = self.seg_head(f_seg_ref)
        o_fuse_sr = self.sr_head(f_sr_ref)

        return {
            "seg": o_seg,            # main segmentation
            "sr": o_sr,              # main SR
            "fuse_seg": o_fuse_seg,  # auxiliary segmentation
            "fuse_sr": o_fuse_sr     # auxiliary SR
        }
