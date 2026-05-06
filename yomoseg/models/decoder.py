"""
YoMoSeg Decoder: SAM-inspired lightweight segmentation decoder.

Design principles:
1. SAM-like efficient upscaling via transposed convolutions
2. Multi-scale feature fusion with skip connections (inspired by Proto26)
3. Auxiliary segmentation head for intermediate supervision
4. Pure Conv-based (no attention) for TensorRT efficiency

Architecture:
    P3,P4,P5 from neck → Feature Fusion → Progressive Upsampling → 6-class output
                                     ↓
                              Auxiliary Head (training only)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


class ConvBNReLU(nn.Module):
    """Conv2d + BN + ReLU."""
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, padding=None):
        super().__init__()
        if padding is None:
            padding = kernel // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DWConvBNReLU(nn.Module):
    """Depthwise separable conv + BN + ReLU."""
    def __init__(self, in_ch, out_ch, kernel=3, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel, stride, kernel//2, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.act(self.bn1(self.dw(x)))
        x = self.act(self.bn2(self.pw(x)))
        return x


class FeatureFusionModule(nn.Module):
    """
    Multi-scale feature fusion (inspired by Proto26).
    Projects and fuses features from different scales.
    """
    def __init__(self, feat_channels=(128, 128, 256), out_ch=128):
        super().__init__()
        # Project each scale to out_ch
        self.proj_low = ConvBNReLU(feat_channels[0], out_ch, 1)  # P3
        self.proj_mid = ConvBNReLU(feat_channels[1], out_ch, 1)  # P4
        self.proj_high = ConvBNReLU(feat_channels[2], out_ch, 1)  # P5

        # Fusion conv
        self.fuse = ConvBNReLU(out_ch * 3, out_ch, 3)

        # Squeeze-and-Excitation for channel attention
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, out_ch // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch // 4, out_ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, p3, p4, p5):
        # Project all to same channels
        p3_proj = self.proj_low(p3)
        p4_proj = self.proj_mid(p4)
        p5_proj = self.proj_high(p5)

        # Upsample p4 and p5 to p3 resolution
        target_size = p3_proj.shape[-2:]
        p4_up = F.interpolate(p4_proj, size=target_size, mode='bilinear', align_corners=False)
        p5_up = F.interpolate(p5_proj, size=target_size, mode='bilinear', align_corners=False)

        # Concatenate and fuse
        fused = torch.cat([p3_proj, p4_up, p5_up], dim=1)
        fused = self.fuse(fused)

        # SE-weighting
        se_weight = self.se(fused)
        fused = fused * se_weight

        return fused


class SimpleUpsampleBlock(nn.Module):
    """
    Simple upsampling block: ConvTranspose2d + Conv refinement.

    Inspired by SAM's efficient decoder upscaling path.
    """
    def __init__(self, in_ch, out_ch, scale=2):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=scale, stride=scale)
        self.refine = ConvBNReLU(out_ch, out_ch, 3)

    def forward(self, x, skip=None):
        x = self.upsample(x)
        if skip is not None and skip.shape[-2:] != x.shape[-2:]:
            skip = F.interpolate(skip, size=x.shape[-2:], mode='bilinear', align_corners=False)
        if skip is not None:
            x = x + skip
        x = self.refine(x)
        return x


class LightDecoder(nn.Module):
    """
    SAM-inspired lightweight segmentation decoder.

    Adaptive upsampling: computes number of upsampling steps based on
    input feature resolution and target image size.
    For 512 input with P3 at stride 32 (16×16): 16→32→64→128→256→512 (5 upsampling steps)
    Uses skip connections from early backbone stages.
    """
    def __init__(self, feat_channels=(128, 128, 256), up_channels=(128, 64, 32),
                 num_classes=6, use_aux=True):
        super().__init__()
        self.num_classes = num_classes
        self.use_aux = use_aux

        # Feature fusion
        self.fusion = FeatureFusionModule(feat_channels=feat_channels, out_ch=up_channels[0])

        # Adaptive upsampling blocks (up to 5 for 512×512 output)
        # The number of blocks is determined dynamically in forward()
        self.up_blocks = nn.ModuleList([
            SimpleUpsampleBlock(up_channels[0], up_channels[0], scale=2),  # ×2
            SimpleUpsampleBlock(up_channels[0], up_channels[0], scale=2),  # ×4
            SimpleUpsampleBlock(up_channels[0], up_channels[1], scale=2),  # ×8
            SimpleUpsampleBlock(up_channels[1], up_channels[2], scale=2),  # ×16
            SimpleUpsampleBlock(up_channels[2], up_channels[2], scale=2),  # ×32
        ])

        # Output segmentation head
        self.seg_head = nn.Sequential(
            nn.Dropout2d(0.1),
            nn.Conv2d(up_channels[2], num_classes, kernel_size=1),
        )

        # Refinement convs
        self.refine = nn.ModuleList([
            ConvBNReLU(up_channels[0], up_channels[0], 3),
            ConvBNReLU(up_channels[0], up_channels[0], 3),
            ConvBNReLU(up_channels[1], up_channels[1], 3),
            ConvBNReLU(up_channels[2], up_channels[2], 3),
            ConvBNReLU(up_channels[2], up_channels[2], 3),
        ])

        # Auxiliary head (for intermediate supervision, training only)
        if self.use_aux:
            self.aux_head = nn.Sequential(
                ConvBNReLU(up_channels[0], up_channels[0], 3),
                nn.Dropout2d(0.1),
                nn.Conv2d(up_channels[0], num_classes, kernel_size=1),
            )

    def forward(self, p3, p4, p5, stage1_feat=None):
        """
        Args:
            p3, p4, p5: multi-scale features from neck
            stage1_feat: Skip connection from backbone stage1 [B, C, H/4, W/4]

        Returns:
            logits: [B, num_classes, H, W]
            aux_logits (optional): [B, num_classes, H/8, W/8] (training only)
        """
        # Fuse multi-scale features into a single representation
        x = self.fusion(p3, p4, p5)  # [B, C, H_in, W_in]
        _, _, h_in, w_in = x.shape

        # Adaptive upsampling: compute how many ×2 steps to reach 512×512.
        # For a 512 input with stride 32 (16×16 feature map), 5 steps needed:
        # 16→32→64→128→256→512. This adapts to different input sizes
        # without hardcoding the number of upsampling blocks.
        target_size = max(h_in, w_in)
        n_ups = 0
        while target_size < 512:
            target_size *= 2
            n_ups += 1
        n_ups = min(n_ups, len(self.up_blocks))

        # Auxiliary logits (from fused features at stride 32, training only)
        aux = None
        if self.use_aux and self.training:
            aux = self.aux_head(x)

        # Progressive upsampling with skip connections from backbone stage1
        for i in range(n_ups):
            skip = None
            if stage1_feat is not None:
                out_h = h_in * (2 ** (i + 1))
                if out_h == stage1_feat.shape[2]:
                    # At the matching stride (stride 4 → 128×128 for 512 input),
                    # inject early visual features as skip connection
                    skip = stage1_feat

            x = self.up_blocks[i](x, skip=skip)
            if i < len(self.refine):
                x = self.refine[i](x)

        # Final 1×1 conv to produce class logits
        logits = self.seg_head(x)  # [B, num_classes, H, W]

        return logits, aux


def build_decoder(cfg, num_classes=6):
    """Build decoder from config."""
    feat_channels = cfg.get('feat_channels', [128, 128, 256])
    up_channels = cfg.get('up_channels', [128, 64, 32])
    use_aux = cfg.get('use_aux', True)
    return LightDecoder(
        feat_channels=tuple(feat_channels),
        up_channels=tuple(up_channels),
        num_classes=num_classes,
        use_aux=use_aux,
    )
