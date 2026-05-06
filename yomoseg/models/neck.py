"""
YoMoSeg Neck: Lightweight PAN-FPN for multi-scale feature fusion.

Inspired by YOLOv8/YOLO26 PAN-FPN but adapted for TinyViT's feature dimensions.
- Takes multi-scale features from backbone stages
- Top-down path with lateral connections
- Efficient: all convolutions are depthwise-separable where possible
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple


class ConvNorm(nn.Module):
    """Conv2d + BatchNorm + SiLU (standard YOLO-style block)."""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None, groups=1):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DWConv(nn.Module):
    """Depthwise separable convolution: DW + PW."""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__()
        self.dw = ConvNorm(in_channels, in_channels, kernel_size, stride, groups=in_channels)
        self.pw = ConvNorm(in_channels, out_channels, 1)

    def forward(self, x):
        return self.pw(self.dw(x))


class C2f(nn.Module):
    """
    Lightweight C2f (CSP-inspired) block.
    Simplified version of YOLO's C2f for efficiency.
    """
    def __init__(self, in_channels, out_channels, n=1, shortcut=True):
        super().__init__()
        self.c = out_channels // 2  # hidden channels
        self.cv1 = ConvNorm(in_channels, 2 * self.c, 1)
        self.cv2 = ConvNorm((2 + n) * self.c, out_channels, 1)
        self.m = nn.ModuleList([
            ConvNorm(self.c, self.c, 3) for _ in range(n)
        ])
        self.shortcut = shortcut

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class LightFPN(nn.Module):
    """
    Lightweight Feature Pyramid Network (PAN-FPN style).

    Takes multi-scale features from TinyViT backbone and produces
    fused features at 3 scales for the decoder.

    Input features:
        C3: [B, 160, H/16, W/16]  (or 256/384 for larger variants)
        C4: [B, 320, H/16, W/16]  (or 448/576 for larger variants)

    Since TinyViT stages 2-4 are all at H/16 resolution, we fuse
    them with channel projection rather than spatial up/down-sampling.

    Output features:
        P3: [B, 128, H/16, W/16]
        P4: [B, 128, H/16, W/16]
        P5: [B, 256, H/32, W/32]
    """
    def __init__(self, in_channels=(160, 320), out_channels=(128, 128, 256)):
        super().__init__()
        c3_ch, c4_ch = in_channels  # channels from stage3, stage4
        p3_ch, p4_ch, p5_ch = out_channels

        # Lateral connections (1x1 convs to project to uniform channels)
        self.lateral_c3 = ConvNorm(c3_ch, p4_ch, 1)  # 160→128
        self.lateral_c4 = ConvNorm(c4_ch, p5_ch, 1)  # 320→256

        # Top-down path (P5 → P4)
        self.top_down = ConvNorm(p5_ch, p4_ch, 1)

        # Fusion blocks
        self.fuse_p4 = C2f(p4_ch + p4_ch, p4_ch, n=1)  # cat(lateral_c3, top_down) → 128
        self.fuse_p5 = C2f(p5_ch, p5_ch, n=1)

        # Bottom-up path (P4 → P3)
        self.downsample_p4 = DWConv(p4_ch, p3_ch, 3, stride=2)
        self.p5_to_p3 = ConvNorm(p5_ch, p3_ch, 1)  # project P5 channels to P3 level
        self.fuse_p3 = C2f(p3_ch + p3_ch, p3_ch, n=1)  # cat(p5_proj, p4_down)

        # Output projection
        self.out_p3 = ConvNorm(p3_ch, p3_ch, 1)
        self.out_p4 = ConvNorm(p4_ch, p4_ch, 1)
        self.out_p5 = ConvNorm(p5_ch, p5_ch, 1)

    def forward(self, features):
        """
        Args:
            features: Dict with keys 'stage3' [B,C3,H/16,W/16], 'stage4' [B,C4,H/16,W/16]

        Returns:
            Tuple of (P3, P4, P5) features.

        Architecture flow (using T5 channels as example):
                                     C4 (320 ch)
                                        │
                                    lateral_c4 (1×1, 256→256)
                                        │
                                      fuse_p5 (C2f)
                                        │
                                      P5 (256 ch) ──→ top_down (1×1, 256→128)
                                        │                 │
                                    p5_to_p3 (1×1)    lat_c3 (from C3, 1×1, 160→128)
                                        │                 │
                                  P5_proj (128 ch)      P5_up (128 ch, after interp)
                                        │                 │
                                    fuse_p3 ──────────── fuse_p4
                                        │                 │
                                      P3 (128 ch)       P4 (128 ch)
        """
        c3 = features['stage3']  # [B, 160, H/16, W/16]
        c4 = features['stage4']  # [B, 320, H/16, W/16]

        # Lateral
        lat_c3 = self.lateral_c3(c3)  # → [B, 128, H/16, W/16]
        lat_c4 = self.lateral_c4(c4)  # → [B, 256, H/16, W/16]

        # Top-down: P5
        p5 = self.fuse_p5(lat_c4)  # [B, 256, H/16, W/16]

        # Top-down: P5 → up → fuse → P4
        p5_up = self.top_down(p5)
        if p5_up.shape[-2:] != lat_c3.shape[-2:]:
            p5_up = F.interpolate(p5_up, size=lat_c3.shape[-2:], mode='bilinear', align_corners=False)
        p4 = self.fuse_p4(torch.cat([lat_c3, p5_up], dim=1))  # [B, 128, H/16, W/16]

        # Bottom-up: P4 → downsample → fuse → P3
        p4_down = self.downsample_p4(p4)  # [B, 128, H/32, W/32]
        p5_proj = self.p5_to_p3(p5)  # [B, 128, H/16, W/16]
        if p5_proj.shape[-2:] != p4_down.shape[-2:]:
            p5_proj = F.interpolate(p5_proj, size=p4_down.shape[-2:], mode='bilinear', align_corners=False)
        p3 = self.fuse_p3(torch.cat([p5_proj, p4_down], dim=1))

        # Output projections
        p3 = self.out_p3(p3)
        p4 = self.out_p4(p4)
        p5 = self.out_p5(p5)

        return p3, p4, p5


def build_neck(cfg, in_channels):
    """Build neck from config."""
    out_channels = cfg.get('out_channels', [128, 128, 256])
    return LightFPN(in_channels=in_channels, out_channels=tuple(out_channels))
