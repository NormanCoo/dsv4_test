"""
YoMoSeg: YOLO-MobileSAM Hybrid for Real-time Off-Road Semantic Segmentation.

Assembles TinyViT backbone + LightFPN neck + SAM-inspired decoder.
Supports:
- Multi-scale feature extraction
- Progressive upsampling with skip connections
- Auxiliary loss during training
- Pretrained MobileSAM weight loading
- ONNX export for TensorRT deployment
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union

from .backbone import build_backbone
from .neck import build_neck
from .decoder import build_decoder


class YoMoSeg(nn.Module):
    """
    YoMoSeg: YOLO-MobileSAM Hybrid Segmentation Model.

    Args:
        backbone_cfg: Backbone configuration dict
        neck_cfg: Neck configuration dict
        decoder_cfg: Decoder configuration dict
        num_classes: Number of segmentation classes
        img_size: Input image size (assumed square)
    """
    def __init__(self, backbone_cfg, neck_cfg, decoder_cfg,
                 num_classes=6, img_size=512):
        super().__init__()
        self.num_classes = num_classes
        self.img_size = img_size

        # Build components
        self.backbone = build_backbone(**backbone_cfg)
        self.neck = build_neck(neck_cfg, in_channels=neck_cfg['in_channels'])
        self.decoder = build_decoder(decoder_cfg, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass.

        Args:
            x: Input tensor [B, 3, H, W]

        Returns:
            Training: (logits, aux_logits)
            Inference: logits
        """
        # Backbone: multi-scale features
        features = self.backbone(x)

        # Neck: feature pyramid fusion
        # stage3: [B, C, H/16, W/16], stage4: [B, C, H/16, W/16]
        p3, p4, p5 = self.neck(features)

        # Stage1 for skip connection: [B, 64/128, H/4, W/4]
        stage1 = features.get('stage1', None)

        # Decoder
        logits, aux = self.decoder(p3, p4, p5, stage1_feat=stage1)

        if self.training:
            return logits, aux
        return logits

    def load_pretrained_backbone(self, checkpoint_path: str):
        """Load pretrained MobileSAM weights into backbone only."""
        if not os.path.exists(checkpoint_path):
            print(f"Warning: Pretrained checkpoint not found at {checkpoint_path}")
            return
        self.backbone.load_pretrained(checkpoint_path)

    def get_params_groups(self):
        """Get parameter groups with different learning rates."""
        # Backbone with lower LR (finetuning), rest with normal LR
        backbone_params = []
        neck_params = []
        decoder_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if 'backbone' in name:
                backbone_params.append(param)
            elif 'neck' in name:
                neck_params.append(param)
            else:
                decoder_params.append(param)

        return [
            {'params': backbone_params, 'lr_scale': 0.1},  # backbone finetune
            {'params': neck_params, 'lr_scale': 1.0},
            {'params': decoder_params, 'lr_scale': 1.0},
        ]

    def export_onnx(self, dummy_input=None):
        """Export to ONNX format for TensorRT conversion."""
        if dummy_input is None:
            dummy_input = torch.randn(1, 3, self.img_size, self.img_size)
        self.eval()
        traced = torch.jit.trace(self, dummy_input)
        return traced


def build_yomoseg(cfg: Dict, num_classes: int = 6, img_size: int = 512,
                  pretrained_backbone: Optional[str] = None) -> YoMoSeg:
    """
    Build YoMoSeg model from config dictionary.

    Args:
        cfg: Full model config dict (from YAML)
        num_classes: Number of segmentation classes
        img_size: Input image size
        pretrained_backbone: Path to pretrained MobileSAM checkpoint

    Returns:
        YoMoSeg model
    """
    model_cfg = cfg['model']
    backbone_cfg = model_cfg['backbone']
    neck_cfg = model_cfg['neck']
    decoder_cfg = model_cfg['decoder']

    model = YoMoSeg(
        backbone_cfg=backbone_cfg,
        neck_cfg=neck_cfg,
        decoder_cfg=decoder_cfg,
        num_classes=num_classes,
        img_size=img_size,
    )

    if pretrained_backbone and backbone_cfg.get('pretrained', False):
        model.load_pretrained_backbone(pretrained_backbone)

    return model
