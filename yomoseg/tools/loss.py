"""
Loss functions for YoMoSeg training.

- CrossEntropyLoss (weighted)
- DiceLoss
- CompositeLoss (CE + Dice + Aux)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedCE(nn.Module):
    """Weighted Cross-Entropy Loss for semantic segmentation."""
    def __init__(self, ignore_index=255, weight=None):
        super().__init__()
        self.ignore_index = ignore_index
        self.weight = weight

    def forward(self, logits, target):
        """logits: [B, C, H, W], target: [B, H, W]"""
        return F.cross_entropy(
            logits, target, weight=self.weight,
            ignore_index=self.ignore_index, reduction='mean',
        )


class DiceLoss(nn.Module):
    """Multi-class Dice Loss."""
    def __init__(self, ignore_index=255, smooth=1e-5):
        super().__init__()
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits, target):
        """logits: [B, C, H, W], target: [B, H, W]"""
        num_classes = logits.shape[1]
        pred = F.softmax(logits, dim=1)  # [B, C, H, W]

        # Create one-hot target
        mask = (target != self.ignore_index).unsqueeze(1).float()  # [B, 1, H, W]
        target_clamped = torch.clamp(target, min=0, max=num_classes - 1)
        target_one_hot = F.one_hot(
            target_clamped, num_classes=num_classes
        ).permute(0, 3, 1, 2).float()  # [B, C, H, W]
        target_one_hot = target_one_hot * mask

        # Compute Dice per class
        intersection = (pred * target_one_hot).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        loss = 1 - dice.mean()
        return loss


class CompositeLoss(nn.Module):
    """
    Composite loss: CE + Dice + Auxiliary.

    Reference: EdgeMambaSeg CompositeLoss.
    """
    def __init__(self, num_classes=6, ignore_index=255,
                 ce_weight=1.0, dice_weight=0.3, aux_weight=0.4,
                 class_weights=None):
        super().__init__()
        if class_weights is not None:
            ce_weight_tensor = torch.tensor(class_weights, dtype=torch.float)
        else:
            ce_weight_tensor = None

        self.ce = WeightedCE(ignore_index=ignore_index, weight=ce_weight_tensor)
        self.dice = DiceLoss(ignore_index=ignore_index)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.aux_weight = aux_weight

    def forward(self, logits, target, aux_logits=None):
        """Compute composite loss.

        Args:
            logits: Main segmentation logits [B, C, H, W]
            target: Ground truth [B, H, W]
            aux_logits: Auxiliary logits [B, C, H_aux, W_aux] (optional)

        Returns:
            total_loss, loss_dict
        """
        # Main loss
        loss_ce = self.ce(logits, target) * self.ce_weight
        loss_dice = self.dice(logits, target) * self.dice_weight
        total_loss = loss_ce + loss_dice

        losses = {
            'loss_ce': loss_ce.item(),
            'loss_dice': loss_dice.item(),
        }

        # Auxiliary loss
        if aux_logits is not None and self.aux_weight > 0:
            # Upsample aux logits to match target if needed
            if aux_logits.shape[-2:] != target.shape[-2:]:
                aux_logits = F.interpolate(
                    aux_logits, size=target.shape[-2:],
                    mode='bilinear', align_corners=False,
                )
            loss_aux = (self.ce(aux_logits, target) + self.dice(aux_logits, target)) * 0.5
            total_loss = total_loss + loss_aux * self.aux_weight
            losses['loss_aux'] = loss_aux.item()

        losses['loss_total'] = total_loss.item()
        return total_loss, losses


class EMA:
    """Exponential Moving Average for model weights.

    Reference: EdgeMambaSeg EMA implementation.
    """
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self.register()

    def register(self):
        """Register model parameters for EMA."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        """Update EMA weights."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    def apply_shadow(self):
        """Apply EMA weights to model (for validation)."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self):
        """Restore original model weights after validation."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}
