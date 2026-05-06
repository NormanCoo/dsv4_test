"""
YoMoSeg Validation Script.

Computes mIoU, per-class IoU, pixel accuracy, and confusion matrix.
Optionally saves visualizations.

Usage:
    python tools/validate.py --weights runs/yomoseg/best_miou.pth \\
        --data-root ../../data/unified_offroad \\
        --cfg configs/yomoseg_t5.yaml
"""

import argparse
import os
import sys
import yaml
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models import build_yomoseg
from data.dataset import UnifiedOffroadDataset
from data.class_mapping import CLASS_NAMES, NUM_CLASSES, IGNORE_INDEX, colorize_mask


@torch.no_grad()
def validate(args):
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load config
    with open(args.cfg, 'r') as f:
        cfg = yaml.safe_load(f)

    # Build model
    model = build_yomoseg(cfg, num_classes=NUM_CLASSES, img_size=args.img_size)
    model = model.to(device)

    # Load weights
    checkpoint = torch.load(args.weights, map_location=device)
    if 'model' in checkpoint:
        checkpoint = checkpoint['model']
    missing, unexpected = model.load_state_dict(checkpoint, strict=False)
    if len(missing) > 0:
        print(f"Missing keys: {missing}")
    if len(unexpected) > 0:
        print(f"Unexpected keys: {unexpected}")
    model.eval()
    print(f"Loaded weights from {args.weights}")

    # Dataset
    dataset = UnifiedOffroadDataset(args.data_root, args.split, image_size=args.img_size)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )
    print(f"Validation samples: {len(dataset)}")

    # Metrics
    total_ious = []
    total_correct = 0
    total_pixels = 0
    confusion_matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    # Visualization output
    if args.viz_dir:
        os.makedirs(args.viz_dir, exist_ok=True)

    for batch_idx, (images, targets) in enumerate(tqdm(loader, desc='Validating')):
        images = images.to(device)
        targets_np = targets.numpy()

        logits = model(images)
        if isinstance(logits, tuple):
            logits = logits[0]
        preds = logits.argmax(dim=1)
        preds_np = preds.cpu().numpy()

        # Per-class IoU
        for b in range(images.shape[0]):
            ious = []
            mask = targets_np[b] != IGNORE_INDEX
            for cls in range(NUM_CLASSES):
                pred_cls = preds_np[b] == cls
                target_cls = targets_np[b] == cls
                intersection = (pred_cls & target_cls & mask).sum()
                union = ((pred_cls | target_cls) & mask).sum()
                ious.append(intersection / max(union, 1))
            total_ious.append(ious)

            # Pixel accuracy
            total_correct += ((preds_np[b] == targets_np[b]) & mask).sum()
            total_pixels += mask.sum()

            # Confusion matrix
            valid = mask
            for t in range(NUM_CLASSES):
                for p in range(NUM_CLASSES):
                    confusion_matrix[t, p] += ((targets_np[b] == t) & (preds_np[b] == p) & valid).sum()

            # Save visualizations: 4-panel mosaic (input | GT | prediction | overlay)
            # Only save a limited number (args.max_viz) to avoid filling the disk
            if args.viz_dir and batch_idx < args.max_viz // images.shape[0] + 1:
                img_path = os.path.join(args.viz_dir, f'val_{batch_idx}_{b}.jpg')
                # De-normalize image
                img = images[b].cpu().numpy().transpose(1, 2, 0)
                img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                img = (img * 255).clip(0, 255).astype(np.uint8)
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

                gt_color = colorize_mask(targets_np[b])
                gt_color = cv2.cvtColor(gt_color, cv2.COLOR_RGB2BGR)
                pred_color = colorize_mask(preds_np[b])
                pred_color = cv2.cvtColor(pred_color, cv2.COLOR_RGB2BGR)

                overlay = cv2.addWeighted(img, 0.5, pred_color, 0.5, 0)
                viz = np.concatenate([img, gt_color, pred_color, overlay], axis=1)
                cv2.imwrite(img_path, viz)

    # Compute metrics
    avg_ious = np.mean(total_ious, axis=0)
    miou = np.mean(avg_ious)
    pixel_acc = total_correct / max(total_pixels, 1)

    # Per-class IoU
    print("\n=== Results ===")
    print(f"mIoU: {miou:.4f}")
    print(f"Pixel Accuracy: {pixel_acc:.4f}")
    print(f"\nPer-class IoU:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name}: {avg_ious[i]:.4f}")

    # Per-class IoU from confusion matrix
    print(f"\nPer-class IoU (from confusion matrix):")
    iou_from_cm = np.diag(confusion_matrix) / (
        confusion_matrix.sum(axis=1) + confusion_matrix.sum(axis=0) - np.diag(confusion_matrix) + 1e-10
    )
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name}: {iou_from_cm[i]:.4f}")
    print(f"  mIoU(cm): {np.nanmean(iou_from_cm):.4f}")

    print(f"\nConfusion matrix:\n{confusion_matrix}")

    return miou, avg_ious


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='YoMoSeg Validation')
    parser.add_argument('--weights', type=str, required=True, help='Model weights path')
    parser.add_argument('--data-root', type=str, default='../../data/unified_offroad')
    parser.add_argument('--cfg', type=str, default='configs/yomoseg_t5.yaml')
    parser.add_argument('--split', type=str, default='val', choices=['val', 'test'])
    parser.add_argument('--img-size', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--viz-dir', type=str, default=None, help='Save visualizations')
    parser.add_argument('--max-viz', type=int, default=20, help='Max visualizations')
    args = parser.parse_args()

    validate(args)
