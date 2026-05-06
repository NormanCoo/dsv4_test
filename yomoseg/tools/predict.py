"""
YoMoSeg Prediction Script.

Run inference on images or video streams.

Usage:
    # Single image
    python tools/predict.py --weights runs/yomoseg/best_miou.pth \\
        --source test.jpg --cfg configs/yomoseg_t5.yaml

    # Image directory
    python tools/predict.py --weights runs/yomoseg/best_miou.pth \\
        --source ./images/ --cfg configs/yomoseg_t5.yaml

    # Video file
    python tools/predict.py --weights runs/yomoseg/best_miou.pth \\
        --source video.mp4 --cfg configs/yomoseg_t5.yaml

    # Camera
    python tools/predict.py --weights runs/yomoseg/best_miou.pth \\
        --source 0 --cfg configs/yomoseg_t5.yaml
"""

import argparse
import os
import sys
import time
import yaml
from pathlib import Path

import cv2
import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models import build_yomoseg
from data.class_mapping import CLASS_NAMES, NUM_CLASSES, ID2BGR, IGNORE_INDEX
from data.transforms import IMAGENET_MEAN, IMAGENET_STD


class YoMoSegPredictor:
    """YoMoSeg inference wrapper."""
    def __init__(self, weights_path, cfg_path, device='cuda', img_size=512):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.img_size = img_size

        # Load config
        with open(cfg_path, 'r') as f:
            self.cfg = yaml.safe_load(f)

        # Build model
        self.model = build_yomoseg(self.cfg, num_classes=NUM_CLASSES, img_size=img_size)
        self.model = self.model.to(self.device)

        # Load weights
        checkpoint = torch.load(weights_path, map_location=self.device)
        if 'model' in checkpoint:
            checkpoint = checkpoint['model']
        self.model.load_state_dict(checkpoint, strict=False)
        self.model.eval()
        print(f"Loaded weights from {weights_path}")

    @torch.no_grad()
    def predict(self, image_bgr):
        """Run inference on a BGR image.

        Pipeline: BGR→RGB → resize → normalize → tensor → model → argmax → resize back → overlay

        Args:
            image_bgr: numpy array (H, W, 3) in BGR format

        Returns:
            mask: numpy array (H, W) with class IDs (0-5)
            overlay: BGR image with semi-transparent segmentation overlay
        """
        orig_h, orig_w = image_bgr.shape[:2]

        # Preprocess: resize to model input size + ImageNet normalization
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (self.img_size, self.img_size),
                                 interpolation=cv2.INTER_LINEAR)
        img_norm = img_resized.astype(np.float32) / 255.0
        img_norm = (img_norm - IMAGENET_MEAN) / IMAGENET_STD

        # To tensor [1, 3, H, W]
        tensor = torch.from_numpy(img_norm.transpose(2, 0, 1)).float()
        tensor = tensor.unsqueeze(0).to(self.device)

        # Inference (single forward pass)
        logits = self.model(tensor)
        if isinstance(logits, tuple):
            logits = logits[0]  # discard aux_logits in eval mode

        # Postprocess: argmax over class dimension → class IDs
        pred = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

        # Resize prediction back to original image resolution
        if (pred.shape[0] != orig_h or pred.shape[1] != orig_w):
            pred = cv2.resize(pred, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

        # Colorize: create semi-transparent overlay on original image
        overlay = self._colorize_overlay(image_bgr, pred)

        return pred, overlay

    def _colorize_overlay(self, image_bgr, mask, alpha=0.5):
        """Create overlay visualization."""
        mask_color = np.zeros_like(image_bgr, dtype=np.uint8)
        for cls_id in range(NUM_CLASSES):
            mask_color[mask == cls_id] = ID2BGR[cls_id]
        overlay = cv2.addWeighted(image_bgr, 1 - alpha, mask_color, alpha, 0)
        return overlay


def main():
    parser = argparse.ArgumentParser(description='YoMoSeg Prediction')
    parser.add_argument('--weights', type=str, required=True)
    parser.add_argument('--cfg', type=str, default='configs/yomoseg_t5.yaml')
    parser.add_argument('--source', type=str, default='0',
                        help='Image path, directory, video path, or camera index')
    parser.add_argument('--img-size', type=int, default=512)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--output', type=str, default='output',
                        help='Output directory')
    parser.add_argument('--show', action='store_true', help='Display results')
    parser.add_argument('--save', action='store_true', help='Save results')
    parser.add_argument('--fps', action='store_true', help='Show FPS')
    args = parser.parse_args()

    # Create predictor
    predictor = YoMoSegPredictor(args.weights, args.cfg, args.device, args.img_size)

    # Parse source
    source = args.source
    if source.isdigit():
        source = int(source)

    if isinstance(source, int) or os.path.isfile(source) and \
            source.split('.')[-1] in ('mp4', 'avi', 'mov', 'mkv', 'webm'):
        # Video or camera
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"Error: Could not open source: {source}")
            return

        if args.output and args.save:
            os.makedirs(args.output, exist_ok=True)

        fps_counter = 0
        fps_time = time.time()
        fps = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Inference
            mask, overlay = predictor.predict(frame)

            # FPS
            if args.fps:
                fps_counter += 1
                if time.time() - fps_time >= 1.0:
                    fps = fps_counter
                    fps_counter = 0
                    fps_time = time.time()
                cv2.putText(overlay, f"FPS: {fps}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if args.show:
                cv2.imshow('YoMoSeg', overlay)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            if args.save:
                out_path = os.path.join(args.output, f"frame_{fps_counter:06d}.jpg")
                cv2.imwrite(out_path, overlay)

        cap.release()
        cv2.destroyAllWindows()

    elif os.path.isdir(source):
        # Image directory
        os.makedirs(args.output, exist_ok=True)
        for fname in sorted(os.listdir(source)):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                continue
            img_path = os.path.join(source, fname)
            img = cv2.imread(img_path)
            if img is None:
                continue

            mask, overlay = predictor.predict(img)

            if args.save:
                out_path = os.path.join(args.output, f"seg_{fname}")
                cv2.imwrite(out_path, overlay)

            if args.show:
                cv2.imshow('YoMoSeg', overlay)
                if cv2.waitKey(0) & 0xFF == ord('q'):
                    break

        cv2.destroyAllWindows()

    else:
        # Single file
        img = cv2.imread(source)
        if img is None:
            print(f"Error: Could not read image: {source}")
            return

        mask, overlay = predictor.predict(img)

        if args.save:
            os.makedirs(args.output, exist_ok=True)
            out_path = os.path.join(args.output, f"seg_{os.path.basename(source)}")
            cv2.imwrite(out_path, overlay)
            print(f"Saved to {out_path}")

        if args.show:
            cv2.imshow('YoMoSeg', overlay)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
