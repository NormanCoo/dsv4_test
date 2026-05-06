"""
YoMoSeg Export Script.

Exports trained model to ONNX and TensorRT formats for Jetson deployment.

Usage:
    # Export to ONNX
    python tools/export.py --weights runs/yomoseg/best_miou.pth \\
        --cfg configs/yomoseg_t5.yaml --format onnx

    # Test ONNX with onnxruntime
    python tools/export.py --weights runs/yomoseg/best_miou.pth \\
        --cfg configs/yomoseg_t5.yaml --format onnx --test

    # Export to TensorRT (requires trtexec in PATH)
    python tools/export.py --weights runs/yomoseg/best_miou.pth \\
        --cfg configs/yomoseg_t5.yaml --format tensorrt --fp16
"""

import argparse
import os
import sys
import time
import yaml
from pathlib import Path

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models import build_yomoseg
from data.class_mapping import NUM_CLASSES


def export_onnx(model, output_path, img_size=512, dynamic_batch=True, opset=17):
    """Export model to ONNX format.

    Args:
        model: YoMoSeg model
        output_path: Output .onnx file path
        img_size: Input image size
        dynamic_batch: Enable dynamic batch dimension
        opset: ONNX opset version
    """
    model.eval()
    device = next(model.parameters()).device

    # Create dummy input
    dummy = torch.randn(1, 3, img_size, img_size, device=device)

    # Dynamic axes
    dynamic_axes = {
        'input': {0: 'batch_size'},
        'output': {0: 'batch_size'},
    } if dynamic_batch else None

    # Export
    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=dynamic_axes if dynamic_batch else None,
        opset_version=opset,
        do_constant_folding=True,
    )
    print(f"ONNX exported to {output_path}")
    print(f"  Input: [B, 3, {img_size}, {img_size}]")
    print(f"  Output: [B, {NUM_CLASSES}, {img_size}, {img_size}]")


def test_onnx(onnx_path, img_size=512):
    """Test ONNX model with onnxruntime.

    Args:
        onnx_path: Path to .onnx file
        img_size: Input image size
    """
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed. Install with: pip install onnxruntime-gpu")
        return

    # Create inference session
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    session = ort.InferenceSession(onnx_path, providers=providers)

    # Run inference
    dummy = np.random.randn(1, 3, img_size, img_size).astype(np.float32)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # Warmup
    for _ in range(5):
        session.run([output_name], {input_name: dummy})

    # Benchmark
    n_runs = 100
    start = time.time()
    for _ in range(n_runs):
        session.run([output_name], {input_name: dummy})
    elapsed = time.time() - start

    output = session.run([output_name], {input_name: dummy})[0]
    print(f"ONNX test passed!")
    print(f"  Output shape: {output.shape}")
    print(f"  Avg inference time: {elapsed/n_runs*1000:.2f} ms")
    print(f"  FPS: {n_runs/elapsed:.1f}")


def export_tensorrt(onnx_path, output_path, fp16=True, workspace=8):
    """Export ONNX to TensorRT engine using trtexec.

    Args:
        onnx_path: Path to .onnx file
        output_path: Output .engine file path
        fp16: Enable FP16 precision
        workspace: Max workspace size in GB
    """
    cmd = f"trtexec --onnx={onnx_path} --saveEngine={output_path}"
    if fp16:
        cmd += " --fp16"
    cmd += f" --workspace={workspace * 1073741824}"  # Convert GB to bytes

    print(f"Running: {cmd}")
    ret = os.system(cmd)
    if ret == 0:
        engine_size = os.path.getsize(output_path) / (1024 * 1024)
        print(f"TensorRT engine saved to {output_path}")
        print(f"  Engine size: {engine_size:.1f} MB")
        if fp16:
            print(f"  Precision: FP16")
    else:
        print(f"Error: trtexec failed (exit code {ret})")


def main():
    parser = argparse.ArgumentParser(description='YoMoSeg Export')
    parser.add_argument('--weights', type=str, required=True,
                        help='PyTorch weights path')
    parser.add_argument('--cfg', type=str, default='configs/yomoseg_t5.yaml',
                        help='Model config')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path (default: same as weights with new extension)')
    parser.add_argument('--img-size', type=int, default=512,
                        help='Input image size')
    parser.add_argument('--format', type=str, default='onnx',
                        choices=['onnx', 'tensorrt'],
                        help='Export format')
    parser.add_argument('--fp16', action='store_true',
                        help='Use FP16 for TensorRT')
    parser.add_argument('--test', action='store_true',
                        help='Test exported model')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # Load config and model
    with open(args.cfg, 'r') as f:
        cfg = yaml.safe_load(f)

    model = build_yomoseg(cfg, num_classes=NUM_CLASSES, img_size=args.img_size)
    model = model.to(device)

    # Load weights
    checkpoint = torch.load(args.weights, map_location=device)
    if 'model' in checkpoint:
        checkpoint = checkpoint['model']
    model.load_state_dict(checkpoint, strict=False)
    model.eval()

    # Determine output path
    if args.output is None:
        base = Path(args.weights).with_suffix('')
        if args.format == 'onnx':
            output_path = str(base) + '.onnx'
        else:
            output_path = str(base) + '.engine'
    else:
        output_path = args.output

    # Export
    if args.format == 'onnx':
        export_onnx(model, output_path, args.img_size)
        if args.test:
            test_onnx(output_path, args.img_size)

    elif args.format == 'tensorrt':
        onnx_path = output_path.replace('.engine', '.onnx')
        if not os.path.exists(onnx_path):
            export_onnx(model, onnx_path, args.img_size)
        export_tensorrt(onnx_path, output_path, fp16=args.fp16)

    print(f"\nDone! Run prediction with TensorRT engine:")
    print(f"  python tools/predict.py --weights {output_path} --source test.jpg")


if __name__ == '__main__':
    main()
