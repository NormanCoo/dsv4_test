# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

This workspace contains two major computer vision projects focused on **semantic segmentation** and **object detection**:

- **MobileSAM** — Lightweight Segment Anything Model for efficient image segmentation (both v1 and v2)
- **Ultralytics YOLO** — Object detection, instance segmentation, pose estimation, tracking, and classification framework

## Build / Install

### Ultralytics
```bash
# Editable install from local source
cd ultralytics && pip install -e .

# Run tests
cd ultralytics && pip install -e ".[dev]" && pytest tests/           # all tests
cd ultralytics && pytest tests/test_cli.py -k "test_train"            # single test
cd ultralytics && pytest tests/test_python.py                         # python API tests

# CLI usage
yolo predict model=yolo26n.pt source='https://ultralytics.com/images/bus.jpg'
yolo train data=coco8.yaml epochs=100 imgsz=640 device=cpu
```

### MobileSAM
```bash
# Editable install
cd MobileSAM && pip install -e .

# Run demo app
cd MobileSAM/app && pip install -r requirements.txt && python app.py

# Export to ONNX
python MobileSAM/scripts/export_onnx_model.py --checkpoint ./weights/mobile_sam.pt --model-type vit_t --output ./mobile_sam.onnx
```

## Code Architecture

### MobileSAM ([MobileSAM/](MobileSAM/))
- **mobile_sam/** — Core SAM inference: predictor, automatic mask generator, model building
- **MobileSAMv2/** — v2 with EfficientViT backbone:
  - `efficientvit/` — Backbone model definitions (backbone, cls, sam, seg heads)
  - `mobilesamv2/` — Mask decoder, prompt encoder, SAM model, automatic mask generator
  - `tinyvit/` — TinyViT image encoder (used in v1)
- **scripts/** — ONNX export, automatic mask generation scripts
- **app/** — Gradio web demo for interactive segmentation
- **weights/** — Pre-trained model checkpoints

### Ultralytics YOLO ([ultralytics/](ultralytics/))
- **ultralytics/**
  - `cfg/` — Model YAML configs and dataset defaults
  - `data/` — Dataset loading, augmentation, preprocessing
  - `engine/` — Trainer, validator, predictor, model base classes
  - `models/` — Task-specific model implementations (detect, segment, pose, classify, obb)
  - `nn/` — Neural network modules (conv, transformer, block modules)
  - `trackers/` — Object tracking (ByteTrack, BoT-SORT)
  - `solutions/` — High-level solution demos (streamlit, flask)
  - `utils/` — Metrics, plotting, files, torch utils, callbacks
  - `hub/` — Ultralytics HUB integration
- **tests/** — CLI tests, Python API tests, export tests, CUDA tests
- **examples/** — Deployment examples (ONNX, TensorRT, OpenVINO, CoreML, etc.)

## Development Notes

- Python 3.8+ required, PyTorch 1.7+ required
- The parent directory (`d:/REAL/CS/Semantic_Segmantation/`) contains additional segmentation projects and datasets (RELLIS, OffRoadSynth, GOOSE) used for off-road / autonomous driving research
- For dataset operations, data lives in `d:/REAL/CS/Semantic_Segmantation/data/`
- Ultralytics tests use `pytest` markers: `@pytest.mark.slow` tests are skipped unless `--slow` is passed
- Ultralytics code style: ruff (line-length=120), isort, yapf, docformatter
