# YoMoSeg 操作流程指南

## 目录

- [1. 项目概述](#1-项目概述)
- [2. 环境配置](#2-环境配置)
- [3. 数据准备](#3-数据准备)
- [4. 下载预训练权重](#4-下载预训练权重)
- [5. 模型训练](#5-模型训练)
- [6. 模型验证](#6-模型验证)
- [7. 推理预测](#7-推理预测)
- [8. 模型导出与部署](#8-模型导出与部署)
- [9. 完整工作流](#9-完整工作流)
- [10. 常见问题](#10-常见问题)

---

## 1. 项目概述

YoMoSeg（YOLO-MobileSAM Hybrid）是一个面向**越野地形语义分割**的轻量化实时分割模型，基于 MobileSAM 的 TinyViT 主干 + LightFPN 颈 + SAM 启发式解码器。

### 模型变体

| 配置 | 主干 | 参数量 | 每GPU Batch | 适用场景 |
|------|------|--------|------------|---------|
| `yomoseg_t5.yaml` | TinyViT-5M | 8.08M | 16 | **Jetson 实时推理（推荐）** |
| `yomoseg_t11.yaml` | TinyViT-11M | ~13M | 12 | 精度优先中档 |
| `yomoseg_t21.yaml` | TinyViT-21M | ~23M | 8 | 最高精度 |

### 类别定义（OTTD-6）

| ID | 类别 | 颜色 | 说明 |
|----|------|------|------|
| 0 | Paved | 灰 `[128,128,128]` | 铺装路面 |
| 1 | Granular | 深绿 `[0,128,0]` | 碎石/砂土 |
| 2 | Vegetation | 绿 `[0,255,0]` | 植被 |
| 3 | Rough | 黄 `[255,255,0]` | 崎岖地形 |
| 4 | Water | 蓝 `[0,0,255]` | 水面 |
| 5 | Obstacle | 红 `[255,0,0]` | 障碍物 |
| 255 | Ignore | — | 忽略标签 |

---

## 2. 环境配置

### 2.1 基础依赖

在 `dsv4_test/` 目录下执行：

```bash
# PyTorch（CUDA 12.1，根据你的 CUDA 版本调整）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 项目依赖
pip install pyyaml tqdm opencv-python numpy tensorboard

# ONNX 导出（可选）
pip install onnx onnxruntime-gpu

# TensorRT 部署（在 Jetson 上需要）
pip install tensorrt  # Jetson 上预装或用 jetpack
```

### 2.2 Docker 环境（推荐）

```bash
docker run --gpus all -it --shm-size=8g \
  -v d:/REAL/CS/Semantic_Segmantation:/workspace \
  nvcr.io/nvidia/pytorch:23.12-py3 \
  bash

cd /workspace/dsv4_test
pip install pyyaml tqdm opencv-python numpy
```

---

## 3. 数据准备

数据集已构建在 `d:/REAL/CS/Semantic_Segmantation/data/unified_offroad/` 目录下。

### 3.1 目录结构

```
unified_offroad/
├── images/            # RGB 图像（*.jpg / *.png）
│   ├── rugd_xxx.jpg
│   └── ...
├── labels/            # 单通道 PNG 标签（0-5, 255=ignore）
│   ├── rugd_xxx.png
│   └── ...
├── splits/            # 数据集划分
│   ├── train.txt      # 5209 训练样本
│   ├── val.txt        # 1400 验证样本
│   ├── test.txt       # 832 测试样本
│   ├── rugd_train.txt # RUGD 单独划分
│   ├── goose_train.txt # GOOSE 单独划分
│   └── ...
├── class_mapping.json # 类别映射
└── class_weights.npy  # 类别权重（用于加权采样）
```

### 3.2 数据加载方式

`UnifiedOffroadDataset` 自动从 `splits/{train,val,test}.txt` 读取文件列表，每行一个样本 ID（无扩展名）。

```python
from data.dataset import UnifiedOffroadDataset

dataset = UnifiedOffroadDataset(
    root_dir='d:/REAL/CS/Semantic_Segmantation/data/unified_offroad',
    split='train',
    image_size=512,
)
```

---

## 4. 下载预训练权重

MobileSAM 的 TinyViT 预训练权重用于 backbone 初始化，能显著加速收敛。

```bash
# 创建目录
mkdir -p ../MobileSAM/weights

# 下载 MobileSAM 预训练权重
wget -P ../MobileSAM/weights/ \
  https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt

# 验证下载
ls -lh ../MobileSAM/weights/mobile_sam.pt
# 预期输出：约 38MB
```

---

## 5. 模型训练

所有训练命令在 `yomoseg/` 目录下执行。

### 5.1 单卡训练

```bash
cd yomoseg

# T5 版本（推荐）
python tools/train.py \
    --cfg configs/yomoseg_t5.yaml \
    --data-root d:/REAL/CS/Semantic_Segmantation/data/unified_offroad \
    --pretrained ../MobileSAM/weights/mobile_sam.pt \
    --batch-size 16 \
    --epochs 200 \
    --output runs/yomoseg_t5

# T11 版本
python tools/train.py \
    --cfg configs/yomoseg_t11.yaml \
    --data-root d:/REAL/CS/Semantic_Segmantation/data/unified_offroad \
    --pretrained ../MobileSAM/weights/mobile_sam.pt \
    --batch-size 12 \
    --epochs 200 \
    --output runs/yomoseg_t11

# T21 版本
python tools/train.py \
    --cfg configs/yomoseg_t21.yaml \
    --data-root d:/REAL/CS/Semantic_Segmantation/data/unified_offroad \
    --pretrained ../MobileSAM/weights/mobile_sam.pt \
    --batch-size 8 \
    --epochs 200 \
    --output runs/yomoseg_t21
```

### 5.2 多卡 DDP 训练（推荐）

```bash
# 4 卡训练 T5
torchrun --nproc_per_node=4 tools/train.py \
    --cfg configs/yomoseg_t5.yaml \
    --data-root d:/REAL/CS/Semantic_Segmantation/data/unified_offroad \
    --pretrained ../MobileSAM/weights/mobile_sam.pt \
    --batch-size 16 \
    --epochs 200 \
    --output runs/yomoseg_t5
```

> DDP 模式下 backbone 学习率自动缩放为 0.1×（微调），neck/decoder 使用全学习率。

### 5.3 断点续训

```bash
python tools/train.py \
    --cfg configs/yomoseg_t5.yaml \
    --data-root d:/REAL/CS/Semantic_Segmantation/data/unified_offroad \
    --resume runs/yomoseg_t5/latest.pth \
    --output runs/yomoseg_t5
```

### 5.4 训练参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--cfg` | `configs/yomoseg_t5.yaml` | 模型配置 |
| `--data-root` | `d:/REAL/CS/.../unified_offroad` | 数据集路径 |
| `--batch-size` | 16 | 每 GPU Batch 大小 |
| `--epochs` | 200 | 训练轮数 |
| `--lr` | 0.003 (T5/T11) / 0.002 (T21) | 初始学习率 |
| `--img-size` | 512 | 输入图像尺寸 |
| `--pretrained` | None | MobileSAM 预训练权重路径 |
| `--resume` | None | 断点续训路径 |
| `--output` | `runs/yomoseg` | 输出目录 |

### 5.5 训练特性

| 特性 | 说明 |
|------|------|
| **PolyLR** | 多项式学习率衰减 + 5 epoch 线性预热 |
| **EMA** | 指数移动平均（decay=0.999），验证时使用 shadow weights |
| **AMP** | 自动混合精度训练（GPU 可用时自动开启） |
| **CompositeLoss** | CE Loss + Dice Loss + Auxiliary Loss |
| **梯度裁剪** | max_norm=1.0 |
| **数据增强** | RandomResizedCrop + RandomFlip + ColorJitter |
| **TensorBoard** | 记录 loss/mIoU/每类 IoU |

### 5.6 损失函数

```
Loss = ce_weight × CE + dice_weight × Dice + aux_weight × (CE_aux + Dice_aux) / 2
```

默认权重：`ce_weight=1.0`, `dice_weight=0.3`, `aux_weight=0.4`

### 5.7 训练输出

```
runs/yomoseg_t5/
├── best_miou.pth              # 最佳 mIoU 模型权重
├── latest.pth                 # 最新完整 checkpoint（含 optimizer/ema/scaler）
├── epoch_10.pth               # 每 10 轮保存
├── epoch_20.pth
├── config.yaml                # 训练配置副本
├── tensorboard/               # TensorBoard 事件文件
│   └── events.out.tfevents.*
```

#### Checkpoint 文件内容

```python
checkpoint = {
    'epoch': epoch,              # 当前轮次
    'model': state_dict,         # 模型权重
    'optimizer': state_dict,     # 优化器状态
    'best_miou': best_miou,      # 最佳 mIoU
    'ema': ema.shadow,           # EMA shadow 权重
    'scaler': scaler_state,      # AMP 梯度缩放器状态
}
```

### 5.8 可视化训练过程

```bash
tensorboard --logdir runs/yomoseg_t5/tensorboard --port 6006
```

浏览器打开 `http://localhost:6006`，查看 loss、mIoU、每类 IoU 曲线。

---

## 6. 模型验证

### 6.1 基础验证

```bash
python tools/validate.py \
    --weights runs/yomoseg_t5/best_miou.pth \
    --data-root d:/REAL/CS/Semantic_Segmantation/data/unified_offroad \
    --cfg configs/yomoseg_t5.yaml \
    --split val \
    --batch-size 16
```

输出示例：

```
Device: cuda
Loaded weights from runs/yomoseg_t5/best_miou.pth
Validation samples: 1400

=== Results ===
mIoU: 0.7234
Pixel Accuracy: 0.8912

Per-class IoU:
  Paved: 0.8512
  Granular: 0.6734
  Vegetation: 0.8921
  Rough: 0.5213
  Water: 0.6543
  Obstacle: 0.8234

Per-class IoU (from confusion matrix):
  ...

Confusion matrix:
[[...]]
```

### 6.2 测试集验证

```bash
python tools/validate.py \
    --weights runs/yomoseg_t5/best_miou.pth \
    --data-root d:/REAL/CS/Semantic_Segmantation/data/unified_offroad \
    --cfg configs/yomoseg_t5.yaml \
    --split test
```

### 6.3 带可视化输出的验证

```bash
python tools/validate.py \
    --weights runs/yomoseg_t5/best_miou.pth \
    --data-root d:/REAL/CS/Semantic_Segmantation/data/unified_offroad \
    --cfg configs/yomoseg_t5.yaml \
    --split test \
    --viz-dir runs/yomoseg_t5/viz \
    --max-viz 40
```

可视化输出为拼接图（4 联）：`原图 | GT 标签 | 预测结果 | 叠加融合`

### 6.4 验证参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--weights` | — | **必填** 模型权重路径 |
| `--data-root` | `../../data/unified_offroad` | 数据集路径 |
| `--cfg` | `configs/yomoseg_t5.yaml` | 模型配置 |
| `--split` | `val` | 验证集划分（val/test） |
| `--img-size` | 512 | 输入尺寸 |
| `--batch-size` | 16 | Batch 大小 |
| `--viz-dir` | None | 可视化保存目录 |
| `--max-viz` | 20 | 最大可视化数量 |

---

## 7. 推理预测

`tools/predict.py` 支持单图、图片目录、视频文件和摄像头实时推理。

### 7.1 单张图片

```bash
python tools/predict.py \
    --weights runs/yomoseg_t5/best_miou.pth \
    --source test.jpg \
    --cfg configs/yomoseg_t5.yaml \
    --save --show
```

### 7.2 图片目录批处理

```bash
python tools/predict.py \
    --weights runs/yomoseg_t5/best_miou.pth \
    --source ./input_images/ \
    --cfg configs/yomoseg_t5.yaml \
    --save
```

输出保存至 `output/seg_*.jpg`。

### 7.3 视频推理

```bash
python tools/predict.py \
    --weights runs/yomoseg_t5/best_miou.pth \
    --source video.mp4 \
    --cfg configs/yomoseg_t5.yaml \
    --save --fps
```

### 7.4 摄像头实时推理

```bash
python tools/predict.py \
    --weights runs/yomoseg_t5/best_miou.pth \
    --source 0 \
    --cfg configs/yomoseg_t5.yaml \
    --show --fps
```

按 `q` 退出。

### 7.5 Python API 调用

```python
from tools.predict import YoMoSegPredictor

predictor = YoMoSegPredictor(
    weights_path='runs/yomoseg_t5/best_miou.pth',
    cfg_path='configs/yomoseg_t5.yaml',
    device='cuda',
    img_size=512,
)

# 读取图像
import cv2
image = cv2.imread('test.jpg')

# 推理
mask, overlay = predictor.predict(image)
# mask:    (H, W) uint8, 每个像素值为 0-5 类别 ID
# overlay: (H, W, 3) BGR, 分割叠加可视化图
```

### 7.6 推理参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--weights` | — | **必填** 模型权重 |
| `--cfg` | `configs/yomoseg_t5.yaml` | 模型配置 |
| `--source` | `0`（默认摄像头） | 输入源（路径/索引） |
| `--img-size` | 512 | 输入尺寸 |
| `--device` | `cuda` | 推理设备 |
| `--output` | `output` | 输出目录 |
| `--show` | False | 弹窗显示 |
| `--save` | False | 保存结果 |
| `--fps` | False | 显示 FPS |

---

## 8. 模型导出与部署

### 8.1 导出 ONNX

```bash
# 导出 ONNX 模型
python tools/export.py \
    --weights runs/yomoseg_t5/best_miou.pth \
    --cfg configs/yomoseg_t5.yaml \
    --format onnx

# 导出 + 测试（用 onnxruntime 验证）
python tools/export.py \
    --weights runs/yomoseg_t5/best_miou.pth \
    --cfg configs/yomoseg_t5.yaml \
    --format onnx --test
```

输出：`runs/yomoseg_t5/best_miou.onnx`

ONNX 模型规格：

| 属性 | 值 |
|------|-----|
| Input | `[B, 3, 512, 512]` float32 |
| Output | `[B, 6, 512, 512]` float32 |
| Dynamic batch | 是 |
| Opset | 17 |

### 8.2 ONNX 基准测试

```
ONNX test passed!
  Output shape: (1, 6, 512, 512)
  Avg inference time: 12.34 ms
  FPS: 81.0
```

### 8.3 导出 TensorRT（Jetson 部署）

#### 方式一：脚本自动导出

```bash
# 需要 trtexec 在 PATH 中
python tools/export.py \
    --weights runs/yomoseg_t5/best_miou.pth \
    --cfg configs/yomoseg_t5.yaml \
    --format tensorrt \
    --fp16
```

#### 方式二：手动转换（推荐，更可控）

```bash
# 先导出 ONNX
python tools/export.py \
    --weights runs/yomoseg_t5/best_miou.pth \
    --cfg configs/yomoseg_t5.yaml \
    --format onnx

# 在 Jetson 上转 TensorRT
trtexec --onnx=runs/yomoseg_t5/best_miou.onnx \
        --saveEngine=runs/yomoseg_t5/best_miou_fp16.engine \
        --fp16 \
        --workspace=8589934592 \
        --minShapes=input:1x3x512x512 \
        --optShapes=input:4x3x512x512 \
        --maxShapes=input:8x3x512x512
```

> `--workspace` 单位是字节，`8589934592` = 8GB。

### 8.4 TensorRT 推理（Python）

```python
import tensorrt as trt
import torch
import numpy as np

def trt_inference(engine_path, input_tensor):
    """TensorRT 推理示例。"""
    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, 'rb') as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())

    with engine.create_execution_context() as context:
        # 分配内存
        input_np = input_tensor.cpu().numpy()
        output_np = np.empty((1, 6, 512, 512), dtype=np.float32)

        # 设置 binding
        context.set_binding_shape(0, input_np.shape)
        d_input = trt.cuda.mem_alloc(input_np.nbytes)
        d_output = trt.cuda.mem_alloc(output_np.nbytes)

        # 执行推理
        trt.cuda.memcpy_htod(d_input, input_np)
        context.execute_v2([int(d_input), int(d_output)])
        trt.cuda.memcpy_dtoh(output_np, d_output)

    return torch.from_numpy(output_np)
```

### 8.5 ONNX Runtime 推理

```python
import onnxruntime as ort
import numpy as np
import cv2

# 创建 session
session = ort.InferenceSession(
    'runs/yomoseg_t5/best_miou.onnx',
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
)

# 预处理
img = cv2.imread('test.jpg')
img = cv2.resize(img, (512, 512))
img = img.astype(np.float32) / 255.0
img = (img - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
img = img.transpose(2, 0, 1)[np.newaxis, ...]

# 推理
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name
output = session.run([output_name], {input_name: img})[0]

# 后处理
pred = output[0].argmax(0).astype(np.uint8)
```

---

## 9. 完整工作流

### 9.1 训练流程

```bash
# Step 1: 环境准备
cd d:/REAL/CS/Semantic_Segmantation/dsv4_test
pip install -r requirements.txt  # 如有

# Step 2: 下载预训练权重
mkdir -p MobileSAM/weights
wget -P MobileSAM/weights/ https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt

# Step 3: 训练（4卡DDP推荐）
cd yomoseg
torchrun --nproc_per_node=4 tools/train.py \
    --cfg configs/yomoseg_t5.yaml \
    --data-root d:/REAL/CS/Semantic_Segmantation/data/unified_offroad \
    --pretrained ../MobileSAM/weights/mobile_sam.pt \
    --batch-size 16 \
    --epochs 200 \
    --output runs/yomoseg_t5

# Step 4: 验证
python tools/validate.py \
    --weights runs/yomoseg_t5/best_miou.pth \
    --data-root d:/REAL/CS/Semantic_Segmantation/data/unified_offroad \
    --cfg configs/yomoseg_t5.yaml \
    --split test

# Step 5: 导出 ONNX
python tools/export.py \
    --weights runs/yomoseg_t5/best_miou.pth \
    --cfg configs/yomoseg_t5.yaml \
    --format onnx --test
```

### 9.2 Jetson 部署流程

```bash
# 在 PC 上完成训练和 ONNX 导出
# 将 ONNX 文件传到 Jetson
scp runs/yomoseg_t5/best_miou.onnx jetson@192.168.1.100:/home/jetson/

# 在 Jetson 上转 TensorRT
ssh jetson@192.168.1.100
trtexec --onnx=best_miou.onnx --saveEngine=best_miou.engine --fp16

# 摄像头实时推理
python tools/predict.py \
    --weights best_miou.engine \
    --cfg configs/yomoseg_t5.yaml \
    --source 0 \
    --show --fps
```

### 9.3 工作流决策树

```
开始
 ├─ 有 GPU 且追求精度 → 多卡 DDP 训练 T21
 ├─ 有 GPU 且需要实时 → 单卡/多卡训练 T5
 ├─ 无 GPU → 使用预训练权重做 ONNX 推理
 └─ Jetson 部署 → 训练 T5 → ONNX → TensorRT FP16
```

---

## 10. 常见问题

### Q1: CUDA out of memory

降低 batch-size 或使用更小的模型变体：

```bash
# T5 + 小 batch
python tools/train.py --cfg configs/yomoseg_t5.yaml --batch-size 8 ...
```

### Q2: 数据集路径找不到

确认数据路径，使用绝对路径：

```bash
python tools/train.py --data-root d:/REAL/CS/Semantic_Segmantation/data/unified_offroad
```

### Q3: DDP 训练报错

确保 torchrun 正确使用：

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3  # 指定 GPU
torchrun --nproc_per_node=4 tools/train.py ...
```

### Q4: ONNX 导出失败

- 升级 ONNX opset：代码默认 opset=17
- 确保模型在 eval 模式
- 检查是否有不支持的算子（如 `torch.jit.trace` 不支持的 control flow）

### Q5: TensorRT 转换报错

- 确保 ONNX 模型正确导出（先用 `--test` 验证）
- 减少 workspace 大小
- 尝试不使用 `--fp16`
- 确保 TensorRT 版本与 ONNX opset 兼容

### Q6: 内存不足（大数据集）

减小 `--num-workers`：

```bash
python tools/train.py --num-workers 4 ...
```

### Q7: 训练 loss 不下降

- 检查是否加载了 pretrained backbone
- 检查数据增强是否过于激进
- 尝试增大 lr 或调整 loss 权重
- 使用 `--resume` 继续训练更多 epoch

---

## 附录

### A. 目录结构

```
dsv4_test/
├── yomoseg/
│   ├── configs/
│   │   ├── yomoseg_t5.yaml     # T5 配置
│   │   ├── yomoseg_t11.yaml    # T11 配置
│   │   ├── yomoseg_t21.yaml    # T21 配置
│   │   └── unified_offroad.yaml # 数据集配置
│   ├── data/
│   │   ├── __init__.py
│   │   ├── class_mapping.py    # 类别定义和颜色映射
│   │   ├── dataset.py          # 数据集加载
│   │   └── transforms.py       # 数据增强
│   ├── models/
│   │   ├── __init__.py
│   │   ├── backbone.py         # TinyViT 主干
│   │   ├── neck.py             # LightFPN 颈
│   │   ├── decoder.py          # 轻量分割解码器
│   │   └── yomoseg.py          # 模型组装
│   ├── tools/
│   │   ├── train.py            # 训练脚本
│   │   ├── validate.py         # 验证脚本
│   │   ├── predict.py          # 推理预测
│   │   ├── export.py           # ONNX/TensorRT 导出
│   │   └── loss.py             # 损失函数 + EMA
│   ├── weights/                # 存放训练好的权重
│   └── runs/                   # 训练输出
├── MobileSAM/
│   └── weights/
│       └── mobile_sam.pt       # MobileSAM 预训练权重
└── ultralytics/
```

### B. 关键文件引用

| 文件 | 作用 |
|------|------|
| `tools/train.py` | 训练入口，支持单卡/DDP |
| `tools/validate.py` | 验证入口，输出 mIoU/混淆矩阵/可视化 |
| `tools/predict.py` | 推理入口，支持图像/视频/摄像头 |
| `tools/export.py` | 导出 ONNX/TensorRT |
| `tools/loss.py` | CompositeLoss + EMA |
| `models/yomoseg.py` | 模型组装和 builder |
| `models/backbone.py` | TinyViT 主干（改编自 MobileSAM） |
| `models/neck.py` | LightFPN 特征金字塔 |
| `models/decoder.py` | SAM 启发式解码器 |
| `data/dataset.py` | UnifiedOffroadDataset |
| `data/transforms.py` | 数据增强流水线 |

### C. 相关资源

- [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) — 轻量级 SAM
- [TinyViT](https://github.com/microsoft/Cream/tree/main/TinyViT) — 微小视觉 Transformer
- [TensorRT](https://developer.nvidia.com/tensorrt) — NVIDIA 推理优化
- [ONNX Runtime](https://onnxruntime.ai/) — 跨平台推理引擎
