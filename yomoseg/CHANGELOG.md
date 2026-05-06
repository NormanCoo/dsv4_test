# YoMoSeg 修改记录

## 项目概述

YoMoSeg（YOLO-MobileSAM Hybrid）是在 EdgeMambaSeg 基础上重构的越野地形语义分割模型。核心思路：**用 MobileSAM 的 TinyViT 主干替换 Mamba 架构，实现 Jetson 实时推理**。

---

## 修改汇总

### 1. 模型架构

#### 1.1 主干网络 — `models/backbone.py`

| 修改 | 说明 |
|------|------|
| **重写 Attention 类** | 完全匹配原始 MobileSAM TinyViT 的 Attention：内部 LayerNorm、`attention_biases` + `attention_bias_idxs` 位置编码、QKV split 使用 `key_dim`/`attn_ratio` |
| **新增 Mlp 类** | 带内部 LayerNorm 的 MLP，匹配 MobileSAM 原始实现 |
| **重写 TinyViTBlock** | 去除外部 norm1（由 Attention 内部处理）、使用新 Mlp、window partition 逻辑（无 attention mask） |
| **forward_features 返回多尺度特征** | 返回 `stage1`~`stage4` 及 `neck` 中间特征给 neck/decoder 使用 |
| **动态分辨率支持** | 去除硬编码的 64×64，根据输入自适应计算各 stage 空间分辨率 |
| **pretrained 权重加载** | `load_pretrained()` 方法处理 MobileSAM checkpoint key 映射（去除 `image_encoder.` 前缀、跳过分类头/原始 neck） |
| **去除分类头** | 替换为轻量 neck（1×1 conv → LayerNorm → 3×3 conv → LayerNorm） |

验证结果：
- 423/423 backbone 权重完全匹配
- 前向输出 shape 正确 `[2, 6, 512, 512]`
- 总参数量 8.08M（T5）

#### 1.2 特征颈 — `models/neck.py` 【新增】

| 模块 | 说明 |
|------|------|
| **LightFPN** | 类 PAN-FPN 轻量特征金字塔，从 YOLOv8 PAN-FPN 简化而来 |
| **C2f 模块** | CSP 启发式特征融合块（YOLO 风格） |
| **DWConv** | 深度可分离卷积，减少参数量 |
| **Top-down + Bottom-up 路径** | 标准 FPN 结构：C4→P5→P4（top-down），P4→P3（bottom-up） |

输入：`stage3=[B, 160, H/16, W/16]` + `stage4=[B, 320, H/16, W/16]`
输出：`P3=[B,128,H/16,W/16]`, `P4=[B,128,H/16,W/16]`, `P5=[B,256,H/32,W/32]`

#### 1.3 解码器 — `models/decoder.py` 【新增】

| 模块 | 说明 |
|------|------|
| **FeatureFusionModule** | 多尺度特征融合 + SE 通道注意力 |
| **SimpleUpsampleBlock** | ConvTranspose2d 上采样 + Conv 精炼 + skip connection |
| **LightDecoder** | SAM 启发式渐进上采样，自适应计算上采样步数 |
| **Aux Head** | 辅助分割头（训练时提供中层监督） |

解码路径：`16×16 → 32×32 → 64×64 → 128×128 → 256×256 → 512×512`

#### 1.4 模型组装 — `models/yomoseg.py` 【新增】

| 功能 | 说明 |
|------|------|
| **YoMoSeg 类** | 组装 backbone + neck + decoder |
| **build_yomoseg** | 从 YAML 配置构建模型 |
| **get_params_groups** | 分组学习率：backbone 0.1×，neck/decoder 1.0× |
| **导出支持** | `export_onnx()` 用于 torch.jit.trace |

---

### 2. 损失函数与训练工具 — `tools/loss.py` 【新增】

| 模块 | 说明 |
|------|------|
| **WeightedCE** | 加权交叉熵损失，支持 ignore_index=255 |
| **DiceLoss** | 多分类 Dice 损失，平滑系数 1e-5 |
| **CompositeLoss** | 复合损失：CE + Dice + Aux，可配置各分量权重 |
| **EMA** | 指数移动平均（decay=0.999），含 apply_shadow/restore |

---

### 3. 数据模块

#### 3.1 数据集 — `data/dataset.py` 【新增】

| 功能 | 说明 |
|------|------|
| **UnifiedOffroadDataset** | 统一的越野地形数据集加载器 |
| **多 split 支持** | 从 `splits/{train,val,test}.txt` 读取文件列表 |
| **自动 fallback** | split 文件不存在时自动扫描 images 目录 |
| **WeightedRandomSampler** | 可选类别均衡采样（从 class_weights.npy 加载权重） |
| **create_dataloader** | 工厂函数，支持 DDP DistributedSampler |

#### 3.2 类别映射 — `data/class_mapping.py` 【新增】

| 功能 | 说明 |
|------|------|
| **OTTD-6 定义** | 6 类地形 + ignore 255 |
| **色彩映射** | ID2RGB / ID2BGR / FULL_PALETTE |
| **colorize_mask** | 类别 ID 掩码 → RGB 可视化图像 |
| **encode_labels** | 类别 ID 重映射工具 |

#### 3.3 数据增强 — `data/transforms.py` 【新增】

| 增强 | 说明 |
|------|------|
| RandomResizedCrop | 随机缩放裁剪 (0.5×~2.0×) |
| RandomHorizontalFlip | 随机水平翻转 (p=0.5) |
| ColorJitter | 亮度/对比度/饱和度调整 |
| ImageNet 归一化 | mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225) |

---

### 4. 训练脚本 — `tools/train.py` 【新增】

| 特性 | 说明 |
|------|------|
| **DDP 支持** | `torchrun --nproc_per_node=N` 多卡训练 |
| **PolyLR** | 多项式学习率衰减 (power=0.9) + 线性 warmup (5 epoch) |
| **AMP** | 自动混合精度（GradScaler） |
| **梯度裁剪** | max_norm=1.0 |
| **EMA** | 验证时使用 EMA shadow weights |
| **自动 checkpoint** | best_miou / latest / epoch_N 三级保存 |
| **断点续训** | 从 checkpoint 恢复全部状态（model/optimizer/ema/scaler） |
| **TensorBoard** | loss/mIoU/每类 IoU 曲线记录 |

---

### 5. 验证脚本 — `tools/validate.py` 【新增】

| 特性 | 说明 |
|------|------|
| **mIoU** | 平均交并比 |
| **每类 IoU** | 逐类别详细 IoU |
| **Pixel Accuracy** | 像素准确率 |
| **Confusion Matrix** | 完整混淆矩阵 |
| **可视化输出** | 4 联拼接图（原图/GT/预测/叠加），支持 `--viz-dir` |

---

### 6. 推理脚本 — `tools/predict.py` 【新增】

| 特性 | 说明 |
|------|------|
| **多源输入** | 单图 / 图片目录 / 视频 / 摄像头 |
| **YoMoSegPredictor 类** | 可复用的推理封装，支持 Python API 调用 |
| **彩色叠加** | 半透明分割叠加可视化 |
| **FPS 显示** | 实时帧率显示（`--fps`） |

---

### 7. 导出脚本 — `tools/export.py` 【新增】

| 特性 | 说明 |
|------|------|
| **ONNX 导出** | 动态 batch，opset 17 |
| **ONNX 测试** | 用 onnxruntime-gpu 验证正确性 + 基准测试 |
| **TensorRT 导出** | 调用 trtexec 转换（`--fp16` 支持） |
| **端到端流水线** | ONNX → TensorRT 自动串联 |

---

### 8. 配置文件

| 文件 | 说明 |
|------|------|
| `configs/yomoseg_t5.yaml` | T5 模型配置（主力模型） |
| `configs/yomoseg_t11.yaml` | T11 模型配置 |
| `configs/yomoseg_t21.yaml` | T21 模型配置 |
| `configs/unified_offroad.yaml` | 数据集配置（供参考） |

---

### 9. 验证测试结果

| 测试 | 结果 |
|------|------|
| Backbone 权重匹配 | 423/423 keys matched, 0 missing |
| 前向传播 | `[2, 6, 512, 512]` 输出 shape |
| 参数量 (T5) | 8.08M |
| 过拟合测试（合成数据） | loss 1.79 → 0.002, accuracy 99.94% |
| 过拟合测试（真实 RUGD） | loss 2.64 → 0.32, accuracy 85.9% |
| 完整集成测试 | 模型构建 / DataLoader / 训练步 / 验证步全部通过 |

---

### 10. 数据集构建

| 数据集 | 样本数 | 备注 |
|--------|--------|------|
| RUGD train | 5,209 | 已构建完成 |
| RUGD val | 1,401 | 已构建完成 |
| RUGD test | 833 | 已构建完成 |
| GOOSE | ~10K | 转换器待修复（`_windshield_vis.png` 后缀问题） |
| RELLIS | — | 转换器待修复 |
| OffRoadSynth | — | 转换器待修复 |

---

### 11. 相比 EdgeMambaSeg 的主要变更

| 维度 | EdgeMambaSeg | YoMoSeg |
|------|-------------|---------|
| 主干网络 | Mamba（SSM） | TinyViT（MobileSAM） |
| 特征颈 | Mamba-FPN | LightFPN（PAN-FPN 风格） |
| 解码器 | Mamba 解码器 | SAM 启发式 Conv 解码器 |
| 推理效率 | Jetson 实时受限 | **Jetson 实时友好** |
| TensorRT 导出 | 部分支持 | **完整 ONNX→TensorRT 流水线** |
| 依赖 | Mamba（C 扩展） | **纯 PyTorch，无额外扩展依赖** |
| 预训练 | ImageNet-1K | MobileSAM（SA-1B 预训练） |
