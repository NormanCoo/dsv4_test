# YoMoSeg — YoLo-MobileSAM Hybrid for Off-Road Semantic Segmentation

实时越野地形语义分割模型，基于 MobileSAM TinyViT 主干 + LightFPN + SAM 启发式解码器。

## 快速链接

- **[GUIDE.md](GUIDE.md)** — 完整操作流程指南（训练/验证/部署）
- **[CHANGELOG.md](CHANGELOG.md)** — 代码修改汇总

## 文件结构

```
yomoseg/
├── GUIDE.md          # 操作流程指南 ← 从这里开始
├── CHANGELOG.md      # 修改汇总
├── configs/          # 模型配置文件
├── data/             # 数据集加载和增强
├── models/           # 模型定义（backbone/neck/decoder）
├── tools/            # 训练/验证/预测/导出脚本
└── weights/          # 训练好的权重
```

## 一句话启动

```bash
# 训练（先下载 MobileSAM 预训练权重到 ../MobileSAM/weights/）
cd yomoseg
python tools/train.py --cfg configs/yomoseg_t5.yaml --data-root d:/REAL/CS/Semantic_Segmantation/data/unified_offroad --pretrained ../MobileSAM/weights/mobile_sam.pt
```

详细操作见 [GUIDE.md](GUIDE.md)。
