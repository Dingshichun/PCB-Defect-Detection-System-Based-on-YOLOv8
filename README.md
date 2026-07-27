# 基于 YOLOv8 的 PCB 缺陷检测系统

一套完整的深度学习 PCB 缺陷检测流水线，基于 YOLOv8，支持多数据集训练、评估、误差分析、可视化、ONNX 导出及 Jetson 端 TensorRT 部署。

## 功能特性

- **多数据集训练** — 融合 4 个公开 PCB 缺陷数据集（DeepPCB、DsPCBSD+、HRIPCB、TDD-PCB），统一为 6 类缺陷分类体系
- **配置驱动实验** — 基于 YAML 的训练配置，一条命令即可复现实验
- **全面评估** — mAP@50 / mAP@50-95、各类别 AP、归一化混淆矩阵、按来源和类别的 FP/FN 误差分析
- **六面板训练曲线** — 训练损失、验证损失、mAP、精确率/召回率、学习率调度、汇总指标
- **独立 HTML 报告** — 所有指标、图表和检测样例嵌入为单个报告文件
- **ONNX 导出与 Jetson 部署** — 统一导出模块，支持 FP32/FP16、通用/Jetson 兼容 ONNX，一键编译 TensorRT Engine 并运行纯 TensorRT 推理

## 数据集

[融合数据集](https://www.kaggle.com/datasets/hpgiakhang1405/pcb-defect-yolo) 整合了 4 个公开来源的 10,116 张图片，统一为 6 类缺陷：

| 来源 | 训练集 | 验证集 | 测试集 | 分辨率 |
|--------|-------|-----|------|------------|
| DeepPCB | 808 | 192 | 500 | ~640×640 |
| DsPCBSD+ | 2,903 | 715 | 948 | ~226×226 |
| HRIPCB | 978 | 204 | 204 | ~2567×2400 |
| TDD-PCB | 1,683 | 400 | 581 | 600×600 |
| **总计** | **6,372** | **1,511** | **2,233** | — |

### 缺陷类别

| 索引 | 类别 | 说明 |
|-------|-------|-------------|
| 0 | open | 开路 / 断线 |
| 1 | short | 短路 / 桥接 |
| 2 | mouse_bite | 缺口 / 边缘凹陷 |
| 3 | spur | 毛刺 / 铜突 |
| 4 | spurious_copper | 残铜 / 多余铜 |
| 5 | missing_hole | 漏孔 / 过孔缺失 |

## 项目结构

```
├── configs/                    # 训练实验配置
│   ├── merged_640.yaml         # 融合数据集, 640×640
│   ├── merged_1280.yaml        # 融合数据集, 1280×1280
│   └── tddpcb_640.yaml         # TDD-PCB 数据集, 640×640
├── src/
│   ├── data/                   # 数据集分析与校验
│   │   ├── analyze.py          # 类别分布、分辨率统计
│   │   └── validate.py         # 标签格式与图片完整性检查
│   ├── train/
│   │   └── train.py            # 训练入口
│   ├── evaluate/
│   │   ├── evaluate.py         # mAP、精确率、召回率、各类别 AP
│   │   ├── confusion.py        # 混淆矩阵（归一化 + 原始计数）
│   │   └── error_analysis.py   # 按来源和类别的 FP/FN 误差分析
│   ├── inference/
│   │   ├── predict.py          # 单图 + 批量推理
│   │   └── demo.py             # 实时摄像头/视频演示
│   ├── visualize/
│   │   ├── plot_training.py    # 六面板训练曲线
│   │   └── report.py           # 独立 HTML 报告
│   ├── deploy/                 # 模型导出与 Jetson 端 TensorRT 部署
│   │   ├── export_onnx.py      # ONNX 导出 + FP16 量化 + 验证
│   │   ├── build_engine.sh     # trtexec 编译 Engine 脚本
│   │   └── run_jetson_tensorrt.py     # 纯 TensorRT + PyCUDA 推理
│   └── utils/
│       ├── config.py           # YAML 配置加载器
│       └── logger.py           # 统一日志
├── scripts/
│   ├── train_all.sh            # 批量训练全部 5 个实验
│   └── evaluate_all.sh         # 批量评估全部模型
├── outputs/                    # 生成的报告、模型、可视化
├── requirements.txt
└── weights/                    # 预训练 YOLOv8 权重
```

## 安装

### 环境要求

- Python 3.10+
- 支持 CUDA 的 GPU（建议 8GB+ 显存）
- CUDA 12.4+ 与 cuDNN

### 安装步骤

```bash
# 克隆仓库
git clone <repo-url>
cd "PCB Defect Detection System Based on YOLOv8"

# 创建 conda 环境
conda create -n pcb_yolo python=3.10 -y
conda activate pcb_yolo

# 安装 PyTorch（CUDA 版本）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 安装其余依赖
pip install -r requirements.txt

# 下载预训练权重
mkdir -p weights
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt -P weights/
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt -P weights/
```

### 数据准备

将 PCB 缺陷数据集放入 `data/raw/PCB_Defect_YOLO/`，目录结构如下：

```
data/raw/PCB_Defect_YOLO/
├── merged/
│   ├── data.yaml
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
└── TDD-PCB/
    ├── data.yaml
    ├── images/
    └── labels/
```

创建软链接：

```bash
ln -s ../raw/PCB_Defect_YOLO/merged data/processed/merged
ln -s ../raw/PCB_Defect_YOLO/TDD-PCB data/processed/tddpcb
```

## 使用方法

### 训练

```bash
# 单次实验
python -m src.train.train --config configs/merged_640.yaml --model yolov8n

# 批量训练全部 5 个实验
bash scripts/train_all.sh
```

### 评估

```bash
# 完整指标 + 各类别 AP
python -m src.evaluate.evaluate \
  --weights runs/train/merged_yolov8n_1280/weights/best.pt \
  --data data/processed/merged/data.yaml \
  --imgsz 1280

# 按来源和类别的误差分析
python -m src.evaluate.error_analysis \
  --weights runs/train/merged_yolov8n_1280/weights/best.pt \
  --data data/processed/merged/data.yaml \
  --imgsz 1280

# 归一化混淆矩阵
python -m src.evaluate.confusion \
  --weights runs/train/merged_yolov8n_1280/weights/best.pt \
  --data data/processed/merged/data.yaml \
  --imgsz 1280
```

### 推理

```bash
# 测试集批量推理
python -m src.inference.predict \
  --weights runs/train/merged_yolov8n_1280/weights/best.pt \
  --source data/processed/merged/images/test \
  --imgsz 1280

# 摄像头实时检测
python -m src.inference.demo \
  --weights runs/train/merged_yolov8n_1280/weights/best.pt
```

### 模型导出与 Jetson 部署

```bash
# ── 通用导出 (FP32, 开发/服务端) ──
python -m src.deploy.export_onnx \
  --checkpoint runs/train/merged_yolov8n_1280/weights/best.pt \
  --imgsz 1280

# ── Jetson 部署流水线 ──

# 1. 导出 Jetson 兼容 ONNX (FP16 + 低 opset + simplify)
python -m src.deploy.export_onnx \
  --checkpoint runs/train/merged_yolov8n_1280/weights/best.pt \
  --imgsz 640 --half --validate --benchmark

# 2. 将 .onnx 拷贝至 Jetson，编译 TensorRT Engine
ONNX=outputs/models/merged_yolov8n_1280_fp16.onnx \
ENGINE=outputs/models/merged_yolov8n_1280.engine \
bash src/deploy/build_engine.sh

# 3. 在 Jetson 上运行纯 TensorRT 推理
python src/deploy/run_jetson_tensorrt.py \
  --engine outputs/models/merged_yolov8n_1280.engine --imgsz 640

# CSI 排线摄像头 / 视频文件
python src/deploy/run_jetson_tensorrt.py --source csi
python src/deploy/run_jetson_tensorrt.py --source video.mp4

# 对已有 ONNX 做 FP16 后量化 (无需 .pt 检查点)
python -m src.deploy.export_onnx \
  --input outputs/models/merged_yolov8n_1280.onnx --half --validate
```

### 生成报告

```bash
python -m src.visualize.report --metrics outputs/reports --curves outputs/visualizations --output outputs/reports/training_report.html
```

## 实验结果

5 个实验均在 RTX 4070 SUPER (12GB) 上训练，PyTorch 2.11 + CUDA 13.0：

| # | 模型 | 数据集 | 分辨率 | mAP@50 | mAP@50-95 | 精确率 | 召回率 |
|---|-------|---------|-------|--------|-----------|-----------|--------|
| 1 | YOLOv8n | merged | 640 | 0.9286 | 0.5870 | 0.9324 | 0.8815 |
| 2 | YOLOv8s | merged | 640 | 0.9430 | 0.6030 | 0.9404 | 0.8974 |
| 3 | YOLOv8n | TDD-PCB | 640 | 0.9898 | 0.6151 | 0.9775 | 0.9878 |
| 4 | YOLOv8s | TDD-PCB | 640 | 0.9894 | 0.6393 | 0.9824 | 0.9895 |
| **5** | **YOLOv8n** | **merged** | **1280** | **0.9573** | **0.6294** | **0.9399** | **0.9147** |

### 最终模型：YOLOv8n (merged, 1280×1280) — 各类别 AP

| open | short | mouse_bite | spur | spurious_copper | missing_hole |
|------|-------|------------|------|-----------------|-------------|
| 0.9753 | 0.9606 | 0.9386 | 0.9262 | 0.9484 | 0.9945 |

### 关键发现

- **高分辨率带来显著增益** — 同样使用 YOLOv8n 骨干网络，1280×1280 相比 640×640 在融合数据集上 mAP@50 提升 +2.9 个百分点
- **TDD-PCB 近乎饱和** — mAP@50 接近 0.99，因其 600×600 统一分辨率且成像条件一致，泛化参考价值有限
- **融合数据集才是真正的考验** — 多源训练迫使模型处理不同分辨率和成像条件下的缺陷检测
- **DsPCBSD+ 是主要瓶颈** — ~226×226 低分辨率图片贡献了最多的 FN（17.1%）和 FP（11.1%），低分辨率导致大量漏检
- **最难类别**：spur（0.9262）和 mouse_bite（0.9386）— 两者均涉及细微的边缘形变
- **最易类别**：missing_hole（0.9945）— 特征显著、边界清晰的视觉模式

## 硬件与性能

| 指标 | 数值 |
|--------|-------|
| GPU | NVIDIA GeForce RTX 4070 SUPER (12 GB) |
| CUDA | 13.0 |
| PyTorch | 2.11.0 |
| 推理速度 (640) | 1.3 ms/张 (YOLOv8n) |
| 推理速度 (1280) | 4.9 ms/张 (YOLOv8n) |
| ONNX 模型大小 | 12.2 MB |

## 许可证

本项目采用 MIT 许可证 — 详见 [LICENSE](LICENSE)。
