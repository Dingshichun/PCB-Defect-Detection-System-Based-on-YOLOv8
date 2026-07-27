# YOLOv8 PCB 缺陷检测系统 — 实现计划

## 项目背景

本项目旨在构建一套基于 YOLOv8 的 PCB 缺陷检测系统。数据集已下载至 `data/raw/PCB_Defect_YOLO/`，包含 5 个子数据集（DeepPCB、DsPCBSD+、HRIPCB、TDD-PCB、merged）。预训练权重 `yolov8n.pt` 和 `yolov8s.pt` 存放在 `weights/` 目录。conda 环境 `pytorch_gpu` 已配置完毕（PyTorch 2.11 + CUDA 13.0 + Ultralytics 8.4.37）。GPU：RTX 4070 SUPER（12GB 显存）。项目目前尚无代码。

## 数据集选择

**主数据集：`merged`** — 10,116 张图像（训练 6,372 / 验证 1,511 / 测试 2,233），6 个统一缺陷类别，由 4 个来源数据集组合而成。

| 优势 | 说明 |
|---|---|
| 多样性 | 4 个不同 PCB 来源（分辨率、缺陷类型、成像条件各异） |
| 泛化能力 | 多源训练 → 对未见过的 PCB 泛化能力更强 |
| 数据量 | 6,372 张训练图像，适合 YOLOv8 微调 |
| 标准化 | 6 类缺陷分类已统一（open、short、mouse_bite、spur、spurious_copper、missing_hole） |

**潜在问题**：merged 数据集中 45.6% 的图像仅 226×226（来自 DsPCBSD+），缩放到 640 时会产生模糊。应对策略：同时在 TDD-PCB（统一 600×600，5,120 训练图像）上训练以作对比，并增加 1280×1280 高分辨率实验。

## 5 个数据集概览

| 数据集 | 总量 | 训练/验证/测试 | 类别数 | 图像特点 |
|---|---|---|---|---|
| DeepPCB | 1,500 | 808/192/500 | 6 | 640×640 灰度图，类别均衡 |
| DsPCBSD+ | 10,259 | 6,575/1,633/2,051 | 9 | 226×226 RGB，类别不均衡 |
| HRIPCB | 1,386 | 978/204/204 | 6 | ~3034×1586 RGB，高分辨率，类别均衡 |
| TDD-PCB | 10,668 | 5,120/3,414/2,134 | 6 | 600×600 RGB，类别均衡，最大单源数据集 |
| **merged** | **10,116** | **6,372/1,511/2,233** | **6** | 混合分辨率，4 源组合，6 类统一分类 |

merged 训练集来源构成：DsPCBSD+（2,903）+ TDD-PCB（1,683）+ HRIPCB（978）+ DeepPCB（808）。

## 项目结构

```
src/
├── __init__.py
├── utils/
│   ├── __init__.py
│   ├── config.py          # 配置文件加载、验证、默认值合并
│   └── logger.py          # 统一日志（文件 + 控制台）
├── data/
│   ├── __init__.py
│   ├── analyze.py         # 类别分布、图像尺寸统计、来源分解、标注框尺寸分析
│   └── validate.py        # 标签格式验证、损坏图像检查
├── train/
│   ├── __init__.py
│   └── train.py           # 统一训练入口（argparse 命令行，配置文件驱动）
├── evaluate/
│   ├── __init__.py
│   ├── evaluate.py        # mAP、精确率、召回率、各类别指标
│   ├── confusion.py       # 归一化混淆矩阵
│   └── error_analysis.py  # 按来源、类别、缺陷尺寸进行误检/漏检分析
├── inference/
│   ├── __init__.py
│   ├── predict.py         # 单张 + 批量推理，绘制检测框
│   └── demo.py            # 摄像头/视频实时演示
└── visualize/
    ├── __init__.py
    ├── plot_training.py   # 从 results.csv 绘制训练曲线
    ├── draw_boxes.py      # 检测框绘制工具（按类别颜色编码）
    └── report.py          # 综合 HTML 报告生成器

configs/
├── merged_640.yaml        # 主实验：merged 数据集，640×640，YOLOv8n/v8s
├── merged_1280.yaml       # 高分辨率实验：merged 数据集，1280×1280
└── tddpcb_640.yaml        # 对比实验：TDD-PCB 数据集，640×640

data/processed/
├── merged/ -> ../raw/PCB_Defect_YOLO/merged/    (符号链接)
└── tddpcb/ -> ../raw/PCB_Defect_YOLO/TDD-PCB/   (符号链接)

notebooks/
├── 01_dataset_exploration.ipynb  # 交互式数据集探索
├── 02_training_analysis.ipynb    # 训练结果对比分析
└── 03_inference_demo.ipynb       # 交互式推理演示

scripts/
├── train_all.sh       # 依次训练全部模型
└── evaluate_all.sh    # 评估全部模型并生成报告

outputs/
├── models/            # 导出的 ONNX/TensorRT/OpenVINO 模型
├── reports/           # CSV/HTML 报告
└── visualizations/    # 预测图像、图表
```

## 实现步骤

### 第 1 步：项目脚手架 ✅
- 创建所有目录和 `__init__.py` 文件
- 在 `data/processed/` 创建符号链接
- 编写 `requirements.txt`

### 第 2 步：工具模块 ✅
- `src/utils/config.py` — YAML 配置文件加载器，包含必填字段验证和 Ultralytics 默认值合并
- `src/utils/logger.py` — 带时间戳的文件 + 控制台双输出日志

### 第 3 步：数据集分析与验证 ✅
- `src/data/analyze.py` — 输出类别分布、图像分辨率直方图、标注框尺寸分布、按来源统计
- `src/data/validate.py` — 验证所有图像有对应标签、标签格式合法、类别索引不越界、图像无损坏
- 验证结果：全部 10,116 张图像通过，0 个问题

### 第 4 步：训练配置文件 ✅
- `configs/merged_640.yaml` — imgsz=640，nano 模型 batch=64，small 模型 batch=32，100 轮，AMP 混合精度
- `configs/merged_1280.yaml` — imgsz=1280，batch=16，100 轮
- `configs/tddpcb_640.yaml` — imgsz=640，batch=64/32，100 轮

关键超参数：cos_lr 余弦学习率衰减、close_mosaic=10（最后 10 轮关闭 mosaic 增强）、patience=20 早停、scale=0.5 多尺度训练

### 第 5 步：训练脚本 ✅
- `src/train/train.py` — 命令行用法：`python -m src.train.train --config configs/merged_640.yaml --model yolov8n`
- 支持 `--batch`、`--epochs`、`--imgsz`、`--name`、`--resume` 等命令行覆盖
- 启动前检查 GPU 显存，估算是否够用

### 第 6 步：运行训练实验（共 5 组）

| # | 模型 | 数据集 | 图像尺寸 | 批次大小 | 预计时间 |
|---|---|---|---|---|---|
| 1 | YOLOv8n | merged | 640 | 64 | ~1h |
| 2 | YOLOv8s | merged | 640 | 32 | ~1.5h |
| 3 | YOLOv8n | TDD-PCB | 640 | 64 | ~1h |
| 4 | YOLOv8s | TDD-PCB | 640 | 32 | ~1.5h |
| 5 | YOLOv8n | merged | 1280 | 16 | ~2.5h |

实验目的：
- 实验 1 vs 3：对比多源混合数据集 vs 单一来源数据集的训练效果
- 实验 1 vs 2：对比 YOLOv8n（3.2M 参数）和 YOLOv8s（11.2M 参数）的精度/速度权衡
- 实验 1 vs 5：对比 640 和 1280 分辨率的影响（高分辨率是否改善高分辨率来源的检测效果）

### 第 7 步：模型评估
- `src/evaluate/evaluate.py` — 运行 `model.val()`，输出 mAP@50、mAP@50-95、精确率、召回率、各类别 AP，生成柱状图
- `src/evaluate/confusion.py` — 生成归一化混淆矩阵，分析类别间混淆情况（如 spur 和 spurious_copper 是否容易混淆）
- `src/evaluate/error_analysis.py` — 按来源、类别、缺陷尺寸分析误检（FP）和漏检（FN），识别 DsPCBSD+ 低分辨率图像是否为错误热点

### 第 8 步：可视化与报告
- `src/visualize/plot_training.py` — 从 `results.csv` 生成 6 面板训练曲线图（训练损失、验证损失、mAP 曲线、精确率/召回率、学习率、最佳轮次摘要）
- `src/visualize/draw_boxes.py` — 检测框绘制工具，10 种颜色对应不同类别，支持置信度阈值过滤
- `src/visualize/report.py` — 生成自包含 HTML 报告（内嵌 base64 图像），包含模型对比表、各类别性能表、训练曲线、混淆矩阵、预测样本

### 第 9 步：推理流水线
- `src/inference/predict.py` — 支持单张图像和批量推理，输出标注图像和 JSON 检测结果
- `src/inference/demo.py` — 实时摄像头/视频推理，显示 FPS，按 `s` 截图保存，按 `q` 退出

### 第 10 步：Jupyter Notebook
- `01_dataset_exploration.ipynb` — 交互式数据探索，展示样本图像及标注框
- `02_training_analysis.ipynb` — 加载多个实验结果，对比 mAP 曲线和最佳指标
- `03_inference_demo.ipynb` — 选择图像 → 运行检测 → 可视化结果

### 第 11 步：模型导出
- 将验证集 mAP@50-95 最高的检查点导出为 ONNX、TensorRT（FP16）、OpenVINO 格式
- 保存至 `outputs/models/`

### 第 12 步：最终报告
- 生成综合 HTML 报告，汇总全部实验结果
- 对比 merged vs TDD-PCB 训练效果，分析多源混合训练的收益
- 分析分辨率不一致对检测精度的影响
- 给出部署建议（推荐模型、推荐分辨率）

## 验证计划

1. `python -m src.data.validate` — 确认 0 个损坏标签、0 个缺失文件 ✅
2. `python -m src.data.analyze` — 确认统计数据与预期数据集组成一致 ✅
3. 训练 YOLOv8n@merged_640 — 确认无 GPU 内存溢出，损失下降，mAP 上升（进行中）
4. `python -m src.evaluate.evaluate --weights runs/train/.../best.pt` — 验证 mAP@50 > 0.5
5. `python -m src.inference.predict --source ...` — 目视验证检测框正确
6. `python -m src.visualize.report` — 确认 HTML 报告可在浏览器中正常打开

## 注意事项

- 所有训练均使用 **COCO 预训练权重**（迁移学习）
- 默认开启 **AMP（FP16 混合精度）** 以减少显存占用并加速训练
- **早停机制**（patience=20）防止过拟合
- YOLOv8 内置的 `scale=0.5` 增强已提供多尺度训练能力
- `close_mosaic=10` 在最后 10 轮关闭 mosaic 数据增强，稳定收敛
- 12GB 显存足够支持上述所有批次大小配置，VRAM 预估利用率约 60-75%
