#!/bin/bash
# Train all YOLOv8 model variants sequentially
set -euo pipefail

cd "$(dirname "$0")/.."
source "${CONDA_PREFIX:-/home/ding/miniconda3}/bin/activate" pytorch_gpu 2>/dev/null || true

echo "========================================"
echo "Starting training pipeline"
echo "========================================"

# 1. YOLOv8n on merged 640
echo "[1/5] Training YOLOv8n on merged@640..."
python -m src.train.train --config configs/merged_640.yaml --model yolov8n --batch 64 --name merged_yolov8n_640

# 2. YOLOv8s on merged 640
echo "[2/5] Training YOLOv8s on merged@640..."
python -m src.train.train --config configs/merged_640.yaml --model yolov8s --batch 32 --name merged_yolov8s_640

# 3. YOLOv8n on TDD-PCB 640
echo "[3/5] Training YOLOv8n on TDD-PCB@640..."
python -m src.train.train --config configs/tddpcb_640.yaml --model yolov8n --batch 64 --name tddpcb_yolov8n_640

# 4. YOLOv8s on TDD-PCB 640
echo "[4/5] Training YOLOv8s on TDD-PCB@640..."
python -m src.train.train --config configs/tddpcb_640.yaml --model yolov8s --batch 32 --name tddpcb_yolov8s_640

# 5. YOLOv8n on merged 1280 (high-res experiment)
echo "[5/5] Training YOLOv8n on merged@1280..."
python -m src.train.train --config configs/merged_1280.yaml --model yolov8n --batch 16 --name merged_yolov8n_1280

echo "========================================"
echo "All training complete!"
echo "========================================"
ls -la runs/train/
