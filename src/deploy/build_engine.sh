#!/bin/bash
# 使用 trtexec 将 ONNX 模型编译为 TensorRT Engine
# 适用于 Jetson 系列设备 (Nano/TX2/Xavier/Orin)
#
# 用法:
#   bash build_engine.sh                          # 使用默认路径
#   ONNX=my_model.onnx ENGINE=my_model.engine bash build_engine.sh  # 自定义路径

ONNX="${ONNX:-outputs/models/merged_yolov8n_1280.onnx}"
ENGINE="${ENGINE:-outputs/models/merged_yolov8n_1280.engine}"

echo "============================================"
echo " PCB Defect Detection — TensorRT Engine 编译"
echo "============================================"
echo "  ONNX  : ${ONNX}"
echo "  Engine: ${ENGINE}"
echo "  此过程可能需要 10-20 分钟，请耐心等待..."
echo "============================================"

/usr/src/tensorrt/bin/trtexec \
    --onnx="${ONNX}" \
    --saveEngine="${ENGINE}" \
    --fp16 \
    --workspace=2048 

echo ""
echo "引擎编译完成: ${ENGINE}"
