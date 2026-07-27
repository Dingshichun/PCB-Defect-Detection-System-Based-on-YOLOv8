"""
Jetson 设备上的 PCB 缺陷检测推理部署。

脱离 Ultralytics 依赖，直接使用 TensorRT + PyCUDA 实现预处理/推理/后处理全流程，
配合手工 NMS 实现最高推理帧率。

用法:
    python run_jetson_tensorrt.py
    python run_jetson_tensorrt.py --engine outputs/models/merged_yolov8n_1280.engine --imgsz 640
"""

import argparse
import time

import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda 
import pycuda.autoinit

# PCB 缺陷类别 (与训练配置一致)
CLASS_NAMES = {
    0: "open",
    1: "short",
    2: "mouse_bite",
    3: "spur",
    4: "spurious_copper",
    5: "missing_hole",
}

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


class TRT_YOLO_Det:
    """纯 TensorRT YOLOv8 检测推理器 (无 Ultralytics 依赖)."""

    def __init__(self, engine_path, input_shape=(640, 640)):
        print(f"加载 TensorRT Engine: {engine_path}")
        with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.input_shape = input_shape

        self.inputs = []
        self.outputs = []
        self.bindings = []
        self.stream = cuda.Stream()

        # 为每个绑定分配主机和设备内存
        for binding in self.engine:
            shape = tuple(self.engine.get_binding_shape(binding))
            size = trt.volume(self.engine.get_binding_shape(binding)) * \
                   self.engine.max_batch_size
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))

            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            self.bindings.append(int(device_mem))

            if self.engine.binding_is_input(binding):
                self.inputs.append({"host": host_mem, "device": device_mem, "shape": shape})
            else:
                self.outputs.append({"host": host_mem, "device": device_mem, "shape": shape})

    def infer(self, img_bgr):
        # 1. 预处理: resize → RGB → CHW → normalize → blob
        img_resized = cv2.resize(img_bgr, self.input_shape)
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_chw = np.transpose(img_rgb, (2, 0, 1)).astype(np.float32) / 255.0
        # 扩展维度以匹配批次大小
        img_blob = np.expand_dims(img_chw, axis=0)

        # 将输入数据复制到页锁定内存，img_blob.ravel()将多维数组展平为一维数组
        np.copyto(self.inputs[0]["host"], img_blob.ravel())

        # 2. CPU → GPU
        cuda.memcpy_htod_async(self.inputs[0]["device"], self.inputs[0]["host"], self.stream)

        # 3. 异步推理
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)

        # 4. GPU → CPU
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out["host"], out["device"], self.stream)
        self.stream.synchronize()

        return [out["host"].reshape(out["shape"]) for out in self.outputs]


def postprocess(raw_outputs, orig_shape, input_shape, conf_thresh=0.4, iou_thresh=0.5):
    """YOLOv8 检测头后处理: 解码 + 坐标还原 + NMS.

    YOLOv8 检测输出形状: (1, 4 + num_classes, num_anchors)

    Returns:
        list of (x, y, w, h, score, class_id) ready for drawing.
    """
    det_output = raw_outputs[0] if raw_outputs[0].ndim == 3 else raw_outputs[1]
    output0 = det_output[0]

    if output0.shape[0] < output0.shape[1]:
        output0 = output0.T

    num_classes = output0.shape[1] - 4

    bboxes = output0[:, 0:4]
    class_scores = output0[:, 4:4 + num_classes]

    max_scores = np.max(class_scores, axis=1)
    class_ids = np.argmax(class_scores, axis=1)

    valid = np.where(max_scores > conf_thresh)[0]
    filtered_boxes = bboxes[valid]
    filtered_scores = max_scores[valid]
    filtered_class_ids = class_ids[valid]

    # 坐标还原到原图
    h_orig, w_orig = orig_shape[:2]
    x_scale = w_orig / input_shape[0]
    y_scale = h_orig / input_shape[1]

    cv2_boxes = []
    for box in filtered_boxes:
        xc, yc, w_box, h_box = box
        xc = float(xc.item() * x_scale)
        w_box = float(w_box.item() * x_scale)
        yc = float(yc.item() * y_scale)
        h_box = float(h_box.item() * y_scale)
        cv2_boxes.append([int(xc - w_box / 2), int(yc - h_box / 2),
                          int(w_box), int(h_box)])

    nms_indices = cv2.dnn.NMSBoxes(cv2_boxes, filtered_scores.tolist(),
                                   conf_thresh, iou_thresh)

    detections = []
    if len(nms_indices) > 0:
        for i in nms_indices.flatten():
            idx = int(i)
            x, y, w, h = cv2_boxes[idx]
            detections.append((x, y, w, h, float(filtered_scores[idx]),
                               int(filtered_class_ids[idx])))

    return detections


def create_camera(camera_source):
    """根据来源创建摄像头 capture 对象.

    支持:
      - 整数 (0, 1, ...): USB/V4L2 摄像头
      - "csi": Jetson CSI 排线摄像头 (GStreamer)
      - 字符串路径: 视频文件
    """
    if camera_source == "csi":
        gst_pipeline = (
            "nvarguscamerasrc ! "
            "video/x-raw(memory:NVMM), width=1280, height=720, format=(string)NV12, framerate=30/1 ! "
            "nvvidconv flip-method=0 ! "
            "video/x-raw, width=640, height=640, format=(string)BGRx ! "
            "videoconvert ! "
            "video/x-raw, format=(string)BGR ! appsink"
        )
        cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
    elif isinstance(camera_source, int) or (isinstance(camera_source, str) and camera_source.isdigit()):
        cam_id = int(camera_source)
        cap = cv2.VideoCapture(cam_id, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 640)
    else:
        cap = cv2.VideoCapture(camera_source)
    return cap


def main():
    parser = argparse.ArgumentParser(description="Jetson TensorRT PCB 缺陷检测")
    parser.add_argument("--engine", default="outputs/models/merged_yolov8n_1280.engine",
                        help="TensorRT Engine 文件路径")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="推理输入尺寸 (须与导出时一致)")
    parser.add_argument("--conf", type=float, default=0.4,
                        help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.5,
                        help="NMS IoU 阈值")
    parser.add_argument("--source", default="0",
                        help="输入源: 0/USB摄像头ID, 'csi'(CSI排线摄像头), 或视频文件路径")
    args = parser.parse_args()

    imgsz = (args.imgsz, args.imgsz)
    trt_model = TRT_YOLO_Det(args.engine, input_shape=imgsz)
    print("模型加载完毕，开始推理...")

    source = int(args.source) if args.source.isdigit() else args.source
    cap = create_camera(source)

    if not cap.isOpened():
        print(f"错误：无法打开输入源 '{source}'")
        return

    print("按 'q' 键退出")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t1 = time.time()

        detections = postprocess(trt_model.infer(frame), frame.shape,
                                 imgsz, args.conf, args.iou)

        for x, y, w_b, h_b, score, cls_id in detections:
            cls_name = CLASS_NAMES.get(cls_id, "unknown")

            # 不同类别使用不同颜色
            color_map = {
                "open": (0, 255, 0),
                "short": (0, 0, 255),
                "mouse_bite": (255, 0, 0),
                "spur": (0, 255, 255),
                "spurious_copper": (255, 0, 255),
                "missing_hole": (255, 255, 0),
            }
            color = color_map.get(cls_name, (0, 255, 0))

            cv2.rectangle(frame, (x, y), (x + w_b, y + h_b), color, 2)
            label = f"{cls_name}: {score:.2f}"
            cv2.putText(frame, label, (x, max(10, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        t2 = time.time()
        fps = 1.0 / (t2 - t1)

        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3, cv2.LINE_AA)
        cv2.imshow("PCB Defect Detection — TensorRT", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
