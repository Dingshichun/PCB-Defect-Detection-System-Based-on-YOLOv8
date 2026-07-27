"""
YOLOv8 模型导出与 FP16 量化 — 统一入口。

支持两条路径:
  1. 从 .pt 检查点导出 ONNX (可指定 opset/simplify/half，适配 Jetson)
  2. 对已有 ONNX 做 FP16 后量化

用法:
    # Jetson 部署: 从 .pt 导出 FP16 ONNX (低 opset + simplify)
    python -m src.deploy.export_onnx --checkpoint runs/train/.../best.pt --half --imgsz 640

    # 通用导出: FP32，原生 opset
    python -m src.deploy.export_onnx --checkpoint runs/train/.../best.pt --imgsz 1280

    # 后量化: 将已有 FP32 ONNX 转为 FP16
    python -m src.deploy.export_onnx --input outputs/models/xxx.onnx --half

    # 导出 + 验证 + 性能对比
    python -m src.deploy.export_onnx --checkpoint ... --half --validate --benchmark
"""

import argparse
import os
import shutil # 用于文件操作，如移动文件
import sys # 用于访问系统特定参数和函数
import time
from pathlib import Path # 用于处理文件路径

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.logger import setup_logger # 用于设置日志记录器


# ── ONNX export from checkpoint ──────────────────────────────────────────────

def export_from_checkpoint(checkpoint_path, output_path, imgsz=640, opset=12,
                           half=False, simplify=True, logger=None):
    """从 PyTorch 检查点导出 ONNX。

    Returns:
        Path to the exported ONNX model.
    """
    from ultralytics import YOLO

    if logger:
        logger.info(f"加载检查点: {checkpoint_path}")
        logger.info(f"导出 ONNX — imgsz={imgsz}, opset={opset}, half={half}, simplify={simplify}")

    model = YOLO(checkpoint_path, task="detect")
    exported = model.export(format="onnx", imgsz=imgsz, opset=opset,
                            half=half, simplify=simplify)

    if str(exported) != str(output_path):
        # 将导出的 ONNX 移动到指定输出路径
        shutil.move(str(exported), output_path)

    size = os.path.getsize(output_path) / (1024 * 1024)
    if logger:
        logger.info(f"ONNX 已保存: {output_path} ({size:.2f} MB)")

    return Path(output_path)


# ── FP16 post-hoc conversion ─────────────────────────────────────────────────

def convert_onnx_fp16(input_path, output_path, logger=None):
    """将 FP32 ONNX 转换为 FP16 (onnxconverter_common).

    Returns:
        Path to the saved FP16 model.
    """
    import onnx

    try:
        from onnxconverter_common import float16
    except ImportError:
        raise ImportError(
            "onnxconverter-common 未安装，请执行: pip install onnxconverter-common"
        )

    if logger:
        logger.info(f"加载 FP32 模型: {input_path}")

    model = onnx.load(input_path)
    model_fp16 = float16.convert_float_to_float16(model)
    onnx.save(model_fp16, output_path)

    size_in = os.path.getsize(input_path) / (1024 * 1024)
    size_out = os.path.getsize(output_path) / (1024 * 1024)
    if logger:
        logger.info(f"FP16 已保存: {output_path}")
        logger.info(f"大小: {size_in:.2f} MB → {size_out:.2f} MB "
                    f"(减少 {100 * (1 - size_out / size_in):.1f}%)")

    return Path(output_path)


# ── Validation ───────────────────────────────────────────────────────────────

def validate_models(fp32_path, fp16_path, logger=None):
    """对比 ONNX 图初始器（权重）验证 FP16 转换保真度。

    将 FP16 权重转回 FP32 后与原始 FP32 权重逐张量比较。
    绕过 CPU ONNX Runtime 不能加载 FP16 张量的限制。

    Returns:
        dict: cosine_similarity, max_abs_diff, mean_rel_error, compared_tensors, passed
    """
    import onnx
    from onnx import numpy_helper

    if logger:
        logger.info("验证 FP32 → FP16 权重保真度 ...")

    model_fp32 = onnx.load(fp32_path)
    model_fp16 = onnx.load(fp16_path)

    fp32_weights = {}
    for init in model_fp32.graph.initializer:
        fp32_weights[init.name] = numpy_helper.to_array(init).astype(np.float64)

    all_cosine, all_max_diff, all_rel_error = [], [], []
    compared = 0

    for init in model_fp16.graph.initializer:
        name = init.name
        if name not in fp32_weights:
            continue

        a = fp32_weights[name]
        b_raw = numpy_helper.to_array(init)
        if b_raw.dtype not in (np.float16, np.float32, np.float64):
            continue

        b = b_raw.astype(np.float64)
        if a.shape != b.shape or a.size == 0:
            continue

        a_flat, b_flat = a.flatten(), b.flatten()
        cos = np.dot(a_flat, b_flat) / (np.linalg.norm(a_flat) * np.linalg.norm(b_flat) + 1e-12)
        max_diff = float(np.max(np.abs(a_flat - b_flat)))
        rel = np.abs(a_flat - b_flat) / (np.abs(a_flat) + 1e-8)

        all_cosine.append(cos)
        all_max_diff.append(max_diff)
        all_rel_error.append(float(np.mean(rel)))
        compared += 1

    if logger:
        logger.info(f"  比较了 {compared} 个权重张量")
        logger.info(f"  余弦相似度: min={min(all_cosine):.6f}  mean={np.mean(all_cosine):.6f}")
        logger.info(f"  最大绝对偏差: max={max(all_max_diff):.6g}  mean={np.mean(all_max_diff):.6g}")
        logger.info(f"  平均相对误差: max={max(all_rel_error):.6f}")

    passed = all(c > 0.999 for c in all_cosine) and all(d < 1e-2 for d in all_max_diff)
    if logger:
        logger.info(f"验证 {'通过' if passed else '警告: 偏差超过阈值'}")

    return {
        "cosine_similarity": float(np.mean(all_cosine)),
        "max_abs_diff": float(np.max(all_max_diff)),
        "mean_rel_error": float(np.mean(all_rel_error)),
        "compared_tensors": compared,
        "passed": passed,
    }


# ── Benchmark ────────────────────────────────────────────────────────────────

def benchmark_models(fp32_path, fp16_path, num_runs=100, logger=None):
    """对比 FP32/FP16 模型推理速度。

    注意: CPU ONNX Runtime 不支持 FP16 张量执行，仅对 FP32 模型测速，
    FP16 仅报告尺寸缩减。

    Returns:
        dict: fp32_mean_ms, size_fp32_mb, size_fp16_mb
    """
    import onnxruntime as ort

    if logger:
        logger.info(f"性能测试 — FP32 模型 ({num_runs} 轮, CPU):")

    sess = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"])
    input_info = sess.get_inputs()[0]
    input_name = input_info.name
    input_shape = [1 if isinstance(d, str) or d is None else d for d in input_info.shape]
    inp = np.random.randn(*input_shape).astype(np.float32)

    for _ in range(10):
        sess.run(None, {input_name: inp})

    times = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        sess.run(None, {input_name: inp})
        times.append(time.perf_counter() - t0)
    times = np.array(times)

    size_fp32 = os.path.getsize(fp32_path) / (1024 * 1024)
    size_fp16 = os.path.getsize(fp16_path) / (1024 * 1024)

    if logger:
        logger.info(f"  FP32 — mean={1000 * np.mean(times):.2f} ms  "
                    f"median={1000 * np.median(times):.2f} ms  "
                    f"std={1000 * np.std(times):.2f} ms")
        logger.info(f"  大小 — FP32: {size_fp32:.2f} MB  FP16: {size_fp16:.2f} MB  "
                    f"压缩: {100 * (1 - size_fp16 / size_fp32):.1f}%")

    return {"fp32_mean_ms": float(1000 * np.mean(times)),
            "size_fp32_mb": size_fp32, "size_fp16_mb": size_fp16}


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="YOLOv8 ONNX 导出与 FP16 量化 (PCB 缺陷检测)"
    )
    # 输入源 (二选一)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--checkpoint", help="PyTorch 检查点路径 (.pt)")
    src.add_argument("--input", help="已有 FP32 ONNX 路径 (仅做后量化)")

    # 输出
    parser.add_argument("--output", help="输出 ONNX 路径 (默认自动生成)")

    # 导出参数
    parser.add_argument("--imgsz", type=int, default=640,
                        help="输入尺寸 (默认 640, Jetson Nano 建议 416-640)")
    parser.add_argument("--opset", type=int, default=12,
                        help="ONNX opset (Jetson 建议 12, 通用可设 17+)")
    parser.add_argument("--half", action="store_true",
                        help="导出 FP16 / 将现有 ONNX 转为 FP16")
    parser.add_argument("--no-simplify", action="store_true",
                        help="禁用 onnxslim 简化")

    # 验证 & 测试
    parser.add_argument("--validate", action="store_true",
                        help="FP16 转换后验证权重保真度")
    parser.add_argument("--benchmark", action="store_true",
                        help="测试 FP32 ONNX 推理速度")

    args = parser.parse_args()
    logger = setup_logger("export", "outputs")

    # ── 确定输入/输出路径 ──
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.exists():
            logger.error(f"检查点不存在: {ckpt_path}")
            sys.exit(1)

        stem = ckpt_path.stem
        suffix = "_fp16" if args.half else ""
        default_output = ckpt_path.parent.parent / "models" / f"{stem}{suffix}.onnx"
        # Fallback: 放在 checkpoint 同级目录
        if not default_output.parent.exists():
            default_output = ckpt_path.with_suffix(f"{suffix}.onnx")

        output_path = args.output or str(default_output)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        export_from_checkpoint(
            args.checkpoint, output_path,
            imgsz=args.imgsz, opset=args.opset,
            half=args.half, simplify=not args.no_simplify,
            logger=logger,
        )

        fp32_path = output_path  # 如果 half=False, 这就是 FP32 参考

    elif args.input:
        input_path = args.input
        if not os.path.exists(input_path):
            logger.error(f"ONNX 文件不存在: {input_path}")
            sys.exit(1)

        if args.half:
            pin = Path(input_path)
            default_output = pin.parent / f"{pin.stem}_fp16.onnx"
            output_path = args.output or str(default_output)
            convert_onnx_fp16(input_path, output_path, logger)
            fp32_path = input_path
        else:
            logger.info("未指定 --half，无需转换。")
            return

    else:
        logger.error("请指定 --checkpoint 或 --input")
        sys.exit(1)

    # ── 验证 & 性能测试 ──
    fp16_path = output_path if args.half else None

    if args.validate and fp16_path:
        validate_models(fp32_path, fp16_path, logger)

    if args.benchmark:
        fp16_ref = fp16_path or output_path
        benchmark_models(fp32_path, fp16_ref, logger=logger)

    # ── 下一步引导 ──
    if args.half or args.opset <= 12:
        print("\n[Jetson 部署下一步]")
        print(f"  1. 将 {output_path} 拷贝至 Jetson 设备")
        print(f"  2. 在 Jetson 上运行 build_engine.sh 编译 TensorRT Engine")
        print(f"  3. 使用 run_jetson_tensorrt.py 运行推理")


if __name__ == "__main__":
    main()
