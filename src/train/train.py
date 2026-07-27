"""Single training entry point — config-driven, argparse CLI.

Usage:
    python -m src.train.train --config configs/merged_640.yaml --model yolov8n
    python -m src.train.train --config configs/merged_640.yaml --model yolov8s --batch 32
"""

import argparse
import shutil
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

# Allow running as module from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import load_config
from src.utils.logger import setup_logger

MODEL_MAP = {
    "yolov8n": "weights/yolov8n.pt",
    "yolov8s": "weights/yolov8s.pt",
}


def check_gpu(config: dict, logger) -> None:
    """Pre-flight GPU memory check."""
    if not torch.cuda.is_available():
        logger.warning("CUDA not available — training on CPU will be very slow.")
        return

    device_id = config.get("device", 0)
    if isinstance(device_id, list):
        device_id = device_id[0]

    if device_id >= torch.cuda.device_count():
        logger.warning(f"Device {device_id} not found. Falling back to CPU.")
        return

    total_mb = torch.cuda.get_device_properties(device_id).total_memory / 1024**2
    reserved_mb = torch.cuda.memory_reserved(device_id) / 1024**2
    free_mb = total_mb - reserved_mb

    logger.info(
        f"GPU: {torch.cuda.get_device_name(device_id)} "
        f"({total_mb:.0f} MB total, ~{free_mb:.0f} MB available)"
    )

    imgsz = config.get("imgsz", 640)
    batch = config.get("batch", 32)
    # Rough heuristic: ~2.5 GB base + batch*imgsz^2 * 4 bytes * 3 (grad, optim, activations)
    est_gb = (batch * imgsz**2 * 4 * 3) / 1e9 + 2.5
    if est_gb > free_mb / 1024 * 0.85:
        logger.warning(
            f"Estimated VRAM usage ({est_gb:.1f} GB) may exceed available memory. "
            f"Consider reducing batch size."
        )


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on PCB defect dataset")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--model", required=True, choices=list(MODEL_MAP), help="Model variant")
    parser.add_argument("--epochs", type=int, help="Override epochs")
    parser.add_argument("--batch", type=int, help="Override batch size")
    parser.add_argument("--imgsz", type=int, help="Override image size")
    parser.add_argument("--name", help="Override experiment name")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    args = parser.parse_args()

    logger = setup_logger("train", "outputs")
    logger.info(f"Loading config: {args.config}")
    cfg = load_config(args.config)

    # CLI overrides
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.batch:
        cfg["batch"] = args.batch
    if args.imgsz:
        cfg["imgsz"] = args.imgsz

    model_path = MODEL_MAP[args.model]
    if not Path(model_path).exists():
        logger.error(f"Model weights not found: {model_path}")
        sys.exit(1)

    experiment_name = args.name or cfg.get("name", f"{Path(cfg['data_yaml']).parent.name}_{args.model}_{cfg['imgsz']}")
    cfg["name"] = experiment_name

    check_gpu(cfg, logger)

    logger.info(f"Experiment: {experiment_name}")
    logger.info(f"Model: {args.model} ({model_path})")
    logger.info(f"Data: {cfg['data_yaml']}")
    logger.info(f"Image size: {cfg['imgsz']}, Batch: {cfg['batch']}, Epochs: {cfg['epochs']}")

    logger.info("Loading model...")
    model = YOLO(model_path)

    logger.info("Starting training...")
    try:
        results = model.train(
            data=cfg["data_yaml"],
            epochs=cfg["epochs"],
            imgsz=cfg["imgsz"],
            batch=cfg["batch"],
            device=cfg["device"],
            workers=cfg["workers"],
            patience=cfg["patience"],
            save_period=cfg["save_period"],
            cos_lr=cfg["cos_lr"],
            close_mosaic=cfg["close_mosaic"],
            amp=cfg["amp"],
            rect=cfg["rect"],
            lr0=cfg["lr0"],
            lrf=cfg["lrf"],
            momentum=cfg["momentum"],
            weight_decay=cfg["weight_decay"],
            warmup_epochs=cfg["warmup_epochs"],
            warmup_momentum=cfg["warmup_momentum"],
            hsv_h=cfg["hsv_h"],
            hsv_s=cfg["hsv_s"],
            hsv_v=cfg["hsv_v"],
            degrees=cfg["degrees"],
            translate=cfg["translate"],
            scale=cfg["scale"],
            shear=cfg["shear"],
            perspective=cfg["perspective"],
            flipud=cfg["flipud"],
            fliplr=cfg["fliplr"],
            mosaic=cfg["mosaic"],
            mixup=cfg["mixup"],
            copy_paste=cfg["copy_paste"],
            project=cfg["project"],
            name=experiment_name,
            resume=args.resume,
            plots=True,
            save=True,
            exist_ok=True,
        )
        logger.info(f"Training complete. Best checkpoint saved.")
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main()
