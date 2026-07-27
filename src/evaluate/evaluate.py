"""Model evaluation: mAP, precision, recall, per-class metrics.

Usage:
    python -m src.evaluate.evaluate --weights runs/train/merged_yolov8n_640/weights/best.pt --data data/processed/merged/data.yaml
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.logger import setup_logger

COLORS = plt.cm.tab10(np.linspace(0, 1, 10))


def evaluate_model(model_path: str, data_yaml: str, imgsz: int = 640,
                   batch: int = 32, output_dir: str = "outputs/reports") -> dict:
    """Run validation and return structured metrics.

    Args:
        model_path: Path to trained .pt weights.
        data_yaml: Path to data.yaml.
        imgsz: Image size for validation.
        batch: Batch size for validation.
        output_dir: Directory for output files.

    Returns:
        Dict with mAP, precision, recall, per-class AP.
    """
    from ultralytics import YOLO

    logger = setup_logger("evaluate", "outputs")
    logger.info(f"Evaluating: {model_path}")

    model = YOLO(model_path)
    results = model.val(data=data_yaml, imgsz=imgsz, batch=batch, plots=False)

    # Collect metrics
    metrics = {
        "model": model_path,
        "data": data_yaml,
        "imgsz": imgsz,
        "mAP50": float(results.box.map50),
        "mAP50_95": float(results.box.map),
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
    }

    # Per-class metrics
    ap50_per_class = results.box.ap50.tolist() if results.box.ap50 is not None else []
    class_names = model.names if hasattr(model, "names") else {}

    metrics["per_class"] = {}
    for i, ap in enumerate(ap50_per_class):
        name = class_names.get(i, f"class_{i}")
        metrics["per_class"][name] = round(ap, 4)

    # Speed
    metrics["speed"] = {
        "preprocess_ms": round(results.speed.get("preprocess", 0), 1),
        "inference_ms": round(results.speed.get("inference", 0), 1),
        "postprocess_ms": round(results.speed.get("postprocess", 0), 1),
    }

    # Save
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stem = Path(model_path).stem
    with open(out_path / f"{stem}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Per-class bar chart
    if ap50_per_class:
        fig, ax = plt.subplots(figsize=(10, 5))
        names = list(metrics["per_class"].keys())
        values = list(metrics["per_class"].values())
        bars = ax.bar(names, values, color=COLORS[:len(names)])
        ax.set_ylabel("AP@50")
        ax.set_title(f"Per-Class AP@50 — {Path(model_path).parent.name}")
        ax.set_ylim(0, 1)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)
        ax.axhline(y=metrics["mAP50"], color="gray", linestyle="--", label=f"mAP@50={metrics['mAP50']:.3f}")
        ax.legend()
        plt.tight_layout()
        fig.savefig(out_path / f"{stem}_per_class_ap.png", dpi=150)
        plt.close(fig)

    # Summary
    logger.info(f"mAP@50: {metrics['mAP50']:.4f} | mAP@50-95: {metrics['mAP50_95']:.4f}")
    logger.info(f"Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f}")
    for name, ap in metrics["per_class"].items():
        logger.info(f"  {name:20s}: AP@50 = {ap:.4f}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 model")
    parser.add_argument("--weights", required=True, help="Path to trained .pt weights")
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument("--output", default="outputs/reports", help="Output directory")
    args = parser.parse_args()

    evaluate_model(args.weights, args.data, args.imgsz, args.batch, args.output)


if __name__ == "__main__":
    main()
