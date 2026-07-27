"""Error analysis: FP/FN by source, class, and defect size.

Usage:
    python -m src.evaluate.error_analysis --weights runs/train/merged_yolov8n_640/weights/best.pt --data data/processed/merged/data.yaml
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.logger import setup_logger

SOURCE_PREFIXES = {
    "deeppcb": "DeepPCB",
    "dspcbsd": "DsPCBSD+",
    "hripcb": "HRIPCB",
    "tddpcb": "TDD-PCB",
}


def analyze_errors(model_path: str, data_yaml: str, imgsz: int = 640,
                   conf: float = 0.4, iou: float = 0.5,
                   output_dir: str = "outputs/reports") -> pd.DataFrame:
    """Run error analysis on validation set.

    Returns DataFrame with per-image error breakdown.
    """
    from ultralytics import YOLO
    import yaml

    logger = setup_logger("error_analysis", "outputs")

    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)

    dataset_path = Path(data_yaml).parent
    class_names = cfg["names"]
    model = YOLO(model_path)

    # Validate on val split
    val_img_dir = Path(cfg["val"])
    if not val_img_dir.is_absolute():
        val_img_dir = dataset_path / val_img_dir
    val_img_dir = str(val_img_dir)

    logger.info(f"Running predictions on validation images: {val_img_dir}")
    results = model.predict(source=val_img_dir, imgsz=imgsz, conf=conf, iou=iou,
                            save=False, verbose=False)

    rows = []
    source_errors = defaultdict(lambda: {"fn": 0, "fp": 0, "total_gt": 0})
    class_errors = defaultdict(lambda: {"fn": 0, "fp": 0, "total_gt": 0})
    size_errors = defaultdict(lambda: {"fn": 0, "fp": 0})

    for r in tqdm(results, desc="Analyzing errors"):
        img_name = Path(r.path).name
        stem = Path(r.path).stem

        # Source detection
        source = "unknown"
        for prefix, label in SOURCE_PREFIXES.items():
            if stem.startswith(prefix):
                source = label
                break

        # GT and predictions
        gt_cls = []
        pred_cls = []
        gt_boxes = []
        if r.boxes is not None:
            for box in r.boxes.data.cpu().numpy():
                cls_id = int(box[5])
                pred_cls.append(cls_id)
        # GT from labels
        lbl_dir = val_img_dir.replace("images", "labels")
        lbl_path = Path(lbl_dir) / f"{stem}.txt"
        if lbl_path.exists():
            with open(lbl_path) as lf:
                for line in lf:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        gt_cls.append(int(float(parts[0])))
                        gt_boxes.append(tuple(map(float, parts[1:])))

        # Approximate TP matching: count detections matched to any GT of same class
        # Simplified: class-level matching
        gt_counts = defaultdict(int)
        for c in gt_cls:
            gt_counts[c] += 1
        pred_counts = defaultdict(int)
        for c in pred_cls:
            pred_counts[c] += 1

        all_classes = set(list(gt_counts.keys()) + list(pred_counts.keys()))
        for c in all_classes:
            tp = min(gt_counts[c], pred_counts[c])
            fn = max(0, gt_counts[c] - pred_counts[c])
            fp = max(0, pred_counts[c] - gt_counts[c])
            class_errors[c]["fn"] += fn
            class_errors[c]["fp"] += fp
            class_errors[c]["total_gt"] += gt_counts[c]
            source_errors[source]["fn"] += fn
            source_errors[source]["fp"] += fp
            source_errors[source]["total_gt"] += gt_counts[c]

        rows.append({
            "image": img_name,
            "source": source,
            "gt_objects": len(gt_cls),
            "pred_objects": len(pred_cls),
            "gt_classes": dict(gt_counts),
            "pred_classes": dict(pred_counts),
        })

    df = pd.DataFrame(rows)

    # Summary
    logger.info(f"\n{'='*50}")
    logger.info("Error Analysis by Source")
    for src, errs in sorted(source_errors.items()):
        fn_rate = errs["fn"] / max(errs["total_gt"], 1) * 100
        fp_rate = errs["fp"] / max(errs["total_gt"], 1) * 100
        logger.info(f"  {src:10s}: FN={errs['fn']:5d} ({fn_rate:.1f}%) | FP={errs['fp']:5d} ({fp_rate:.1f}%) | GT={errs['total_gt']}")

    logger.info(f"\nError Analysis by Class")
    for cls_id, errs in sorted(class_errors.items()):
        name = class_names[cls_id]
        fn_rate = errs["fn"] / max(errs["total_gt"], 1) * 100
        logger.info(f"  {name:20s}: FN={errs['fn']:4d} ({fn_rate:.1f}%) | FP={errs['fp']:4d}")

    # Save
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stem = Path(model_path).stem
    df.to_csv(out_path / f"{stem}_error_analysis.csv", index=False)

    summary = {
        "source_errors": {k: dict(v) for k, v in source_errors.items()},
        "class_errors": {class_names[k]: dict(v) for k, v in class_errors.items()},
    }
    with open(out_path / f"{stem}_error_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Results saved to {out_path}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Error analysis for YOLOv8 detections")
    parser.add_argument("--weights", required=True, help="Path to trained .pt weights")
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--output", default="outputs/reports")
    args = parser.parse_args()

    analyze_errors(args.weights, args.data, args.imgsz, args.conf, args.iou, args.output)


if __name__ == "__main__":
    main()
