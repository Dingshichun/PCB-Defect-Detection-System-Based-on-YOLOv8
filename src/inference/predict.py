"""Single and batch inference with bounding box visualization.

Usage:
    python -m src.inference.predict --weights path/to/best.pt --source path/to/image.jpg
    python -m src.inference.predict --weights path/to/best.pt --source path/to/dir --batch
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.logger import setup_logger
from src.visualize.draw_boxes import draw_boxes, detections_from_yolo_results


def predict_image(model, image_path: str | Path, conf: float, iou: float,
                  output_dir: str = "outputs/visualizations") -> dict:
    """Run inference on a single image and save the annotated result.

    Returns dict with image path, detections list, and saved path.
    """
    from ultralytics import YOLO

    img_path = Path(image_path)
    image = cv2.imread(str(img_path))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    results = model.predict(source=str(img_path), conf=conf, iou=iou, verbose=False)
    r = results[0]
    detections = detections_from_yolo_results(r)
    class_names = model.names

    annotated = draw_boxes(image, detections, class_names, conf_threshold=0.0)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f"pred_{img_path.stem}.jpg"
    cv2.imwrite(str(save_path), annotated)

    return {
        "image": str(img_path),
        "saved_to": str(save_path),
        "num_detections": len(detections),
        "detections": [
            {
                "class": class_names[d["class_id"]],
                "class_id": d["class_id"],
                "confidence": round(d["confidence"], 4),
                "bbox": d["bbox"],
            }
            for d in detections
        ],
    }


def predict_batch(model, source_dir: str, conf: float, iou: float,
                  output_dir: str = "outputs/visualizations") -> list[dict]:
    """Run inference on all images in a directory.

    Returns list of per-image result dicts.
    """
    img_dir = Path(source_dir)
    img_files = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    results = []

    for imp in tqdm(img_files, desc="Batch inference"):
        try:
            res = predict_image(model, imp, conf, iou, output_dir)
            results.append(res)
        except Exception as e:
            results.append({"image": str(imp), "error": str(e)})

    return results


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 inference")
    parser.add_argument("--weights", required=True, help="Path to trained .pt weights")
    parser.add_argument("--source", required=True, help="Image file or directory path")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold")
    parser.add_argument("--batch", action="store_true", help="Run batch inference on directory")
    parser.add_argument("--output", default="outputs/visualizations")
    parser.add_argument("--save-json", help="Save results to JSON file")
    args = parser.parse_args()

    logger = setup_logger("inference", "outputs")
    from ultralytics import YOLO

    model = YOLO(args.weights)
    logger.info(f"Model loaded: {args.weights}")
    logger.info(f"Source: {args.source}")

    source_path = Path(args.source)
    if source_path.is_dir() or args.batch:
        logger.info("Running batch inference...")
        results = predict_batch(model, str(source_path), args.conf, args.iou, args.output)
        total_detections = sum(r.get("num_detections", 0) for r in results if "error" not in r)
        errors = [r for r in results if "error" in r]
        logger.info(f"Processed {len(results)} images, {total_detections} detections, {len(errors)} errors")
    else:
        logger.info("Running single image inference...")
        results = predict_image(model, args.source, args.conf, args.iou, args.output)
        logger.info(f"Detection result: {results}")

    if args.save_json:
        out_json = Path(args.save_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {out_json}")


if __name__ == "__main__":
    main()
