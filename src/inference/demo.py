"""Real-time webcam/video inference with FPS display.

Usage:
    python -m src.inference.demo --weights runs/train/merged_yolov8n_640/weights/best.pt
    python -m src.inference.demo --weights best.pt --source 0              # webcam
    python -m src.inference.demo --weights best.pt --source video.mp4      # video file
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.logger import setup_logger
from src.visualize.draw_boxes import draw_boxes, detections_from_yolo_results


def run_demo(model, source, conf: float = 0.4, iou: float = 0.5,
             window_name: str = "PCB Defect Detection (q=quit, s=save)") -> None:
    """Run real-time inference on webcam or video source."""
    from ultralytics import YOLO

    logger = setup_logger("demo", "outputs")

    # Determine source type
    if source.isdigit():
        source = int(source)
        logger.info(f"Opening webcam: {source}")
    else:
        logger.info(f"Opening video: {source}")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logger.error(f"Cannot open source: {source}")
        return

    fps_values = []
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()
        results = model.predict(source=frame, conf=conf, iou=iou, verbose=False)
        elapsed = (time.perf_counter() - t0) * 1000
        fps_values.append(1000 / elapsed if elapsed > 0 else 0)
        if len(fps_values) > 30:
            fps_values.pop(0)
        avg_fps = sum(fps_values) / len(fps_values)

        r = results[0]
        detections = detections_from_yolo_results(r)
        annotated = draw_boxes(frame, detections, model.names, conf_threshold=conf)

        # FPS overlay
        cv2.putText(annotated, f"FPS: {avg_fps:.1f} | Dets: {len(detections)}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow(window_name, annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            save_path = f"outputs/visualizations/demo_snapshot_{saved_count:04d}.jpg"
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(save_path, annotated)
            saved_count += 1
            logger.info(f"Saved: {save_path}")

    cap.release()
    cv2.destroyAllWindows()
    logger.info(f"Demo ended. Saved {saved_count} snapshots. Avg FPS: {sum(fps_values) / max(len(fps_values), 1):.1f}")


def main():
    parser = argparse.ArgumentParser(description="Real-time PCB defect detection demo")
    parser.add_argument("--weights", required=True, help="Path to trained .pt weights")
    parser.add_argument("--source", default="0", help="0 for webcam, or video file path")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    run_demo(model, args.source, args.conf, args.iou)


if __name__ == "__main__":
    main()
