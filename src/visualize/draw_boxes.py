"""Bounding box overlay utility — color-coded per class.

Usage:
    from src.visualize.draw_boxes import draw_boxes
    annotated = draw_boxes(image, detections, class_names)
"""

import cv2
import numpy as np

DEFAULT_COLORS = [
    (0, 255, 0),    # green
    (255, 0, 0),    # blue
    (0, 0, 255),    # red
    (255, 255, 0),  # cyan
    (255, 0, 255),  # magenta
    (0, 255, 255),  # yellow
    (128, 0, 128),  # purple
    (255, 128, 0),  # orange
    (128, 128, 0),  # teal
    (0, 128, 128),  # olive
]


def draw_boxes(image: np.ndarray, detections: list[dict], class_names: dict[int, str],
               conf_threshold: float = 0.0, line_thickness: int = 2) -> np.ndarray:
    """Draw detection bounding boxes on a copy of the image.

    Args:
        image: BGR image as numpy array.
        detections: List of dicts, each with keys:
            'bbox' (x1, y1, x2, y2) in pixels,
            'class_id' (int),
            'confidence' (float).
        class_names: Mapping from class_id to name string.
        conf_threshold: Skip detections below this confidence.
        line_thickness: Bounding box line width.

    Returns:
        Annotated BGR image.
    """
    img = image.copy()
    h, w = img.shape[:2]

    for det in detections:
        conf = det.get("confidence", 1.0)
        if conf < conf_threshold:
            continue

        cls_id = det["class_id"]
        x1, y1, x2, y2 = map(int, det["bbox"])

        color = DEFAULT_COLORS[cls_id % len(DEFAULT_COLORS)]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, line_thickness)

        label = f"{class_names.get(cls_id, cls_id)} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - baseline - 4), (x1 + tw, y1), color, -1)
        cv2.putText(img, label, (x1, y1 - baseline - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return img


def detections_from_yolo_results(results) -> list[dict]:
    """Convert Ultralytics Results object to list of detection dicts.

    Args:
        results: Single ultralytics.engine.results.Results object.

    Returns:
        List of detection dicts with bbox, class_id, confidence keys.
    """
    detections = []
    if results.boxes is None:
        return detections

    boxes = results.boxes.data.cpu().numpy()  # [x1, y1, x2, y2, conf, cls]
    for box in boxes:
        detections.append({
            "bbox": tuple(box[:4].tolist()),
            "confidence": float(box[4]),
            "class_id": int(box[5]),
        })
    return detections
