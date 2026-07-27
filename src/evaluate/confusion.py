"""Confusion matrix from model validation predictions.

Usage:
    python -m src.evaluate.confusion --weights runs/train/merged_yolov8n_640/weights/best.pt --data data/processed/merged/data.yaml
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.logger import setup_logger


def generate_confusion_matrix(model_path: str, data_yaml: str, imgsz: int = 640,
                              batch: int = 32, output_dir: str = "outputs/reports") -> np.ndarray:
    """Generate and save normalized and raw confusion matrices.

    Returns:
        2D numpy array of normalized confusion matrix (6x6, without background).
    """
    from ultralytics import YOLO

    logger = setup_logger("confusion", "outputs")

    model = YOLO(model_path)
    results = model.val(data=data_yaml, imgsz=imgsz, batch=batch, plots=True)
    cm = results.confusion_matrix.matrix   # 7x7: 6 classes + background

    class_names = model.names if hasattr(model, "names") else {}
    n = cm.shape[0]
    labels = [class_names.get(i, f"cls_{i}") for i in range(n - 1)] + ["background"]
    n_cls = n - 1

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stem = Path(model_path).stem

    # ---- Raw counts ----
    _plot_matrix(cm[:n_cls, :n_cls], labels[:n_cls],
                 title=f"Confusion Matrix (Raw Counts) — {Path(model_path).parent.name}",
                 fmt=".0f", vmin=None, vmax=None,
                 save_path=out_path / f"{stem}_confusion_matrix_raw.png",
                 logger=logger)

    # ---- Normalized (row → recall) ----
    cm_norm = cm.astype(float).copy()
    for i in range(n_cls):
        row_sum = cm_norm[i].sum()
        if row_sum > 0:
            cm_norm[i] /= row_sum

    _plot_matrix(cm_norm[:n_cls, :n_cls], labels[:n_cls],
                 title=f"Normalized Confusion Matrix — {Path(model_path).parent.name}",
                 fmt=".2f", vmin=0, vmax=1,
                 save_path=out_path / f"{stem}_confusion_matrix.png",
                 logger=logger)

    return cm_norm


def _plot_matrix(mat, labels, title, fmt, vmin, vmax, save_path, logger):
    """Plot and save a single confusion matrix."""
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(9, n + 1), max(7, n + 1)))
    im = ax.imshow(mat, cmap="Blues", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    # Choose text colour: black on light cells, white on dark cells
    span = mat.max() - mat.min() if mat.max() > mat.min() else 1.0
    for i in range(n):
        for j in range(n):
            brightness = (mat[i, j] - mat.min()) / span
            ax.text(j, i, f"{mat[i, j]:{fmt}}", ha="center", va="center",
                    color="white" if brightness > 0.55 else "black", fontsize=9)

    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info(f"Confusion matrix saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate confusion matrix")
    parser.add_argument("--weights", required=True, help="Path to trained .pt weights")
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--output", default="outputs/reports")
    args = parser.parse_args()

    generate_confusion_matrix(args.weights, args.data, args.imgsz, args.batch, args.output)


if __name__ == "__main__":
    main()
