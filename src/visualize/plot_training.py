"""Plot training curves from results.csv.

Usage:
    python -m src.visualize.plot_training --results runs/train/merged_yolov8n_640/results.csv
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.logger import setup_logger


def plot_training(results_csv: str, output_dir: str = "outputs/visualizations") -> str:
    """Read results.csv and generate a multi-panel training plot.

    Args:
        results_csv: Path to Ultralytics results.csv from a training run.
        output_dir: Directory to save the plot.

    Returns:
        Path to the saved plot image.
    """
    logger = setup_logger("plot_training", "outputs")
    csv_path = Path(results_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_csv}")

    df = pd.read_csv(results_csv)
    # Strip leading/trailing whitespace from column names
    df.columns = df.columns.str.strip()

    fig, axes = plt.subplots(3, 2, figsize=(14, 14))
    run_name = csv_path.parent.name

    # Loss curves
    ax = axes[0, 0]
    for col, label, color in [
        ("train/box_loss", "Train Box", "#1f77b4"),
        ("train/cls_loss", "Train Class", "#ff7f0e"),
        ("train/dfl_loss", "Train DFL", "#2ca02c"),
    ]:
        if col in df.columns:
            ax.plot(df["epoch"], df[col], label=label, color=color, alpha=0.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Losses")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Validation loss
    ax = axes[0, 1]
    for col, label, color in [
        ("val/box_loss", "Val Box", "#1f77b4"),
        ("val/cls_loss", "Val Class", "#ff7f0e"),
        ("val/dfl_loss", "Val DFL", "#2ca02c"),
    ]:
        if col in df.columns:
            ax.plot(df["epoch"], df[col], label=label, color=color, alpha=0.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Validation Losses")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # mAP curves
    ax = axes[1, 0]
    for col, label, color in [
        ("metrics/mAP50(B)", "mAP@50", "#d62728"),
        ("metrics/mAP50-95(B)", "mAP@50-95", "#9467bd"),
    ]:
        if col in df.columns:
            ax.plot(df["epoch"], df[col], label=label, color=color, linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP")
    ax.set_title("mAP Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Precision & Recall
    ax = axes[1, 1]
    for col, label, color in [
        ("metrics/precision(B)", "Precision", "#8c564b"),
        ("metrics/recall(B)", "Recall", "#e377c2"),
    ]:
        if col in df.columns:
            ax.plot(df["epoch"], df[col], label=label, color=color, linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Value")
    ax.set_title("Precision & Recall")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # LR schedule
    ax = axes[2, 0]
    lr_col = "lr/pg0" if "lr/pg0" in df.columns else "lr/pg1" if "lr/pg1" in df.columns else None
    if lr_col:
        ax.plot(df["epoch"], df[lr_col], color="#17becf", alpha=0.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule")
    ax.grid(True, alpha=0.3)

    # Best epoch annotation
    ax = axes[2, 1]
    ax.axis("off")
    best_row = None
    if "metrics/mAP50-95(B)" in df.columns:
        best_row = df.loc[df["metrics/mAP50-95(B)"].idxmax()]
    elif "metrics/mAP50(B)" in df.columns:
        best_row = df.loc[df["metrics/mAP50(B)"].idxmax()]

    summary_lines = [f"Exp: {run_name}"]
    if best_row is not None:
        summary_lines += [
            f"Best Epoch: {int(best_row['epoch'])}",
            f"Best mAP@50: {best_row.get('metrics/mAP50(B)', 'N/A')}",
            f"Best mAP@50-95: {best_row.get('metrics/mAP50-95(B)', 'N/A')}",
            f"Final Precision: {best_row.get('metrics/precision(B)', 'N/A')}",
            f"Final Recall: {best_row.get('metrics/recall(B)', 'N/A')}",
        ]
    ax.text(0.1, 0.9, "\n".join(summary_lines), transform=ax.transAxes,
            fontsize=12, verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    fig.suptitle(f"Training Curves — {run_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f"{run_name}_training_curves.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Training plot saved to {save_path}")

    return str(save_path)


def main():
    parser = argparse.ArgumentParser(description="Plot training curves")
    parser.add_argument("--results", required=True, help="Path to results.csv")
    parser.add_argument("--output", default="outputs/visualizations")
    args = parser.parse_args()

    plot_training(args.results, args.output)


if __name__ == "__main__":
    main()
