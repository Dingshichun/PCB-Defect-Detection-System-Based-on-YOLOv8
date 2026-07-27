"""Comprehensive HTML report generator.

Usage:
    python -m src.visualize.report --metrics outputs/reports/*_metrics.json --curves outputs/visualizations/*_training_curves.png
"""

import argparse
import base64
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.logger import setup_logger


def img_to_b64(path: str) -> str:
    """Encode an image file as base64 data URI."""
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    ext = Path(path).suffix.lower().replace(".", "")
    if ext == "jpg":
        ext = "jpeg"
    return f"data:image/{ext};base64,{data}"


def generate_report(metrics_files: list[str], curve_images: list[str],
                    confusion_images: list[str], sample_images: list[str],
                    output_path: str = "outputs/reports/training_report.html") -> str:
    """Generate a self-contained HTML report.

    Args:
        metrics_files: Paths to *_metrics.json files.
        curve_images: Paths to training curve PNGs.
        confusion_images: Paths to confusion matrix PNGs.
        sample_images: Paths to sample prediction PNGs.
        output_path: Where to save the HTML file.

    Returns:
        Path to the saved HTML file.
    """
    logger = setup_logger("report", "outputs")

    # Load metrics
    all_metrics = []
    for mf in metrics_files:
        if Path(mf).exists():
            with open(mf) as f:
                all_metrics.append(json.load(f))

    # Build comparison table if multiple models
    comparison_rows = ""
    for m in all_metrics:
        comparison_rows += f"""
        <tr>
            <td>{Path(m.get('model', '')).parent.name}</td>
            <td>{m.get('imgsz', '-')}</td>
            <td>{m.get('mAP50', 0):.4f}</td>
            <td>{m.get('mAP50_95', 0):.4f}</td>
            <td>{m.get('precision', 0):.4f}</td>
            <td>{m.get('recall', 0):.4f}</td>
            <td>{m.get('speed', {}).get('inference_ms', '-')}</td>
        </tr>"""

    # Per-class tables
    per_class_html = ""
    for m in all_metrics:
        exp = Path(m.get("model", "")).parent.name
        rows = ""
        for name, ap in m.get("per_class", {}).items():
            rows += f"<tr><td>{name}</td><td>{ap:.4f}</td></tr>"
        per_class_html += f"""
        <h4>{exp}</h4>
        <table><tr><th>Class</th><th>AP@50</th></tr>{rows}</table>
        """

    # Image embeds
    curve_html = "".join(
        f'<div class="img-box"><h4>{Path(p).stem}</h4><img src="{img_to_b64(p)}"></div>'
        for p in curve_images if Path(p).exists()
    )
    confusion_html = "".join(
        f'<div class="img-box"><h4>{Path(p).stem}</h4><img src="{img_to_b64(p)}"></div>'
        for p in confusion_images if Path(p).exists()
    )
    sample_html = "".join(
        f'<div class="img-box"><h4>{Path(p).stem}</h4><img src="{img_to_b64(p)}"></div>'
        for p in sample_images if Path(p).exists()
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>PCB Defect Detection — YOLOv8 Training Report</title>
<style>
body {{ font-family: 'Segoe UI', Tahoma, sans-serif; margin: 40px; background: #f5f5f5; color: #333; }}
h1 {{ color: #1a1a2e; border-bottom: 3px solid #e94560; padding-bottom: 10px; }}
h2 {{ color: #16213e; margin-top: 40px; border-bottom: 2px solid #0f3460; padding-bottom: 5px; }}
h3 {{ color: #533483; }}
h4 {{ margin: 10px 0 5px; }}
table {{ border-collapse: collapse; width: 100%; margin: 15px 0; background: white; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
th, td {{ border: 1px solid #ddd; padding: 10px; text-align: left; }}
th {{ background: #0f3460; color: white; }}
tr:nth-child(even) {{ background: #f9f9f9; }}
img {{ max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 4px; }}
.img-box {{ background: white; padding: 15px; margin: 15px 0; box-shadow: 0 1px 3px rgba(0,0,0,0.1); border-radius: 4px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(500px, 1fr)); gap: 15px; }}
.timestamp {{ color: #888; font-size: 0.9em; }}
</style>
</head>
<body>

<h1>PCB Defect Detection — YOLOv8 Training Report</h1>
<p class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

<h2>1. Model Comparison</h2>
<table>
<tr><th>Experiment</th><th>Image Size</th><th>mAP@50</th><th>mAP@50-95</th><th>Precision</th><th>Recall</th><th>Infer (ms)</th></tr>
{comparison_rows}
</table>

<h2>2. Per-Class Performance</h2>
{per_class_html}

<h2>3. Training Curves</h2>
<div class="grid">{curve_html}</div>

<h2>4. Confusion Matrices</h2>
<div class="grid">{confusion_html}</div>

<h2>5. Prediction Samples</h2>
<div class="grid">{sample_html}</div>

</body>
</html>"""

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    logger.info(f"Report saved to {out}")

    return str(out)


def main():
    parser = argparse.ArgumentParser(description="Generate training report")
    parser.add_argument("--metrics", nargs="+", default=[], help="Metrics JSON files")
    parser.add_argument("--curves", nargs="+", default=[], help="Training curve images")
    parser.add_argument("--confusion", nargs="+", default=[], help="Confusion matrix images")
    parser.add_argument("--samples", nargs="+", default=[], help="Prediction sample images")
    parser.add_argument("--output", default="outputs/reports/training_report.html")
    args = parser.parse_args()

    generate_report(args.metrics, args.curves, args.confusion, args.samples, args.output)


if __name__ == "__main__":
    main()
