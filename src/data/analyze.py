"""Dataset analysis: class distribution, image stats, source breakdown."""

import argparse
import json
import yaml
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


def is_grayscale(img: np.ndarray) -> bool:
    return len(img.shape) == 2 or (len(img.shape) == 3 and img.shape[2] == 1)


def analyze_dataset(data_yaml: str, output_dir: str = "outputs/reports") -> dict:
    """Analyze a YOLO-format dataset and return statistics.

    Args:
        data_yaml: Path to data.yaml file.
        output_dir: Directory to save output CSV/JSON files.

    Returns:
        Dict with all computed statistics.
    """
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)

    dataset_path = Path(data_yaml).parent
    class_names = cfg["names"]

    stats = {
        "dataset": str(dataset_path.name),
        "num_classes": cfg["nc"],
        "classes": class_names,
    }

    for split in ["train", "val", "test"]:
        img_dir = Path(cfg[split])
        lbl_dir = Path(str(img_dir).replace("images", "labels"))

        if not img_dir.is_absolute():
            img_dir = dataset_path / img_dir
        if not lbl_dir.is_absolute():
            lbl_dir = dataset_path / lbl_dir

        img_files = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        per_class = defaultdict(int)
        source_counts = defaultdict(int)
        bbox_areas = []
        resolutions = []
        total_objects = 0

        for imp in tqdm(img_files, desc=f"Analyzing {split}"):
            img = cv2.imread(str(imp))
            if img is None:
                continue
            h, w = img.shape[:2]
            resolutions.append((w, h))

            lbl_path = lbl_dir / f"{imp.stem}.txt"
            if not lbl_path.exists():
                continue

            with open(lbl_path) as lf:
                lines = lf.readlines()

            total_objects += len(lines)
            for line in lines:
                parts = line.strip().split()
                cls_id = int(parts[0])
                per_class[cls_id] += 1
                bw, bh = float(parts[3]), float(parts[4])
                bbox_areas.append(bw * bh * w * h)  # absolute area in pixels

            # Determine source by filename prefix
            stem = imp.stem
            for prefix in ["deeppcb", "dspcbsd", "hripcb", "tddpcb"]:
                if stem.startswith(prefix):
                    source_counts[prefix] += 1
                    break
            else:
                source_counts["unknown"] += 1

        bbox_areas = np.array(bbox_areas) if bbox_areas else np.array([0])
        stats[split] = {
            "num_images": len(img_files),
            "num_objects": total_objects,
            "per_class": dict(per_class),
            "source_counts": dict(source_counts) if source_counts else None,
            "resolution_stats": {
                "mean_width": float(np.mean([r[0] for r in resolutions])),
                "mean_height": float(np.mean([r[1] for r in resolutions])),
                "min_width": int(np.min([r[0] for r in resolutions])),
                "min_height": int(np.min([r[1] for r in resolutions])),
                "max_width": int(np.max([r[0] for r in resolutions])),
                "max_height": int(np.max([r[1] for r in resolutions])),
            },
            "bbox_area_stats": {
                "mean": float(np.mean(bbox_areas)),
                "std": float(np.std(bbox_areas)),
                "p25": float(np.percentile(bbox_areas, 25)),
                "p50": float(np.percentile(bbox_areas, 50)),
                "p75": float(np.percentile(bbox_areas, 75)),
                "small_pct": float(np.mean(bbox_areas < 32**2) * 100),
                "medium_pct": float(np.mean((bbox_areas >= 32**2) & (bbox_areas < 96**2)) * 100),
                "large_pct": float(np.mean(bbox_areas >= 96**2) * 100),
            },
        }

    # Build summary dataframe
    rows = []
    for split in ["train", "val", "test"]:
        for cls_id, count in stats[split]["per_class"].items():
            rows.append({
                "split": split,
                "class_id": cls_id,
                "class_name": class_names[cls_id],
                "instances": count,
            })
    df = pd.DataFrame(rows)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path / f"{stats['dataset']}_class_distribution.csv", index=False)

    with open(out_path / f"{stats['dataset']}_stats.json", "w") as f:
        json.dump(stats, f, indent=2, default=str)

    return stats


def main():
    parser = argparse.ArgumentParser(description="Analyze YOLO dataset")
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument("--output", default="outputs/reports", help="Output directory")
    args = parser.parse_args()

    stats = analyze_dataset(args.data, args.output)

    print(f"\n{'='*60}")
    print(f"Dataset: {stats['dataset']} ({stats['num_classes']} classes: {stats['classes']})")
    for split in ["train", "val", "test"]:
        s = stats[split]
        print(f"\n{split.upper()}: {s['num_images']} images, {s['num_objects']} objects")
        for cls_id, count in sorted(s["per_class"].items()):
            name = stats["classes"][cls_id]
            pct = count / s["num_objects"] * 100
            print(f"  {name:20s}: {count:6d} ({pct:5.1f}%)")
        print(f"  Resolution: {s['resolution_stats']['mean_width']:.0f}x{s['resolution_stats']['mean_height']:.0f} avg")
        if s["source_counts"]:
            print(f"  Sources: {s['source_counts']}")

    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
