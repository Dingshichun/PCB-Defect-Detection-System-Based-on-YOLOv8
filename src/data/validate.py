"""Label format validation and corruption check."""

import argparse
from pathlib import Path

import cv2
import yaml
from tqdm import tqdm


def validate_dataset(data_yaml: str) -> dict:
    """Check a YOLO dataset for common issues.

    Returns dict with counts of:
        missing_labels, missing_images, invalid_labels,
        out_of_range_class, out_of_range_coords, corrupted_images.
    """
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)

    dataset_path = Path(data_yaml).parent
    nc = cfg["nc"]

    issues = {
        "missing_labels": [],
        "missing_images": [],
        "invalid_labels": [],
        "out_of_range_class": [],
        "out_of_range_coords": [],
        "corrupted_images": [],
        "empty_labels": [],
    }

    for split in ["train", "val", "test"]:
        img_dir = Path(cfg[split])
        lbl_dir = Path(str(img_dir).replace("images", "labels"))

        if not img_dir.is_absolute():
            img_dir = dataset_path / img_dir
        if not lbl_dir.is_absolute():
            lbl_dir = dataset_path / lbl_dir

        img_files = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        print(f"\nChecking {split}: {len(img_files)} images in {img_dir}")

        for imp in tqdm(img_files, desc=f"Validating {split}"):
            # Check image is readable
            img = cv2.imread(str(imp))
            if img is None:
                issues["corrupted_images"].append(str(imp))
                continue

            # Check label exists
            lbl_path = lbl_dir / f"{imp.stem}.txt"
            if not lbl_path.exists():
                issues["missing_labels"].append(str(imp))
                continue

            # Check label format
            with open(lbl_path) as lf:
                lines = lf.readlines()

            if len(lines) == 0:
                issues["empty_labels"].append(str(imp))
                continue

            for line_no, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) != 5:
                    issues["invalid_labels"].append(f"{lbl_path}:{line_no + 1}")
                    continue

                cls_id = int(float(parts[0]))
                x_c, y_c, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])

                if cls_id < 0 or cls_id >= nc:
                    issues["out_of_range_class"].append(f"{lbl_path}:{line_no + 1} (class={cls_id}, max={nc - 1})")

                for val_name, val in [("x_center", x_c), ("y_center", y_c), ("width", bw), ("height", bh)]:
                    if val < 0.0 or val > 1.0:
                        issues["out_of_range_coords"].append(f"{lbl_path}:{line_no + 1} ({val_name}={val:.4f})")

    return issues


def main():
    parser = argparse.ArgumentParser(description="Validate YOLO dataset labels")
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    args = parser.parse_args()

    issues = validate_dataset(args.data)

    total = sum(len(v) for v in issues.values())
    print(f"\n{'='*60}")

    for issue_type, items in issues.items():
        if items:
            print(f"\n[{issue_type}]: {len(items)}")
            for item in items[:10]:
                print(f"  {item}")
            if len(items) > 10:
                print(f"  ... and {len(items) - 10} more")

    if total == 0:
        print("\nAll checks passed — 0 issues found.")
    else:
        print(f"\nTotal issues found: {total}")


if __name__ == "__main__":
    main()
