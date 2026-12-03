"""Run every helper end to end on a dataset made up on the spot.

`recipe.ps1 demo` calls this. It needs no dataset, no weights, no GPU and no
key: the COCO splits are coloured rectangles drawn with numpy and cv2, and the
two training logs are a few made-up epochs. The numbers in the report are
therefore placeholders, not results - the point is to watch the pipeline run.

Normal use is untouched: nothing here is imported by the other modules.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from .dataset import MINECRAFT_CLASSES, SPLITS, analyze_coco_distribution, prepare_yolo_dataset
from .metrics import compare_metrics
from .report import generate_report

IMAGES_PER_SPLIT = {"train": 5, "valid": 3, "test": 3}
IMAGE_SIZE = 160
DEFAULT_OUTPUT = Path("out/demo")

# Made-up epochs in each trainer's own format, so the real readers parse them.
FAKE_YOLO_EPOCHS = [
    {"epoch": 1, "metrics/mAP50-95(B)": 0.21, "metrics/mAP50(B)": 0.38},
    {"epoch": 2, "metrics/mAP50-95(B)": 0.42, "metrics/mAP50(B)": 0.67},
]
FAKE_FCOS_LINES = [
    {"mode": "train", "epoch": 1, "loss": 1.2},
    {"coco/bbox_mAP": 0.18, "coco/bbox_mAP_50": 0.33},
    {"mode": "train", "epoch": 2, "loss": 0.8},
    {"coco/bbox_mAP": 0.35, "coco/bbox_mAP_50": 0.58},
]


def make_synthetic_coco(root: str | Path, seed: int = 0) -> Path:
    """Write train/valid/test COCO splits of rectangle images; return the root.

    Every one of the seventeen classes appears in train, so the distribution
    chart has a bar for each.
    """
    root = Path(root)
    rng = np.random.default_rng(seed)
    categories = [{"id": i + 1, "name": name} for i, name in enumerate(MINECRAFT_CLASSES)]
    next_class = 0

    for split in SPLITS:
        split_dir = root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        images: list[dict[str, Any]] = []
        annotations: list[dict[str, Any]] = []
        for index in range(IMAGES_PER_SPLIT[split]):
            image_id = index + 1
            file_name = f"{split}_{image_id:03d}.jpg"
            canvas = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 90, dtype=np.uint8)
            for _ in range(4):
                width, height = (int(v) for v in rng.integers(20, 60, size=2))
                x = int(rng.integers(0, IMAGE_SIZE - width))
                y = int(rng.integers(0, IMAGE_SIZE - height))
                colour = tuple(int(v) for v in rng.integers(0, 256, size=3))
                cv2.rectangle(canvas, (x, y), (x + width, y + height), colour, -1)
                annotations.append(
                    {
                        "id": len(annotations) + 1,
                        "image_id": image_id,
                        "category_id": next_class % len(MINECRAFT_CLASSES) + 1,
                        "bbox": [x, y, width, height],
                        "area": width * height,
                        "iscrowd": 0,
                    }
                )
                next_class += 1
            cv2.imwrite(str(split_dir / file_name), canvas)
            images.append(
                {"id": image_id, "file_name": file_name, "width": IMAGE_SIZE, "height": IMAGE_SIZE}
            )
        coco = {"images": images, "annotations": annotations, "categories": categories}
        (split_dir / "annotations.json").write_text(json.dumps(coco), encoding="utf-8")
    return root


def make_fake_logs(root: str | Path) -> tuple[Path, Path]:
    """Write a tiny Ultralytics results.csv and MMDetection scalars.json."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    yolo_csv = root / "results.csv"
    pd.DataFrame(FAKE_YOLO_EPOCHS).to_csv(yolo_csv, index=False)
    fcos_log = root / "scalars.json"
    fcos_log.write_text("\n".join(json.dumps(line) for line in FAKE_FCOS_LINES), encoding="utf-8")
    return yolo_csv, fcos_log


def run_demo(output_dir: str | Path = DEFAULT_OUTPUT) -> Path:
    """Generate the data, run the four helpers on it and return the report path."""
    output_dir = Path(output_dir)
    coco_root = make_synthetic_coco(output_dir / "minecraft_synthetic")
    yolo_csv, fcos_log = make_fake_logs(output_dir / "logs")

    data_yaml = prepare_yolo_dataset(coco_root, output_dir / "minecraft_yolo")
    print(f"prepared YOLO dataset: {data_yaml}")

    distribution = output_dir / "distribution.png"
    counts = analyze_coco_distribution(coco_root / "train" / "annotations.json", distribution)
    print(f"class distribution ({len(counts)} classes): {distribution}")

    metrics_csv = output_dir / "metrics_comparison.csv"
    print(compare_metrics(yolo_csv, fcos_log, metrics_csv).to_string(index=False))
    print(f"metrics comparison: {metrics_csv}")

    report = generate_report(distribution, metrics_csv, output_dir / "report.pdf")
    print(f"report: {report.resolve()}")
    print("Demo data is synthetic: the numbers are placeholders, not training results.")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument(
        "--out", default=str(DEFAULT_OUTPUT), help="where to write (default: %(default)s)"
    )
    args = parser.parse_args(argv)
    run_demo(args.out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
