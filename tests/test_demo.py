"""The demo runs every helper on generated data, with no dataset and no weights."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from mobtools.dataset import MINECRAFT_CLASSES
from mobtools.demo import main, make_synthetic_coco, run_demo


def test_the_synthetic_dataset_covers_every_class(tmp_path: Path) -> None:
    root = make_synthetic_coco(tmp_path / "coco")
    train = json.loads((root / "train" / "annotations.json").read_text(encoding="utf-8"))
    used = {annotation["category_id"] for annotation in train["annotations"]}
    assert len(used) == len(MINECRAFT_CLASSES)
    for split in ("train", "valid", "test"):
        assert list((root / split).glob("*.jpg"))


def test_the_demo_writes_every_artefact(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report = run_demo(tmp_path)
    assert report.is_file()
    assert (tmp_path / "distribution.png").is_file()
    assert (tmp_path / "minecraft_yolo" / "data.yaml").is_file()
    table = pd.read_csv(tmp_path / "metrics_comparison.csv")
    assert list(table["Model"]) == ["YOLOv8s", "FCOS"]
    assert "prepared YOLO dataset" in capsys.readouterr().out


def test_main_takes_the_output_folder(tmp_path: Path) -> None:
    assert main(["--out", str(tmp_path / "demo")]) == 0
    assert (tmp_path / "demo" / "report.pdf").is_file()
