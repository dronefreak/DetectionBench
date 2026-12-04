"""Tests for the HIT-UAV (non-standard COCO) -> canonical COCO adapter."""

import json
from pathlib import Path

import pytest

from detectionbench.datasets.hituav import HITUAVAdapter

_UPSTREAM_CATEGORIES = [
    {"supercategory": "Person", "id": 0, "name": "Person"},
    {"supercategory": "Vehicle", "id": 1, "name": "Car"},
    {"supercategory": "Vehicle", "id": 2, "name": "Bicycle"},
    {"supercategory": "Vehicle", "id": 3, "name": "OtherVehicle"},
    {"supercategory": "DontCare", "id": 4, "name": "DontCare"},
]


def _write_split(root: Path, split: str, n_images: int) -> None:
    (root / split).mkdir(parents=True)
    images: list[dict] = []
    annotations: list[dict] = []
    for i in range(n_images):
        name = f"0_60_30_0_{i:05d}.jpg"
        (root / split / name).write_bytes(b"fake")
        images.append({"filename": name, "height": 512, "width": 640, "id": i})
        # One box per category (0-4), so DontCare (4) must be dropped.
        for cat in range(5):
            annotations.append(
                {
                    "segmentation": [],
                    "area": 120,
                    "image_id": i,
                    "bbox": [10 + cat, 20, 10, 12],
                    "category_id": cat,
                    "id": len(annotations),
                }
            )
    # A degenerate box that must be skipped.
    annotations.append(
        {"image_id": 0, "bbox": [5, 5, 0, 4], "category_id": 0, "id": len(annotations)}
    )
    payload = {
        "info": {},
        "licenses": [],
        "images": images,
        "categories": _UPSTREAM_CATEGORIES,
        "annotation": annotations,
    }
    (root / "annotations").mkdir(exist_ok=True)
    (root / "annotations" / f"{split}.json").write_text(json.dumps(payload))


def test_prepare_coco_drops_dontcare_and_keeps_official_splits(tmp_path: Path) -> None:
    root = tmp_path / "HIT-UAV" / "normal_json"
    for split, n in (("train", 4), ("val", 2), ("test", 3)):
        _write_split(root, split, n)
    out = tmp_path / "canonical"

    HITUAVAdapter().prepare_coco(tmp_path / "HIT-UAV", out)

    expected = {"train": 4, "valid": 2, "test": 3}
    for split, n in expected.items():
        payload = json.loads((out / split / "_annotations.coco.json").read_text())
        assert [c["name"] for c in payload["categories"]] == [
            "Person",
            "Car",
            "Bicycle",
            "OtherVehicle",
        ]
        assert len(payload["images"]) == n
        assert all((out / split / im["file_name"]).exists() for im in payload["images"])
        assert {a["category_id"] for a in payload["annotations"]} == {0, 1, 2, 3}
        assert len(payload["annotations"]) == 4 * n
        assert all(
            a["bbox"][2] > 0 and a["bbox"][3] > 0 for a in payload["annotations"]
        )
        assert len({a["id"] for a in payload["annotations"]}) == len(
            payload["annotations"]
        )


def test_prepare_coco_accepts_normal_json_dir_directly(tmp_path: Path) -> None:
    root = tmp_path / "normal_json"
    for split in ("train", "val", "test"):
        _write_split(root, split, 1)

    HITUAVAdapter().prepare_coco(root, tmp_path / "out")

    assert (tmp_path / "out" / "valid" / "_annotations.coco.json").is_file()


def test_prepare_coco_missing_split_raises(tmp_path: Path) -> None:
    root = tmp_path / "normal_json"
    _write_split(root, "train", 1)

    with pytest.raises(FileNotFoundError, match="val"):
        HITUAVAdapter().prepare_coco(tmp_path, tmp_path / "out")
