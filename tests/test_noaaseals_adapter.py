"""Tests for the NOAA Arctic Seals 2019 (LILA CSV) -> canonical COCO adapter."""

import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from detectionbench.datasets.noaaseals import NOAASealsAdapter

_FIELDS = [
    "flight", "camera_view", "dt", "detection_id", "detection_type",
    "detection_score", "rgb_image_name", "rgb_left", "rgb_right", "rgb_top",
    "rgb_bottom", "ir_image_name", "ir_left", "ir_right", "ir_top", "ir_bottom",
    "rgb_image_path", "ir_image_path",
]  # fmt: skip


def _raw(tmp_path: Path) -> Path:
    raw = tmp_path / "noaa"
    rows = []
    for flight, n_images in (("fl04", 2), ("fl05", 1), ("fl06", 1), ("fl07", 2)):
        for i in range(n_images):
            dt = f"20190510_00031{i}.000000"
            name = f"test_kotz_2019_{flight}_C_{dt}_rgb.jpg"
            rel = f"Images/{flight}/CENT/{name}"
            (raw / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (200, 100)).save(raw / rel)
            ir = {
                "ir_image_name": name.replace("rgb.jpg", "ir.tif"),
                "ir_left": "1.5", "ir_right": "4.5", "ir_top": "8", "ir_bottom": "5",
            }  # fmt: skip
            for j, kind in enumerate(("ringed_seal", "bearded_pup")):
                rows.append(
                    {
                        "flight": flight, "camera_view": "C", "dt": dt,
                        "detection_id": f"{flight}_{i}_{j}", "detection_type": kind,
                        "detection_score": "1.0", "rgb_image_name": name,
                        # "top" is the larger y; the second box spills past the edge.
                        "rgb_left": str(10 + 150 * j), "rgb_right": str(40 + 170 * j),
                        "rgb_top": "50", "rgb_bottom": "20",
                        **(ir if j == 0 else dict.fromkeys(ir, "")),
                        "rgb_image_path": rel, "ir_image_path": "",
                    }
                )  # fmt: skip
    with open(raw / "surv_test_kamera_detections_20210212_full_paths.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return raw


def test_prepare_coco_flight_split_and_boxes(tmp_path: Path) -> None:
    out = tmp_path / "canonical"
    NOAASealsAdapter().prepare_coco(_raw(tmp_path), out)

    payloads = {
        s: json.loads((out / s / "_annotations.coco.json").read_text())
        for s in ("train", "valid", "test")
    }
    flights = {s: {im["flight"] for im in p["images"]} for s, p in payloads.items()}
    assert flights == {"train": {"fl04", "fl06"}, "valid": {"fl05"}, "test": {"fl07"}}

    test = payloads["test"]
    assert len(test["images"]) == 2
    assert all((out / "test" / im["file_name"]).exists() for im in test["images"])
    assert test["images"][0]["width"] == 200
    seal, pup = test["annotations"][:2]
    assert seal["bbox"] == [10.0, 20.0, 30.0, 30.0]
    assert seal["category_id"] == 0
    assert seal["attributes"]["ir_bbox"] == [1.5, 5.0, 3.0, 3.0]
    assert pup["bbox"] == [160.0, 20.0, 40.0, 30.0]  # clipped at x = 200
    assert pup["category_id"] == 4
    assert pup["attributes"]["ir_bbox"] is None
    assert [c["name"] for c in test["categories"]][-1] == "unknown_pup"


def test_prepare_coco_missing_csv_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="surv_test_kamera_detections"):
        NOAASealsAdapter().prepare_coco(tmp_path, tmp_path / "out")
