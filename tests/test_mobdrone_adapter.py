"""Tests for the MOBDrone (Zenodo COCO) -> canonical COCO adapter."""

import json
from pathlib import Path

import pytest

from detectionbench.datasets.mobdrone import MOBDroneAdapter


def _raw(tmp_path: Path) -> Path:
    raw = tmp_path / "MOBDrone"
    (raw / "images").mkdir(parents=True)
    images: list[dict] = []
    annotations: list[dict] = []
    # 20 training source videos x 5 frames, plus 2 test videos x 3 frames.
    clips = [f"DJI_0915_{v:04d}_30m" for v in range(1, 21)]
    clips += ["DJI_0804_0001_20m_1", "DJI_0804_0001_20m_2"]
    for clip in clips:
        for frame in range(3 if clip.startswith("DJI_0804") else 5):
            name = f"{clip}_{frame:06d}.PNG"
            (raw / "images" / name).write_bytes(b"fake")
            image_id = len(images) + 1
            images.append(
                {"id": image_id, "file_name": name, "width": 1920, "height": 1012}
            )
            if frame:  # frame 0 of every clip stays a background image
                annotations.append(
                    {
                        "id": len(annotations) + 1,
                        "image_id": image_id,
                        "category_id": 1 + image_id % 5,
                        "bbox": [10.0, 20.0, 30.0, 40.0],
                        "attributes": {
                            "occluded": False,
                            "track_id": 3,
                            "keyframe": True,
                        },
                    }
                )
    annotations.append(
        {
            "id": len(annotations) + 1,
            "image_id": 2,
            "category_id": 1,
            "bbox": [0, 0, 0, 5],
        }
    )
    payload = {"images": images, "annotations": annotations, "categories": []}
    (raw / "annotations_5_custom_classes.json").write_text(json.dumps(payload))
    return raw


def _video(name: str) -> str:
    return "_".join(name.split("_")[:3])


def test_prepare_coco_official_test_and_video_disjoint_val(tmp_path: Path) -> None:
    out = tmp_path / "canonical"
    MOBDroneAdapter().prepare_coco(_raw(tmp_path), out)

    payloads = {
        s: json.loads((out / s / "_annotations.coco.json").read_text())
        for s in ("train", "valid", "test")
    }
    videos = {
        s: {_video(im["file_name"]) for im in p["images"]} for s, p in payloads.items()
    }
    assert videos["test"] == {"DJI_0804_0001"}
    assert not videos["train"] & videos["valid"]
    assert len(payloads["train"]["images"]) + len(payloads["valid"]["images"]) == 100
    assert 15 <= len(payloads["valid"]["images"]) <= 20  # ~15% of 100, whole videos
    assert len(payloads["test"]["images"]) == 6

    total_boxes = 0
    for split, payload in payloads.items():
        assert [c["name"] for c in payload["categories"]][-1] == "life_buoy"
        total_boxes += len(payload["annotations"])
        for a in payload["annotations"]:
            assert 0 <= a["category_id"] <= 4
            assert a["attributes"]["track_id"] == 3
        for im in payload["images"]:
            assert (out / split / im["file_name"]).exists()
            assert im["clip"] == im["file_name"].rsplit("_", 1)[0]
    assert total_boxes == 20 * 4 + 2 * 2  # background frames kept, bad box dropped


def test_prepare_coco_split_is_deterministic(tmp_path: Path) -> None:
    raw = _raw(tmp_path)
    MOBDroneAdapter().prepare_coco(raw, tmp_path / "a")
    MOBDroneAdapter().prepare_coco(raw, tmp_path / "b")

    a = (tmp_path / "a" / "valid" / "_annotations.coco.json").read_text()
    b = (tmp_path / "b" / "valid" / "_annotations.coco.json").read_text()
    assert a == b


def test_prepare_coco_skips_frames_missing_on_disk(tmp_path: Path) -> None:
    raw = _raw(tmp_path)
    (raw / "images" / "DJI_0804_0001_20m_1_000001.PNG").unlink()
    out = tmp_path / "canonical"
    MOBDroneAdapter().prepare_coco(raw, out)

    test = json.loads((out / "test" / "_annotations.coco.json").read_text())
    names = {im["file_name"] for im in test["images"]}
    assert "DJI_0804_0001_20m_1_000001.PNG" not in names
    assert len(names) == 5
    ids = {im["id"] for im in test["images"]}
    assert all(a["image_id"] in ids for a in test["annotations"])
    assert len(test["annotations"]) == 3


def test_prepare_coco_missing_annotations_raises(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    with pytest.raises(FileNotFoundError, match="annotations_5_custom_classes"):
        MOBDroneAdapter().prepare_coco(tmp_path, tmp_path / "out")
