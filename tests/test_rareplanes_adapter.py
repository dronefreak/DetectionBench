"""Tests for the RarePlanes (tiled, attribute COCO) -> canonical COCO adapter."""

import json
from pathlib import Path

import pytest

from detectionbench.datasets.rareplanes import RarePlanesAdapter


def _ann(ann_id: int, image_id: int, role_id: int) -> dict:
    return {
        "id": ann_id,
        "image_id": float(image_id),
        "role_id": float(role_id),
        "role": f"role-{role_id}",
        "num_engines": 2.0,
        "wingspan": 30.5,
        "truncated": 0.0,
        "is_plane": 1.0,
        "bbox": [10.0, 20.0, 30.0, 40.0],
        "segmentation": [[0, 0, 1, 1]],
    }


def _write(raw: Path, name: str, scenes: dict[str, int], start_id: int) -> None:
    images: list[dict] = []
    annotations: list[dict] = []
    image_id = start_id
    for scene, n_tiles in scenes.items():
        for t in range(n_tiles):
            file_name = f"{scene}_tile_{t}.png"
            (raw / "PS-RGB_tiled" / file_name).write_bytes(b"fake")
            images.append(
                {"id": image_id, "file_name": file_name, "width": 512, "height": 512}
            )
            annotations.append(_ann(len(annotations) + 1, image_id, 1 + image_id % 7))
            image_id += 1
    annotations.append(
        {**_ann(len(annotations) + 1, start_id, 1), "bbox": [0.0, 0.0, 0.0, 5.0]}
    )
    payload = {"images": images, "annotations": annotations, "categories": []}
    (raw / "metadata_annotations" / name).write_text(json.dumps(payload))


def _raw(tmp_path: Path) -> Path:
    raw = tmp_path / "RarePlanes"
    (raw / "PS-RGB_tiled").mkdir(parents=True)
    (raw / "metadata_annotations").mkdir()
    train_scenes = {f"{i}_10400100{i:08X}": 4 for i in range(20)}
    _write(raw, "RarePlanes_Train_Coco_Annotations_tiled.json", train_scenes, 1)
    _write(raw, "RarePlanes_Test_Coco_Annotations_tiled.json", {"99_ABC": 3}, 1)
    return raw


def test_prepare_coco_roles_attributes_and_scene_disjoint_val(tmp_path: Path) -> None:
    out = tmp_path / "canonical"
    RarePlanesAdapter().prepare_coco(_raw(tmp_path), out)

    payloads = {
        s: json.loads((out / s / "_annotations.coco.json").read_text())
        for s in ("train", "valid", "test")
    }
    scenes = {s: {im["scene"] for im in p["images"]} for s, p in payloads.items()}
    assert not scenes["train"] & scenes["valid"]
    assert len(payloads["train"]["images"]) + len(payloads["valid"]["images"]) == 80
    assert 8 <= len(payloads["valid"]["images"]) <= 16  # ~15% of 80, whole scenes
    assert len(payloads["test"]["images"]) == 3

    for split, payload in payloads.items():
        assert len(payload["categories"]) == 7
        assert len(payload["annotations"]) == len(payload["images"])  # bad box gone
        for a in payload["annotations"]:
            assert 0 <= a["category_id"] <= 6
            assert a["attributes"]["num_engines"] == 2.0
            assert "is_plane" not in a["attributes"]
        for im in payload["images"]:
            assert (out / split / im["file_name"]).exists()


def test_prepare_coco_split_is_deterministic(tmp_path: Path) -> None:
    raw = _raw(tmp_path)
    RarePlanesAdapter().prepare_coco(raw, tmp_path / "a")
    RarePlanesAdapter().prepare_coco(raw, tmp_path / "b")

    a = (tmp_path / "a" / "valid" / "_annotations.coco.json").read_text()
    b = (tmp_path / "b" / "valid" / "_annotations.coco.json").read_text()
    assert a == b


def test_prepare_coco_missing_annotations_raises(tmp_path: Path) -> None:
    (tmp_path / "PS-RGB_tiled").mkdir()
    with pytest.raises(FileNotFoundError, match="RarePlanes_Train"):
        RarePlanesAdapter().prepare_coco(tmp_path, tmp_path / "out")
