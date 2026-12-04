"""
MOBDrone adapter -- man-overboard detection in drone video frames.

Source: the official Zenodo release (record 5996890, CC BY 4.0)::

    images/*.PNG                       (images.zip: 126,170 annotated frames)
    annotations_5_custom_classes.json  (COCO, 5 classes)

The frames are every frame (30 fps) of 66 clips cut from 49 source videos
flown at 10-60 m. File names are ``<video>_<clip part>_<frame>.PNG``, e.g.
``DJI_0804_0001_30m_1_000000.PNG``: video ``DJI_0804_0001``, altitude tag
``30m``, clip part ``1``, frame ``000000``.

Splits follow the authors' README: every ``DJI_0804*`` frame is test
(37,604) and every ``DJI_0915*`` frame is training. There is no official
validation set, so whole source videos are held out of training (seeded)
until they cover ``_VAL_FRACTION`` of its frames. Neighbouring frames are
near-duplicates, so splitting by frame would leak.

Frames without any box (about a quarter) are kept as background images.
One annotated training frame, ``DJI_0915_0024_60m_1_000453.PNG``, is corrupt
inside the Zenodo zip (its stored bytes fail the archive's CRC-32), so frames
whose image file is missing are skipped with a warning, boxes included.
Each box keeps the upstream CVAT attributes (``track_id``, ``keyframe``:
manually drawn vs interpolated, ``occluded``) under ``attributes``.

License: CC BY 4.0 (Zenodo record metadata).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from detectionbench.datasets.base import (
    COCO_ANNOTATION_FILENAME,
    DatasetAdapter,
    DatasetSpec,
    link_image,
)
from detectionbench.datasets.registry import register

# Index i holds upstream category id i + 1.
_CLASSES = ["person", "boat", "surfboard", "wood", "life_buoy"]
_ANNOTATION_FILE = "annotations_5_custom_classes.json"
_TEST_PREFIX = "DJI_0804"
_VAL_FRACTION = 0.15
_SPLIT_SEED = 42


@register
class MOBDroneAdapter(DatasetAdapter):
    """Adapter for the MOBDrone man-overboard drone detection dataset."""

    spec = DatasetSpec(
        key="mobdrone",
        display_name="MOBDrone",
        classes=_CLASSES,
        description=(
            "MOBDrone is a man-overboard benchmark of 126,170 frames from 66 "
            "drone video clips over the sea (10-60 m altitude), with about "
            "180,000 boxes for people in the water, boats, surfboards, wood "
            "and life buoys."
        ),
        homepage="https://doi.org/10.5281/zenodo.5996890",
        citation=(
            "@inproceedings{cafarelli2022mobdrone,\n"
            "  title={MOBDrone: A Drone Video Dataset for Man OverBoard "
            "Rescue},\n"
            "  author={Cafarelli, Donato and Ciampi, Luca and Vadicamo, Lucia "
            "and Gennaro, Claudio and Berton, Andrea and Paterni, Marco and "
            "Benvenuti, Chiara and Passera, Mirko and Falchi, Fabrizio},\n"
            "  booktitle={Image Analysis and Processing -- ICIAP 2022},\n"
            "  pages={633--644},\n"
            "  year={2022},\n"
            "  publisher={Springer},\n"
            "  doi={10.1007/978-3-031-06430-2_53}\n"
            "}"
        ),
        license="CC BY 4.0 (Zenodo record 5996890).",
    )

    def prepare_coco(self, raw_dir: Path, output_dir: Path) -> None:
        """Convert the official MOBDrone release into canonical COCO."""
        image_dir = raw_dir / "images"
        ann_path = raw_dir / _ANNOTATION_FILE
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Expected {image_dir} (extracted images.zip).")
        if not ann_path.is_file():
            raise FileNotFoundError(f"Expected {ann_path}.")
        output_dir.mkdir(parents=True, exist_ok=True)

        data = json.loads(ann_path.read_text(encoding="utf-8"))
        images = data["images"]
        train_pool = [im for im in images if not _is_test(im)]
        val_videos = _pick_val_videos(train_pool)

        def split_of(im: dict[str, Any]) -> str:
            if _is_test(im):
                return "test"
            return "valid" if _video(im["file_name"]) in val_videos else "train"

        by_split: dict[str, list[dict[str, Any]]] = {
            "train": [],
            "valid": [],
            "test": [],
        }
        for im in images:
            by_split[split_of(im)].append(im)
        for split, split_images in by_split.items():
            _write_split(
                split_images, data["annotations"], image_dir, output_dir / split
            )


def _is_test(im: dict[str, Any]) -> bool:
    return str(im["file_name"]).startswith(_TEST_PREFIX)


def _clip(file_name: str) -> str:
    """``DJI_0804_0001_30m_1_000000.PNG`` -> ``DJI_0804_0001_30m_1``."""
    return file_name.rsplit("_", 1)[0]


def _video(file_name: str) -> str:
    """``DJI_0804_0001_30m_1_000000.PNG`` -> ``DJI_0804_0001`` (source video)."""
    return "_".join(file_name.split("_")[:3])


def _pick_val_videos(images: list[dict[str, Any]]) -> set[str]:
    """Hold out whole source videos until they cover ``_VAL_FRACTION`` of frames."""
    counts: dict[str, int] = {}
    for im in images:
        video = _video(im["file_name"])
        counts[video] = counts.get(video, 0) + 1
    videos = sorted(counts)
    random.Random(_SPLIT_SEED).shuffle(videos)  # noqa: S311  # nosec: B311
    target = round(len(images) * _VAL_FRACTION)
    chosen: set[str] = set()
    total = 0
    for video in videos:
        if total >= target:
            break
        chosen.add(video)
        total += counts[video]
    return chosen


def _write_split(
    split_images: list[dict[str, Any]],
    all_annotations: list[dict[str, Any]],
    image_dir: Path,
    split_output_dir: Path,
) -> None:
    """Emit one canonical COCO split, upstream attributes kept."""
    split_output_dir.mkdir(parents=True, exist_ok=True)

    images: list[dict[str, Any]] = []
    for im in sorted(split_images, key=lambda i: i["file_name"]):
        if not (image_dir / im["file_name"]).is_file():
            print(f"[{split_output_dir.name}] skipping missing image {im['file_name']}")
            continue
        link_image(image_dir / im["file_name"], split_output_dir / im["file_name"])
        images.append(
            {
                "id": int(im["id"]),
                "file_name": im["file_name"],
                "width": im["width"],
                "height": im["height"],
                "clip": _clip(im["file_name"]),
            }
        )
    image_ids = {im["id"] for im in images}

    annotations: list[dict[str, Any]] = []
    for ann in sorted(all_annotations, key=lambda a: a["id"]):
        image_id = int(ann["image_id"])
        x, y, box_width, box_height = ann["bbox"]
        if image_id not in image_ids or box_width <= 0 or box_height <= 0:
            continue
        annotations.append(
            {
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": int(ann["category_id"]) - 1,
                "bbox": [x, y, box_width, box_height],
                "area": float(box_width) * float(box_height),
                "segmentation": [],
                "iscrowd": 0,
                "attributes": dict(ann.get("attributes") or {}),
            }
        )

    payload = {
        "info": {"description": f"MOBDrone canonical COCO ({split_output_dir.name})"},
        "licenses": [
            {
                "id": 1,
                "name": "CC BY 4.0",
                "url": "https://creativecommons.org/licenses/by/4.0/",
            }
        ],
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": i, "name": name, "supercategory": "maritime"}
            for i, name in enumerate(_CLASSES)
        ],
    }
    (split_output_dir / COCO_ANNOTATION_FILENAME).write_text(
        json.dumps(payload), encoding="utf-8"
    )
    print(f"[{split_output_dir.name}] {len(images)} images, {len(annotations)} boxes")
