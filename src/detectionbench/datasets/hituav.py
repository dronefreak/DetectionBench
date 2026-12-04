"""
HIT-UAV adapter -- high-altitude infrared thermal UAV object detection.

Source: the official release (GitHub ``suojiashun/HIT-UAV-Infrared-Thermal-Dataset``,
archived on Zenodo as ``doi:10.5281/zenodo.7633120``, v1.2). The adapter reads
the axis-aligned ``normal_json`` variant::

    normal_json/{train,val,test}/*.jpg
    normal_json/annotations/{train,val,test}.json

The JSON files are COCO-like but non-standard: images use ``filename`` (not
``file_name``) and the annotation list is under ``annotation`` (singular).
Boxes are COCO ``[x, y, w, h]`` in pixels; every image is 640x512.

Upstream defines five categories: Person (0), Car (1), Bicycle (2),
OtherVehicle (3) and DontCare (4). ``DontCare`` marks regions the annotators
could not label reliably (148 boxes over all splits), so it is dropped here,
the same way VisDrone's ignored-regions pseudo-class is dropped. The
remaining four ids are kept unchanged. The official train/val/test split
(2,029 / 290 / 579 images) is used as-is.

License: CC BY 4.0 (current LICENSE file in the official GitHub repo,
changed from CC0 1.0 in February 2024; the Zenodo v1.2 archive still ships
the earlier CC0 text).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from detectionbench.datasets.base import (
    COCO_ANNOTATION_FILENAME,
    DatasetAdapter,
    DatasetSpec,
    link_image,
)
from detectionbench.datasets.registry import register

_CLASSES = ["Person", "Car", "Bicycle", "OtherVehicle"]
_DONT_CARE_CATEGORY_ID = 4

# Upstream split name -> canonical output split name.
_SPLITS = {"train": "train", "val": "valid", "test": "test"}


@register
class HITUAVAdapter(DatasetAdapter):
    """Adapter for the HIT-UAV infrared thermal UAV detection dataset."""

    spec = DatasetSpec(
        key="hituav",
        display_name="HIT-UAV",
        classes=_CLASSES,
        description=(
            "HIT-UAV is a high-altitude infrared thermal UAV detection "
            "benchmark: 2,898 thermal images (640x512) picked from 43,470 "
            "video frames flown at 60-130 m over schools, parking lots, "
            "roads and playgrounds, by day and night, with 24,751 boxes "
            "across four classes (Person, Car, Bicycle, OtherVehicle)."
        ),
        homepage="https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset",
        citation=(
            "@article{suo2023hituav,\n"
            "  title={HIT-UAV: A high-altitude infrared thermal dataset for "
            "Unmanned Aerial Vehicle-based object detection},\n"
            "  author={Suo, Jiashun and Wang, Tianyi and Zhang, Xingzhou and "
            "Chen, Haiyang and Zhou, Wei and Shi, Weisong},\n"
            "  journal={Scientific Data},\n"
            "  volume={10},\n"
            "  pages={227},\n"
            "  year={2023},\n"
            "  doi={10.1038/s41597-023-02066-6}\n"
            "}"
        ),
        license=(
            "CC BY 4.0 (official GitHub LICENSE since Feb 2024; the Zenodo "
            "v1.2 archive ships the earlier CC0 1.0 text)."
        ),
    )

    def prepare_coco(self, raw_dir: Path, output_dir: Path) -> None:
        """Convert the official HIT-UAV ``normal_json`` release into canonical COCO."""
        root = (
            raw_dir / "normal_json" if (raw_dir / "normal_json").is_dir() else raw_dir
        )
        for split in _SPLITS:
            if not (root / split).is_dir():
                raise FileNotFoundError(
                    f"Expected {root}/{split}/ (HIT-UAV normal_json)."
                )
            if not (root / "annotations" / f"{split}.json").is_file():
                raise FileNotFoundError(f"Expected {root}/annotations/{split}.json.")
        output_dir.mkdir(parents=True, exist_ok=True)

        for split, out_name in _SPLITS.items():
            data = json.loads(
                (root / "annotations" / f"{split}.json").read_text(encoding="utf-8")
            )
            _write_split(data, root / split, output_dir / out_name)


def _write_split(data: dict[str, Any], image_dir: Path, split_output_dir: Path) -> None:
    """Emit one canonical COCO split, dropping DontCare boxes."""
    split_output_dir.mkdir(parents=True, exist_ok=True)

    images: list[dict[str, Any]] = []
    for im in data["images"]:
        file_name = im.get("file_name", im.get("filename"))
        link_image(image_dir / file_name, split_output_dir / file_name)
        images.append(
            {
                "id": im["id"],
                "file_name": file_name,
                "width": im["width"],
                "height": im["height"],
            }
        )
    image_ids = {im["id"] for im in images}

    annotations: list[dict[str, Any]] = []
    for ann in data.get("annotations", data.get("annotation", [])):
        category_id = ann["category_id"]
        if category_id == _DONT_CARE_CATEGORY_ID or ann["image_id"] not in image_ids:
            continue
        x, y, box_width, box_height = ann["bbox"]
        if box_width <= 0 or box_height <= 0:
            continue
        annotations.append(
            {
                "id": len(annotations) + 1,
                "image_id": ann["image_id"],
                "category_id": category_id,
                "bbox": [x, y, box_width, box_height],
                "area": float(box_width) * float(box_height),
                "segmentation": [],
                "iscrowd": 0,
            }
        )

    payload = {
        "info": {"description": f"HIT-UAV canonical COCO ({split_output_dir.name})"},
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
            {"id": i, "name": name, "supercategory": "none"}
            for i, name in enumerate(_CLASSES)
        ],
    }
    (split_output_dir / COCO_ANNOTATION_FILENAME).write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(f"[{split_output_dir.name}] {len(images)} images, {len(annotations)} boxes")
