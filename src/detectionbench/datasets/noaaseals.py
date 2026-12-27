"""
NOAA Arctic Seals 2019 adapter -- ice seals in aerial RGB survey imagery.

Source: LILA BC (``gs://public-datasets-lila/noaa-kotz``, CDLA-Permissive-1.0)::

    surv_test_kamera_detections_20210212_full_paths.csv
    Images/fl04/CENT/test_kotz_2019_fl04_C_20190510_000310.667291_rgb.jpg
    ...

Each CSV row is one seal with a box on the RGB image (6576x4384) and, mostly,
the matching box on the 640x512 thermal image. Per NOAA, a detector was run on
the RGB images, every detection scoring above 0.5 was reviewed by hand, and
seals it missed were added during that review.

Only the RGB images that carry at least one box are used (4,113 of 44,185:
the full RGB set is 1.7 TB); the thermal images are not used. Boxes use
``rgb_left/right`` and ``rgb_bottom`` (the smaller y) / ``rgb_top`` (the
larger y), are clipped to the image, and keep ``detection_id``,
``detection_score`` and the thermal box under ``attributes``.

There is no official split. Consecutive frames of a flight overlap, so the
split is by flight: train = fl04 + fl06, valid = fl05, test = fl07.

License: CDLA-Permissive-1.0 (LILA dataset page).
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from detectionbench.datasets.base import (
    COCO_ANNOTATION_FILENAME,
    DatasetAdapter,
    DatasetSpec,
    link_image,
)
from detectionbench.datasets.registry import register

_CLASSES = [
    "ringed_seal",
    "bearded_seal",
    "unknown_seal",
    "ringed_pup",
    "bearded_pup",
    "unknown_pup",
]
_CSV = "surv_test_kamera_detections_20210212_full_paths.csv"
_SPLIT_OF_FLIGHT = {"fl04": "train", "fl06": "train", "fl05": "valid", "fl07": "test"}


@register
class NOAASealsAdapter(DatasetAdapter):
    """Adapter for the NOAA Arctic Seals 2019 aerial ice-seal dataset."""

    spec = DatasetSpec(
        key="noaaseals",
        display_name="NOAA Arctic Seals 2019",
        classes=_CLASSES,
        description=(
            "NOAA Arctic Seals 2019 holds aerial survey images of sea ice off "
            "Kotzebue, Alaska, from four 2019 NOAA test flights, with about "
            "14,000 boxes on ringed and bearded seals and their pups. This "
            "version uses the 4,113 colour images (6576x4384) that contain seals."
        ),
        homepage="https://lila.science/datasets/noaa-arctic-seals-2019/",
        citation=(
            "@misc{afsc2021arcticseals,\n"
            "  title={A Dataset for Machine Learning Algorithm Development},\n"
            "  author={{Alaska Fisheries Science Center}},\n"
            "  year={2021},\n"
            "  howpublished={\\url{https://www.fisheries.noaa.gov/inport/item/63322}}\n"
            "}"
        ),
        license="CDLA-Permissive-1.0 (LILA BC dataset page).",
    )

    def prepare_coco(self, raw_dir: Path, output_dir: Path) -> None:
        """Convert the LILA CSV + RGB images into canonical COCO, split by flight."""
        csv_path = raw_dir / _CSV
        if not csv_path.is_file():
            raise FileNotFoundError(f"Expected {csv_path}.")
        output_dir.mkdir(parents=True, exist_ok=True)

        rows_by_image: dict[str, list[dict[str, str]]] = defaultdict(list)
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows_by_image[row["rgb_image_path"]].append(row)

        by_split: dict[str, list[str]] = {"train": [], "valid": [], "test": []}
        for rel in sorted(rows_by_image):
            flight = rows_by_image[rel][0]["flight"]
            if flight not in _SPLIT_OF_FLIGHT:
                raise ValueError(f"Unexpected flight {flight!r} for {rel}.")
            by_split[_SPLIT_OF_FLIGHT[flight]].append(rel)

        for split, rels in by_split.items():
            _write_split(rels, rows_by_image, raw_dir, output_dir / split)


def _ir_box(row: dict[str, str]) -> list[float] | None:
    """Thermal-image box as COCO ``[x, y, w, h]``, or None when it is missing."""
    values = [row[k] for k in ("ir_left", "ir_right", "ir_top", "ir_bottom")]
    if any(v == "" for v in values):
        return None
    left, right, top, bottom = (float(v) for v in values)
    return [min(left, right), min(top, bottom), abs(right - left), abs(top - bottom)]


def _write_split(
    rels: list[str],
    rows_by_image: dict[str, list[dict[str, str]]],
    raw_dir: Path,
    split_output_dir: Path,
) -> None:
    """Emit one canonical COCO split."""
    split_output_dir.mkdir(parents=True, exist_ok=True)
    class_id = {name: i for i, name in enumerate(_CLASSES)}

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for image_id, rel in enumerate(rels, start=1):
        src = raw_dir / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing image {src}.")
        with Image.open(src) as im:
            width, height = im.size
        name = Path(rel).name
        link_image(src, split_output_dir / name)
        first = rows_by_image[rel][0]
        images.append(
            {
                "id": image_id,
                "file_name": name,
                "width": width,
                "height": height,
                "flight": first["flight"],
                "camera_view": first["camera_view"],
                "dt": first["dt"],
            }
        )
        for row in rows_by_image[rel]:
            xs = (float(row["rgb_left"]), float(row["rgb_right"]))
            ys = (float(row["rgb_top"]), float(row["rgb_bottom"]))
            x0, x1 = max(0.0, min(xs)), min(float(width), max(xs))
            y0, y1 = max(0.0, min(ys)), min(float(height), max(ys))
            if x1 <= x0 or y1 <= y0:
                continue
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": class_id[row["detection_type"]],
                    "bbox": [x0, y0, x1 - x0, y1 - y0],
                    "area": (x1 - x0) * (y1 - y0),
                    "segmentation": [],
                    "iscrowd": 0,
                    "attributes": {
                        "detection_id": row["detection_id"],
                        "detection_score": float(row["detection_score"]),
                        "ir_image_name": row["ir_image_name"] or None,
                        "ir_bbox": _ir_box(row),
                    },
                }
            )

    title = f"NOAA Arctic Seals 2019 canonical COCO ({split_output_dir.name})"
    payload = {
        "info": {"description": title},
        "licenses": [
            {
                "id": 1,
                "name": "CDLA-Permissive-1.0",
                "url": "https://cdla.io/permissive-1-0/",
            }
        ],
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": i, "name": name, "supercategory": "seal"}
            for i, name in enumerate(_CLASSES)
        ],
    }
    (split_output_dir / COCO_ANNOTATION_FILENAME).write_text(
        json.dumps(payload), encoding="utf-8"
    )
    print(f"[{split_output_dir.name}] {len(images)} images, {len(annotations)} boxes")
