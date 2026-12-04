"""
RarePlanes adapter -- aircraft detection in WorldView-3 satellite imagery.

Source: the official public release on AWS Open Data (``s3://rareplanes-public``),
real imagery only, using the authors' ready-tiled 512x512 PS-RGB product::

    PS-RGB_tiled/*.png                       (train and test tiles together)
    metadata_annotations/RarePlanes_Train_Coco_Annotations_tiled.json
    metadata_annotations/RarePlanes_Test_Coco_Annotations_tiled.json

(the ``RarePlanes_{train,test}_PS-RGB_tiled.tar.gz`` and
``metadata_annotations.tar.gz`` tarballs, extracted into one directory).

The tiled JSON files are COCO-like but have no ``category_id``: each box
carries the full RarePlanes attribute set instead (``role``/``role_id``,
engines, propulsion, wing type and position, tail fins, length, wingspan,
FAA wingspan class, truncation, airfield). Classes here are the seven
aircraft roles (``role_id`` 1-7 -> class 0-6). Every other attribute is kept
on each annotation under ``attributes``, so nothing is lost in the COCO
output; YOLO labels carry the role only.

Splits: the official test set (2,710 tiles from 66 scenes) is kept. There is
no official validation set, so whole scenes (a scene = one satellite image,
``<loc_id>_<catalog_id>``) are held out of train until they cover
``_VAL_FRACTION`` of its tiles (seeded). Tiles from one scene can overlap,
so splitting by tile would leak near-duplicates; the official train/test
split is scene-disjoint in the same way.

License: CC BY-SA 4.0 (``LICENSE.txt`` in the S3 bucket; In-Q-Tel CosmiQ
Works and AI.Reverie). Share-alike: redistributions must stay CC BY-SA 4.0.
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

# Index i holds the role with upstream ``role_id`` i + 1.
_CLASSES = [
    "Small Civil Transport/Utility",
    "Medium Civil Transport/Utility",
    "Large Civil Transport/Utility",
    "Military Transport/Utility/AWAC",
    "Military Bomber",
    "Military Fighter/Interceptor/Attack",
    "Military Trainer",
]

_ATTRIBUTE_KEYS = (
    "role",
    "num_engines",
    "propulsion",
    "canards",
    "num_tail_fins",
    "wing_position",
    "wing_type",
    "length",
    "wingspan",
    "faa_wingspan_class",
    "truncated",
    "partialDec",
    "loc_id",
    "location",
)

_ANNOTATION_FILES = {
    "train": "RarePlanes_Train_Coco_Annotations_tiled.json",
    "test": "RarePlanes_Test_Coco_Annotations_tiled.json",
}
_VAL_FRACTION = 0.15
_SPLIT_SEED = 42


@register
class RarePlanesAdapter(DatasetAdapter):
    """Adapter for the RarePlanes (real, tiled) aircraft-detection dataset."""

    spec = DatasetSpec(
        key="rareplanes",
        display_name="RarePlanes",
        classes=_CLASSES,
        description=(
            "RarePlanes (real) is a satellite aircraft-detection benchmark: "
            "8,525 512x512 tiles cut from 253 Maxar WorldView-3 scenes over "
            "112 airfields, with 25,205 aircraft boxes labelled by role "
            "(seven civil and military classes) and fine-grained attributes "
            "such as engine count, wing type and wingspan."
        ),
        homepage="https://registry.opendata.aws/rareplanes/",
        citation=(
            "@inproceedings{shermeyer2021rareplanes,\n"
            "  title={RarePlanes: Synthetic Data Takes Flight},\n"
            "  author={Shermeyer, Jacob and Hossler, Thomas and Van Etten, "
            "Adam and Hogan, Daniel and Lewis, Ryan and Kim, Daeil},\n"
            "  booktitle={Proceedings of the IEEE/CVF Winter Conference on "
            "Applications of Computer Vision (WACV)},\n"
            "  pages={207--217},\n"
            "  year={2021},\n"
            "  doi={10.1109/WACV48630.2021.00025}\n"
            "}"
        ),
        license=(
            "CC BY-SA 4.0 (LICENSE.txt in s3://rareplanes-public) -- "
            "share-alike; keep any mirror under CC BY-SA 4.0."
        ),
    )

    def prepare_coco(self, raw_dir: Path, output_dir: Path) -> None:
        """Convert the official tiled RarePlanes release into canonical COCO."""
        image_dir = raw_dir / "PS-RGB_tiled"
        meta_dir = raw_dir / "metadata_annotations"
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Expected {image_dir} (PS-RGB tiles).")
        for name in _ANNOTATION_FILES.values():
            if not (meta_dir / name).is_file():
                raise FileNotFoundError(f"Expected {meta_dir / name}.")
        output_dir.mkdir(parents=True, exist_ok=True)

        train = _load(meta_dir / _ANNOTATION_FILES["train"])
        test = _load(meta_dir / _ANNOTATION_FILES["test"])
        val_scenes = _pick_val_scenes(train["images"])

        def in_val(im: dict[str, Any]) -> bool:
            return _scene(im["file_name"]) in val_scenes

        splits = {
            "train": _subset(train, lambda im: not in_val(im)),
            "valid": _subset(train, in_val),
            "test": test,
        }
        for split, data in splits.items():
            _write_split(data, image_dir, output_dir / split)


def _load(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"images": data["images"], "annotations": data["annotations"]}


def _scene(file_name: str) -> str:
    """``<loc_id>_<catalog_id>_tile_<n>.png`` -> ``<loc_id>_<catalog_id>``."""
    return file_name.rsplit("_tile_", 1)[0]


def _pick_val_scenes(images: list[dict[str, Any]]) -> set[str]:
    """Hold out whole scenes until they cover ``_VAL_FRACTION`` of the tiles."""
    counts: dict[str, int] = {}
    for im in images:
        scene = _scene(im["file_name"])
        counts[scene] = counts.get(scene, 0) + 1
    scenes = sorted(counts)
    random.Random(_SPLIT_SEED).shuffle(scenes)  # noqa: S311  # nosec: B311
    target = round(len(images) * _VAL_FRACTION)
    chosen: set[str] = set()
    total = 0
    for scene in scenes:
        if total >= target:
            break
        chosen.add(scene)
        total += counts[scene]
    return chosen


def _subset(data: dict[str, Any], keep: Any) -> dict[str, Any]:
    images = [im for im in data["images"] if keep(im)]
    ids = {im["id"] for im in images}
    annotations = [a for a in data["annotations"] if int(a["image_id"]) in ids]
    return {"images": images, "annotations": annotations}


def _write_split(data: dict[str, Any], image_dir: Path, split_output_dir: Path) -> None:
    """Emit one canonical COCO split, role -> class, attributes kept."""
    split_output_dir.mkdir(parents=True, exist_ok=True)

    images: list[dict[str, Any]] = []
    for im in sorted(data["images"], key=lambda i: i["file_name"]):
        link_image(image_dir / im["file_name"], split_output_dir / im["file_name"])
        images.append(
            {
                "id": int(im["id"]),
                "file_name": im["file_name"],
                "width": im["width"],
                "height": im["height"],
                "scene": _scene(im["file_name"]),
            }
        )
    image_ids = {im["id"] for im in images}

    annotations: list[dict[str, Any]] = []
    for ann in sorted(data["annotations"], key=lambda a: a["id"]):
        image_id = int(ann["image_id"])
        x, y, box_width, box_height = ann["bbox"]
        if image_id not in image_ids or box_width <= 0 or box_height <= 0:
            continue
        annotations.append(
            {
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": int(ann["role_id"]) - 1,
                "bbox": [x, y, box_width, box_height],
                "area": float(box_width) * float(box_height),
                "segmentation": [],
                "iscrowd": 0,
                "attributes": {k: ann[k] for k in _ATTRIBUTE_KEYS if k in ann},
            }
        )

    payload = {
        "info": {"description": f"RarePlanes canonical COCO ({split_output_dir.name})"},
        "licenses": [
            {
                "id": 1,
                "name": "CC BY-SA 4.0",
                "url": "https://creativecommons.org/licenses/by-sa/4.0/",
            }
        ],
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": i, "name": name, "supercategory": "aircraft"}
            for i, name in enumerate(_CLASSES)
        ],
    }
    (split_output_dir / COCO_ANNOTATION_FILENAME).write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(f"[{split_output_dir.name}] {len(images)} images, {len(annotations)} boxes")
