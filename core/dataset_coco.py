"""Convert one YOLO scenario (images/labels) to COCO without modifying it."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class CocoSplit:
    name: str
    images_dir: Path
    annotations: Path
    image_count: int
    instance_count: int


def scenario_to_coco(scenario_dir: str | Path, class_names: list[str], output_json: str | Path) -> CocoSplit:
    scenario = Path(scenario_dir).resolve()
    images_dir, labels_dir = scenario / "images", scenario / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(f"Expected images/ and labels/ in {scenario}")
    images, annotations = [], []
    annotation_id = 0
    image_paths = sorted(path for path in images_dir.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)
    for image_id, image_path in enumerate(image_paths, start=1):
        with Image.open(image_path) as image:
            width, height = image.size
        relative = image_path.relative_to(images_dir)
        images.append({"id": image_id, "file_name": relative.as_posix(), "width": width, "height": height})
        label_path = (labels_dir / relative).with_suffix(".txt")
        if not label_path.is_file():
            continue
        for line_number, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
            fields = raw.split()
            if not fields:
                continue
            if len(fields) != 5:
                raise ValueError(f"Invalid YOLO label {label_path}:{line_number}")
            class_id = int(fields[0])
            if not 0 <= class_id < len(class_names):
                raise ValueError(f"Unknown class {class_id} in {label_path}:{line_number}")
            cx, cy, bw, bh = map(float, fields[1:])
            x = max(0.0, (cx - bw / 2) * width)
            y = max(0.0, (cy - bh / 2) * height)
            w = min(float(width) - x, max(0.0, bw * width))
            h = min(float(height) - y, max(0.0, bh * height))
            if w <= 0 or h <= 0:
                continue
            annotation_id += 1
            annotations.append({"id": annotation_id, "image_id": image_id, "category_id": class_id + 1,
                                "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
    if not images:
        raise ValueError(f"No images found in {images_dir}")
    output = Path(output_json).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"info": {"description": "Railways_v3 YOLO labels converted to COCO"}, "licenses": [],
               "images": images, "annotations": annotations,
               "categories": [{"id": index + 1, "name": name, "supercategory": "object"}
                              for index, name in enumerate(class_names)]}
    output.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    return CocoSplit(scenario.name, images_dir, output, len(images), len(annotations))
