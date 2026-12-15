#!/usr/bin/env python3
"""Run a small sequential correctness check and save visual evidence."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import psutil

from postprocessing import (
    decode_detr,
    decode_yolov12,
    decode_yolov8_dfl,
)
from preprocessing import (
    letterbox_rgb_uint8,
    letterbox_rgb_uint8_with_timing,
    stretch_rgb_float01,
    stretch_rgb_imagenet,
)
from runtime import RKNNRuntime
from validation import validate_yolov8_runtime


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
COLORS = ((255, 80, 80), (80, 220, 255), (90, 220, 90), (255, 160, 60))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("models.json"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--images", type=Path, default=Path("smoke/images"))
    parser.add_argument("--labels", type=Path, default=Path("smoke/labels"))
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/smoke"))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--confidence", type=float, default=0.001)
    parser.add_argument("--visual-confidence", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.70)
    parser.add_argument("--max-detections", type=int, default=300)
    parser.add_argument("--core-mask", type=int, default=7)
    parser.add_argument("--model", action="append", dest="selected_models")
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def preprocess(name: str) -> Callable:
    choices = {
        "letterbox_uint8_114": lambda image, size: letterbox_rgb_uint8(
            image, size, color=114
        ),
        "stretch_float01": stretch_rgb_float01,
        "stretch_imagenet": stretch_rgb_imagenet,
    }
    try:
        return choices[name]
    except KeyError as error:
        raise ValueError(f"Unknown preprocessing adapter: {name}") from error


def preprocess_with_timing(model_config: dict) -> Callable:
    name = model_config["preprocess"]
    enhancement = model_config.get("enhancement", {"method": "baseline"})
    if name == "letterbox_uint8_114":
        return lambda image, size: letterbox_rgb_uint8_with_timing(
            image, size, color=114, enhancement=enhancement
        )
    legacy = preprocess(name)

    def wrapped(image, size):
        started = time.perf_counter_ns()
        array, transform = legacy(image, size)
        elapsed = (time.perf_counter_ns() - started) / 1e6
        return array, transform, {
            "enhancement_ms": 0.0,
            "standard_preprocess_ms": elapsed,
            "preprocess_ms": elapsed,
        }

    return wrapped


def postprocess(
    name: str,
    outputs: list[np.ndarray],
    transform,
    input_size: int,
    num_classes: int,
    confidence: float,
    nms_iou: float,
    max_detections: int,
) -> np.ndarray:
    if name == "yolov8_dfl":
        return decode_yolov8_dfl(
            outputs,
            transform,
            input_size,
            num_classes,
            confidence,
            nms_iou,
            max_detections,
        )
    if name == "yolov12":
        return decode_yolov12(
            outputs,
            transform,
            num_classes,
            confidence,
            nms_iou,
            max_detections,
        )
    if name == "detr":
        return decode_detr(
            outputs, transform, num_classes, confidence, max_detections
        )
    raise ValueError(f"Unknown post-processing adapter: {name}")


def output_summary(outputs: list[np.ndarray], names: list[str]) -> list[dict]:
    result = []
    for index, array in enumerate(outputs):
        array = np.asarray(array)
        finite = array[np.isfinite(array)]
        result.append(
            {
                "index": index,
                "name": names[index],
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "finite_fraction": float(np.isfinite(array).mean()),
                "minimum": float(finite.min()) if finite.size else None,
                "maximum": float(finite.max()) if finite.size else None,
                "mean": float(finite.mean()) if finite.size else None,
                "std": float(finite.std()) if finite.size else None,
            }
        )
    return result


def read_ground_truth(label_path: Path, width: int, height: int) -> list[dict]:
    records = []
    if not label_path.is_file():
        return records
    for line_number, raw in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw.strip():
            continue
        fields = raw.split()
        if len(fields) != 5:
            raise ValueError(f"{label_path}:{line_number}: expected five fields")
        class_id = int(fields[0])
        center_x, center_y, box_width, box_height = map(float, fields[1:])
        records.append(
            {
                "class_id": class_id,
                "bbox_xyxy": [
                    (center_x - box_width / 2) * width,
                    (center_y - box_height / 2) * height,
                    (center_x + box_width / 2) * width,
                    (center_y + box_height / 2) * height,
                ],
            }
        )
    return records


def draw_box(image, box, color, label, thickness=2):
    x1, y1, x2, y2 = [int(round(value)) for value in box]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    if label:
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
        )
        top = max(0, y1 - text_height - baseline - 4)
        cv2.rectangle(
            image, (x1, top), (x1 + text_width + 5, y1), color, cv2.FILLED
        )
        cv2.putText(
            image,
            label,
            (x1 + 2, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )


def visualize(
    image: np.ndarray,
    ground_truth: list[dict],
    predicted: np.ndarray,
    class_names: list[str],
    threshold: float,
    title: str,
) -> np.ndarray:
    canvas = image.copy()
    for record in ground_truth:
        class_id = record["class_id"]
        draw_box(
            canvas,
            record["bbox_xyxy"],
            (255, 255, 255),
            f"GT {class_names[class_id]}",
            thickness=2,
        )
    for x1, y1, x2, y2, score, class_id_value in predicted:
        if score < threshold:
            continue
        class_id = int(class_id_value)
        draw_box(
            canvas,
            (x1, y1, x2, y2),
            COLORS[class_id % len(COLORS)],
            f"{class_names[class_id]} {score:.2f}",
            thickness=2,
        )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 32), (0, 0, 0), cv2.FILLED)
    cv2.putText(
        canvas,
        title,
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def run_model(args, common: dict, model_config: dict, images: list[Path]) -> dict:
    model_path = args.models_dir / model_config["filename"]
    output_directory = args.output / model_config["id"]
    output_directory.mkdir(parents=True, exist_ok=True)
    input_size = int(common["input_size"])
    class_names = list(common["class_names"])
    prepare = preprocess_with_timing(model_config)
    process = psutil.Process(os.getpid())
    model_result = {
        "id": model_config["id"],
        "display_name": model_config["display_name"],
        "model": str(model_path.resolve()),
        "preprocess": model_config["preprocess"],
        "enhancement": model_config.get("enhancement", {"method": "baseline"}),
        "postprocess": model_config["postprocess"],
        "rss_before_load_mib": process.memory_info().rss / 1024**2,
        "images": [],
    }
    load_started = time.perf_counter_ns()
    with RKNNRuntime(args.runtime, model_path, core_mask=args.core_mask) as runtime:
        validate_yolov8_runtime(runtime, input_size)
        model_result["load_ms"] = (time.perf_counter_ns() - load_started) / 1e6
        model_result["input_attributes"] = [vars(value) for value in runtime.inputs]
        model_result["output_attributes"] = [vars(value) for value in runtime.outputs]
        first_image = cv2.imread(str(images[0]), cv2.IMREAD_COLOR)
        if first_image is None:
            raise ValueError(f"Cannot read image: {images[0]}")
        warmup_input, _, _ = prepare(first_image, input_size)
        for _ in range(max(0, args.warmup)):
            runtime.infer(warmup_input)
        model_result["rss_after_warmup_mib"] = process.memory_info().rss / 1024**2

        for image_path in images:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot read image: {image_path}")
            started = time.perf_counter_ns()
            input_array, transform, preparation_times = prepare(image, input_size)
            prepared = time.perf_counter_ns()
            outputs = runtime.infer(input_array)
            inferred = time.perf_counter_ns()
            predicted = postprocess(
                model_config["postprocess"],
                outputs,
                transform,
                input_size,
                len(class_names),
                args.confidence,
                args.nms_iou,
                args.max_detections,
            )
            processed = time.perf_counter_ns()
            ground_truth = read_ground_truth(
                args.labels / f"{image_path.stem}.txt", image.shape[1], image.shape[0]
            )
            visualization = visualize(
                image,
                ground_truth,
                predicted,
                class_names,
                args.visual_confidence,
                f"{model_config['display_name']} | {image_path.stem}",
            )
            visualization_path = output_directory / f"{image_path.stem}.jpg"
            if not cv2.imwrite(str(visualization_path), visualization):
                raise RuntimeError(f"Cannot write {visualization_path}")
            model_result["images"].append(
                {
                    "image": image_path.name,
                    "shape": list(image.shape),
                    "input_dtype": str(input_array.dtype),
                    "input_minimum": float(input_array.min()),
                    "input_maximum": float(input_array.max()),
                    "timings_ms": {
                        "enhancement": preparation_times["enhancement_ms"],
                        "standard_preprocess": preparation_times["standard_preprocess_ms"],
                        "preprocess": preparation_times["preprocess_ms"],
                        "inference": (inferred - prepared) / 1e6,
                        "postprocess": (processed - inferred) / 1e6,
                        "total": (processed - started) / 1e6,
                    },
                    "outputs": output_summary(
                        outputs, [value.name for value in runtime.outputs]
                    ),
                    "ground_truth": ground_truth,
                    "predictions": [
                        {
                            "bbox_xyxy": [float(value) for value in row[:4]],
                            "score": float(row[4]),
                            "class_id": int(row[5]),
                            "class_name": class_names[int(row[5])],
                        }
                        for row in predicted
                    ],
                    "visualization": str(visualization_path),
                }
            )
        model_result["rss_after_images_mib"] = process.memory_info().rss / 1024**2
    return model_result


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    images = sorted(
        path
        for path in args.images.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        images = images[: args.limit]
    if not images:
        raise ValueError(f"No smoke images in {args.images}")
    selected = set(args.selected_models or [])
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "runtime": str(args.runtime.resolve()),
        "input_size": int(config["input_size"]),
        "class_names": list(config["class_names"]),
        "parameters": {
            "warmup": args.warmup,
            "confidence": args.confidence,
            "visual_confidence": args.visual_confidence,
            "nms_iou": args.nms_iou,
            "max_detections": args.max_detections,
            "npu_core_mask": args.core_mask,
        },
        "models": [],
        "errors": [],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for model_config in config["models"]:
        if selected and model_config["id"] not in selected:
            continue
        try:
            report["models"].append(run_model(args, config, model_config, images))
        except Exception as error:
            report["errors"].append(
                {
                    "model": model_config["id"],
                    "type": type(error).__name__,
                    "error": str(error),
                }
            )
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    (args.output / "smoke_results.json").write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
