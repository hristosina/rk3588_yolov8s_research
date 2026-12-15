#!/usr/bin/env python3
"""Evaluate RKNN JSONL predictions with the existing YOLO-to-COCO bridge."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from dataset_coco import scenario_to_coco


CLASS_NAMES = ["person", "rails", "train", "vehicle"]


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-detections", type=int, default=300)
    return parser.parse_args()


def read_predictions(path: Path) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, start=1):
            if not raw.strip():
                continue
            record = json.loads(raw)
            if not all(key in record for key in ("scenario", "image", "detections")):
                raise ValueError(f"{path}:{line_number}: incomplete prediction record")
            grouped.setdefault(record["scenario"], []).append(record)
    return grouped


def coco_prediction(image_id: int, detection: dict) -> dict:
    x1, y1, x2, y2 = map(float, detection["bbox_xyxy"])
    return {
        "image_id": image_id,
        "category_id": int(detection["class_id"]) + 1,
        "bbox": [x1, y1, x2 - x1, y2 - y1],
        "score": float(detection["score"]),
    }


def evaluate(annotation_path: Path, predictions: list[dict], max_detections: int) -> tuple[dict, list[dict]]:
    ground_truth = COCO(str(annotation_path))
    if predictions:
        detections = ground_truth.loadRes(predictions)
    else:
        detections = COCO()
        detections.dataset = {
            "images": ground_truth.dataset["images"],
            "categories": ground_truth.dataset["categories"],
            "annotations": [],
        }
        detections.createIndex()
    evaluator = COCOeval(ground_truth, detections, "bbox")
    evaluator.params.maxDets = [1, 100, max_detections]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    precision = evaluator.eval["precision"][:, :, :, 0, -1]
    recall_axis = np.asarray(evaluator.params.recThrs, dtype=np.float64)
    classes, curve_rows, class_curves = [], [], []
    for class_index, class_name in enumerate(CLASS_NAMES):
        all_iou = precision[:, :, class_index]
        at_50 = all_iou[0]
        valid_all = all_iou[all_iou >= 0]
        valid_50 = at_50[at_50 >= 0]
        curve = np.where(at_50 >= 0, at_50, np.nan)
        if valid_50.size:
            f1 = 2 * curve * recall_axis / np.maximum(curve + recall_axis, 1e-12)
            best = int(np.nanargmax(f1))
            point_precision, point_recall = float(curve[best]), float(recall_axis[best])
            class_curves.append(curve)
        else:
            point_precision = point_recall = 0.0
        classes.append({
            "class_id": class_index,
            "class_name": class_name,
            "precision_at_best_f1_iou50": point_precision,
            "recall_at_best_f1_iou50": point_recall,
            "ap50": float(valid_50.mean()) if valid_50.size else 0.0,
            "ap50_95": float(valid_all.mean()) if valid_all.size else 0.0,
        })
        for recall, value in zip(recall_axis, curve):
            curve_rows.append({
                "class_id": class_index, "class_name": class_name,
                "recall": float(recall),
                "precision": None if np.isnan(value) else float(value),
            })
    mean_curve = np.nanmean(np.vstack(class_curves), axis=0) if class_curves else np.zeros_like(recall_axis)
    f1 = 2 * mean_curve * recall_axis / np.maximum(mean_curve + recall_axis, 1e-12)
    best = int(np.nanargmax(f1)) if np.isfinite(f1).any() else 0
    valid_all = precision[precision >= 0]
    valid_50 = precision[0][precision[0] >= 0]
    summary = {
        "images": len(ground_truth.dataset["images"]),
        "annotations": len(ground_truth.dataset["annotations"]),
        "predictions": len(predictions),
        "precision_at_best_macro_f1_iou50": float(mean_curve[best]) if mean_curve.size else 0.0,
        "recall_at_best_macro_f1_iou50": float(recall_axis[best]) if recall_axis.size else 0.0,
        "map50": float(valid_50.mean()) if valid_50.size else 0.0,
        "map50_95": float(valid_all.mean()) if valid_all.size else 0.0,
        "max_detections": max_detections,
        "classes": classes,
    }
    for recall, value in zip(recall_axis, mean_curve):
        curve_rows.append({
            "class_id": -1, "class_name": "all_classes_macro",
            "recall": float(recall), "precision": float(value),
        })
    return summary, curve_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = arguments()
    args.output.mkdir(parents=True, exist_ok=False)
    grouped = read_predictions(args.predictions)
    scenario_results, metric_rows, class_rows, curve_rows = [], [], [], []
    merged = {"images": [], "annotations": [], "categories": []}
    merged_predictions: list[dict] = []
    next_image_id = next_annotation_id = 1
    for scenario_index, scenario in enumerate(sorted(grouped), start=1):
        scenario_dir = args.dataset / scenario
        ground_truth_path = args.output / f"{scenario_index:02d}_{scenario}_ground_truth.json"
        split = scenario_to_coco(scenario_dir, CLASS_NAMES, ground_truth_path)
        ground_truth = json.loads(ground_truth_path.read_text(encoding="utf-8"))
        if not merged["categories"]:
            merged["categories"] = ground_truth["categories"]
        image_by_name = {Path(item["file_name"]).name: item["id"] for item in ground_truth["images"]}
        predictions = []
        for record in grouped[scenario]:
            try:
                image_id = image_by_name[record["image"]]
            except KeyError as error:
                raise ValueError(f"Prediction image is absent from {scenario}: {record['image']}") from error
            predictions.extend(coco_prediction(image_id, item) for item in record["detections"])
        prediction_path = args.output / f"{scenario_index:02d}_{scenario}_predictions.json"
        prediction_path.write_text(json.dumps(predictions, ensure_ascii=False) + "\n", encoding="utf-8")
        summary, curves = evaluate(ground_truth_path, predictions, args.max_detections)
        summary["scenario"] = scenario
        scenario_results.append(summary)
        metric_rows.append({key: summary[key] for key in (
            "scenario", "images", "annotations", "predictions",
            "precision_at_best_macro_f1_iou50", "recall_at_best_macro_f1_iou50",
            "map50", "map50_95", "max_detections",
        )})
        class_rows.extend({"scenario": scenario, **item} for item in summary["classes"])
        curve_rows.extend({"scenario": scenario, **item} for item in curves)

        image_remap = {}
        for image in ground_truth["images"]:
            new_image = dict(image)
            new_image["id"] = next_image_id
            new_image["scenario"] = scenario
            new_image["file_name"] = f"{scenario}/{image['file_name']}"
            image_remap[image["id"]] = next_image_id
            merged["images"].append(new_image)
            next_image_id += 1
        for annotation in ground_truth["annotations"]:
            new_annotation = dict(annotation)
            new_annotation["id"] = next_annotation_id
            new_annotation["image_id"] = image_remap[annotation["image_id"]]
            merged["annotations"].append(new_annotation)
            next_annotation_id += 1
        for prediction in predictions:
            merged_prediction = dict(prediction)
            merged_prediction["image_id"] = image_remap[prediction["image_id"]]
            merged_predictions.append(merged_prediction)

    merged_ground_truth_path = args.output / "combined_ground_truth.json"
    merged_prediction_path = args.output / "combined_predictions.json"
    merged_ground_truth_path.write_text(json.dumps(merged, ensure_ascii=False) + "\n", encoding="utf-8")
    merged_prediction_path.write_text(json.dumps(merged_predictions, ensure_ascii=False) + "\n", encoding="utf-8")
    combined, combined_curves = evaluate(merged_ground_truth_path, merged_predictions, args.max_detections)
    combined["scenario"] = "combined"
    metric_rows.append({key: combined[key] for key in (
        "scenario", "images", "annotations", "predictions",
        "precision_at_best_macro_f1_iou50", "recall_at_best_macro_f1_iou50",
        "map50", "map50_95", "max_detections",
    )})
    class_rows.extend({"scenario": "combined", **item} for item in combined["classes"])
    curve_rows.extend({"scenario": "combined", **item} for item in combined_curves)
    result = {
        "method": {
            "evaluator": "pycocotools COCOeval",
            "iou_thresholds": "0.50:0.05:0.95",
            "recall_points": 101,
            "area": "all",
            "max_detections": args.max_detections,
            "working_precision_recall": "maximum macro-F1 point on interpolated IoU=0.50 PR curve",
            "class_order": CLASS_NAMES,
        },
        "scenarios": scenario_results,
        "combined": combined,
    }
    (args.output / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(args.output / "metrics_summary.csv", metric_rows)
    write_csv(args.output / "class_metrics.csv", class_rows)
    group_rows = []
    for scenario in sorted({row["scenario"] for row in class_rows}):
        scenario_classes = [row for row in class_rows if row["scenario"] == scenario]
        for group_name, names in (("all_classes", set(CLASS_NAMES)),
                                  ("moving_objects_no_rails", {"person", "train", "vehicle"})):
            selected = [row for row in scenario_classes if row["class_name"] in names]
            selected_curves = [row for row in curve_rows
                               if row["scenario"] == scenario and row["class_name"] in names]
            by_recall: dict[float, list[float]] = {}
            for row in selected_curves:
                if row["precision"] is not None:
                    by_recall.setdefault(float(row["recall"]), []).append(float(row["precision"]))
            mean_curve = [(recall, float(np.mean(values))) for recall, values in sorted(by_recall.items())]
            best_precision = best_recall = best_f1 = 0.0
            for recall, precision_value in mean_curve:
                f1 = 2 * precision_value * recall / max(precision_value + recall, 1e-12)
                if f1 > best_f1:
                    best_precision, best_recall, best_f1 = precision_value, recall, f1
            group_rows.append({
                "scenario": scenario, "group": group_name,
                "precision_at_best_f1_iou50": best_precision,
                "recall_at_best_f1_iou50": best_recall,
                "map50": float(np.mean([row["ap50"] for row in selected])),
                "map50_95": float(np.mean([row["ap50_95"] for row in selected])),
            })
    write_csv(args.output / "pr_curves.csv", curve_rows)
    write_csv(args.output / "group_metrics.csv", group_rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
