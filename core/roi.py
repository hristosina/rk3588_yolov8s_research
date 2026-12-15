"""Spatial train/rails relation used by experiment 04_roi."""
from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatch
from typing import Iterable


@dataclass(frozen=True)
class RoiDecision:
    match: float
    fallback: bool
    source: str
    original_score: float
    adjusted_score: float
    keep: bool


def _clip_box(box, width: float, height: float):
    x1, y1, x2, y2 = map(float, box)
    return [max(0.0, x1), max(0.0, y1), min(width, x2), min(height, y2)]


def _expand(box, width: float, height: float, cfg: dict):
    x1, y1, x2, y2 = map(float, box)
    bw, bh = max(x2 - x1, 0.0), max(y2 - y1, 0.0)
    return _clip_box([
        x1 - cfg["x_fraction"] * bw,
        y1 - cfg["top_fraction"] * bh,
        x2 + cfg["x_fraction"] * bw,
        y2 + cfg["bottom_fraction"] * bh,
    ], width, height)


def _intersection_fraction(subject, region) -> float:
    x1 = max(subject[0], region[0]); y1 = max(subject[1], region[1])
    x2 = min(subject[2], region[2]); y2 = min(subject[3], region[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = max(0.0, subject[2] - subject[0]) * max(0.0, subject[3] - subject[1])
    return intersection / area if area else 0.0


def spatial_match(train_box, regions, bottom_fraction: float) -> float:
    """Fraction of the train bottom band covered by the best expanded rail region."""
    x1, y1, x2, y2 = map(float, train_box)
    band_top = y2 - max(0.0, y2 - y1) * bottom_fraction
    band = [x1, band_top, x2, y2]
    return max((_intersection_fraction(band, region) for region in regions), default=0.0)


def _static_regions(static_rois: dict | None, scenario: str, image: str, width: int, height: int):
    if not static_rois:
        return []
    matches = []
    for item in static_rois.get("regions", []):
        if item.get("scenario", "*") not in ("*", scenario):
            continue
        if not fnmatch(image, item.get("image_pattern", "*")):
            continue
        for box in item.get("boxes_normalized_xyxy", []):
            matches.append([box[0] * width, box[1] * height, box[2] * width, box[3] * height])
    return matches


def rail_regions(record: dict, cfg: dict, static_rois: dict | None = None):
    width, height = int(record["width"]), int(record["height"])
    source_mode = cfg["rail_source"]
    rails = [d for d in record["detections"]
             if int(d["class_id"]) == int(cfg["rail_class_id"])
             and float(d["score"]) >= float(cfg["rail_confidence_threshold"])]
    rails.sort(key=lambda d: float(d["score"]), reverse=True)
    dynamic = [d["bbox_xyxy"] for d in rails[:int(cfg["max_rail_regions"])]]
    static = _static_regions(static_rois, record["scenario"], record["image"], width, height)
    ground_truth = [list(map(float, box)) for box in record.get("gt_rails_xyxy", [])]
    if source_mode == "dynamic":
        boxes, source = dynamic, "dynamic"
    elif source_mode == "static":
        boxes, source = static, "static"
    elif source_mode == "dynamic_then_static":
        boxes, source = (dynamic, "dynamic") if dynamic else (static, "static")
    elif source_mode == "ground_truth":
        boxes, source = ground_truth, "ground_truth"
    else:
        raise ValueError(f"Unknown rail_source: {source_mode}")
    return [_expand(box, width, height, cfg["rail_expansion"]) for box in boxes], source


def apply_record(record: dict, cfg: dict, mode: str, static_rois: dict | None = None):
    if mode not in {"baseline", "hard", "soft"}:
        raise ValueError(f"Unknown ROI mode: {mode}")
    regions, source = rail_regions(record, cfg, static_rois)
    fallback = not regions
    output, decisions = [], []
    for index, detection in enumerate(record["detections"]):
        item = dict(detection)
        if int(item["class_id"]) != int(cfg["train_class_id"]) or mode == "baseline":
            output.append(item)
            continue
        original = float(item["score"])
        match = spatial_match(item["bbox_xyxy"], regions, float(cfg["train_bottom_fraction"])) if regions else 1.0
        if fallback:
            adjusted, keep, action = original, True, "fallback_keep"
        elif mode == "hard":
            keep = match >= float(cfg["hard_min_match"])
            adjusted, action = original, "keep" if keep else "exclude"
        else:
            ratio = min(1.0, match / max(float(cfg["soft_full_match"]), 1e-12))
            factor = float(cfg["soft_min_factor"]) + (1.0 - float(cfg["soft_min_factor"])) * ratio ** float(cfg["soft_power"])
            adjusted, keep, action = original * factor, True, "rescore"
            item["score"] = adjusted
        item.update({"original_score": original, "roi_match": match, "roi_action": action, "roi_source": source})
        if keep:
            output.append(item)
        decisions.append({"detection_index": index, "bbox_xyxy": item["bbox_xyxy"], "original_score": original,
                          "adjusted_score": adjusted, "roi_match": match, "keep": keep,
                          "fallback": fallback, "source": source, "action": action})
    changed = dict(record); changed["detections"] = output
    return changed, decisions, regions
