"""Verified decoding rules for the five exported detector families."""

from __future__ import annotations

import numpy as np

from preprocessing import Transform


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    positive = values >= 0
    result = np.empty_like(values)
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    result[~positive] = exp_values / (1.0 + exp_values)
    return result


def iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    top_left = np.maximum(box[:2], boxes[:, :2])
    bottom_right = np.minimum(box[2:], boxes[:, 2:])
    intersection_size = np.maximum(bottom_right - top_left, 0)
    intersection = intersection_size[:, 0] * intersection_size[:, 1]
    box_area = np.prod(np.maximum(box[2:] - box[:2], 0))
    areas = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)
    return intersection / np.maximum(box_area + areas - intersection, 1e-9)


def class_aware_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    threshold: float,
    max_detections: int,
) -> np.ndarray:
    if boxes.size == 0:
        return np.empty(0, dtype=np.int64)
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size and len(keep) < max_detections:
        current = int(order[0])
        keep.append(current)
        remaining = order[1:]
        overlaps = iou_one_to_many(boxes[current], boxes[remaining])
        order = remaining[
            (classes[remaining] != classes[current]) | (overlaps <= threshold)
        ]
    return np.asarray(keep, dtype=np.int64)


def detections(
    boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray
) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    classes = np.asarray(classes, dtype=np.int64).reshape(-1)
    valid = (
        np.isfinite(boxes).all(axis=1)
        & np.isfinite(scores)
        & (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
    )
    return np.column_stack((boxes[valid], scores[valid], classes[valid])).astype(
        np.float32
    )


def decode_yolov8_dfl(
    outputs: list[np.ndarray],
    transform: Transform,
    input_size: int,
    num_classes: int,
    confidence: float,
    nms_iou: float,
    max_detections: int,
) -> np.ndarray:
    if len(outputs) != 9:
        raise ValueError(f"YOLOv8 DFL expects 9 outputs, got {len(outputs)}")
    boxes_all, scores_all, classes_all = [], [], []
    for branch, grid in enumerate((input_size // 8, input_size // 16, input_size // 32)):
        regression, class_scores, _sum = [
            np.asarray(value, dtype=np.float32)
            for value in outputs[branch * 3 : branch * 3 + 3]
        ]
        expected = ((1, 64, grid, grid), (1, num_classes, grid, grid))
        if regression.shape != expected[0] or class_scores.shape != expected[1]:
            raise ValueError(
                f"Unexpected YOLOv8 branch {branch}: "
                f"{regression.shape}, {class_scores.shape}"
            )
        probabilities = class_scores[0].transpose(1, 2, 0).reshape(-1, num_classes)
        best_scores = probabilities.max(axis=1)
        selected = np.flatnonzero(best_scores >= confidence)
        if not selected.size:
            continue
        logits = regression[0].transpose(1, 2, 0).reshape(-1, 4, 16)[selected]
        logits -= logits.max(axis=2, keepdims=True)
        weights = np.exp(logits)
        distances = (
            weights * np.arange(16, dtype=np.float32).reshape(1, 1, 16)
        ).sum(axis=2) / weights.sum(axis=2)
        centers = np.column_stack((selected % grid + 0.5, selected // grid + 0.5))
        boxes = np.column_stack(
            (centers - distances[:, :2], centers + distances[:, 2:])
        ) * (input_size / grid)
        boxes_all.append(boxes)
        scores_all.append(best_scores[selected])
        classes_all.append(probabilities[selected].argmax(axis=1))
    if not boxes_all:
        return np.empty((0, 6), dtype=np.float32)
    boxes = np.concatenate(boxes_all)
    scores = np.concatenate(scores_all)
    classes = np.concatenate(classes_all)
    keep = class_aware_nms(boxes, scores, classes, nms_iou, max_detections)
    return detections(transform.restore_xyxy(boxes[keep]), scores[keep], classes[keep])


def decode_yolov12(
    outputs: list[np.ndarray],
    transform: Transform,
    num_classes: int,
    confidence: float,
    nms_iou: float,
    max_detections: int,
) -> np.ndarray:
    if len(outputs) != 1:
        raise ValueError(f"YOLOv12 expects one output, got {len(outputs)}")
    output = np.asarray(outputs[0], dtype=np.float32)
    if output.ndim != 3 or output.shape[0] != 1 or output.shape[1] != 4 + num_classes:
        raise ValueError(f"Unexpected YOLOv12 output: {output.shape}")
    values = output[0].T
    xywh = values[:, :4]
    probabilities = values[:, 4:]
    scores = probabilities.max(axis=1)
    selected = np.flatnonzero(scores >= confidence)
    if not selected.size:
        return np.empty((0, 6), dtype=np.float32)
    xywh = xywh[selected]
    boxes = np.column_stack(
        (
            xywh[:, 0] - xywh[:, 2] / 2,
            xywh[:, 1] - xywh[:, 3] / 2,
            xywh[:, 0] + xywh[:, 2] / 2,
            xywh[:, 1] + xywh[:, 3] / 2,
        )
    )
    classes = probabilities[selected].argmax(axis=1)
    scores = scores[selected]
    keep = class_aware_nms(boxes, scores, classes, nms_iou, max_detections)
    return detections(transform.restore_xyxy(boxes[keep]), scores[keep], classes[keep])


def decode_detr(
    outputs: list[np.ndarray],
    transform: Transform,
    num_classes: int,
    confidence: float,
    max_detections: int,
) -> np.ndarray:
    if len(outputs) != 2:
        raise ValueError(f"DETR decoder expects two outputs, got {len(outputs)}")
    boxes = np.asarray(outputs[0], dtype=np.float32)
    logits = np.asarray(outputs[1], dtype=np.float32)
    if boxes.shape != logits.shape or boxes.ndim != 3 or boxes.shape[0] != 1:
        raise ValueError(f"Unexpected DETR outputs: {boxes.shape}, {logits.shape}")
    if boxes.shape[2] != 4 or logits.shape[2] != num_classes:
        raise ValueError(f"Unexpected DETR class/box dimensions: {boxes.shape}")
    probabilities = sigmoid(logits[0])
    flat = probabilities.reshape(-1)
    count = min(max_detections, flat.size)
    if count == 0:
        return np.empty((0, 6), dtype=np.float32)
    candidates = np.argpartition(-flat, count - 1)[:count]
    candidates = candidates[np.argsort(-flat[candidates], kind="stable")]
    scores = flat[candidates]
    valid = scores >= confidence
    candidates = candidates[valid]
    scores = scores[valid]
    classes = candidates % num_classes
    queries = candidates // num_classes
    cxcywh = boxes[0, queries]
    input_width = transform.source_width * transform.scale_x
    input_height = transform.source_height * transform.scale_y
    xyxy = np.column_stack(
        (
            (cxcywh[:, 0] - cxcywh[:, 2] / 2) * input_width,
            (cxcywh[:, 1] - cxcywh[:, 3] / 2) * input_height,
            (cxcywh[:, 0] + cxcywh[:, 2] / 2) * input_width,
            (cxcywh[:, 1] + cxcywh[:, 3] / 2) * input_height,
        )
    )
    return detections(transform.restore_xyxy(xyxy), scores, classes)
