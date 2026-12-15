#!/usr/bin/env python3
"""Fast synthetic shape/coordinate check; it does not load an RKNN model."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from postprocessing import decode_yolov8_dfl
from preprocessing import Transform

def main() -> int:
    transform = Transform(1280, 720, 0.5, 0.5, left=0, top=140)
    for size in (512, 640, 768):
        outputs = []
        for grid in (size // 8, size // 16, size // 32):
            regression = np.zeros((1, 64, grid, grid), dtype=np.float32)
            scores = np.zeros((1, 4, grid, grid), dtype=np.float32)
            scores[0, 2, grid // 2, grid // 2] = 0.9
            outputs.extend((regression, scores, np.zeros((1, 1, grid, grid), dtype=np.float32)))
        detections = decode_yolov8_dfl(outputs, transform, size, 4, 0.5, 0.7, 300)
        if detections.shape != (3, 6) or not np.isfinite(detections).all():
            raise AssertionError(f"Unexpected result for {size}: {detections.shape}")
        if np.any(detections[:, :4] < 0) or np.any(detections[:, [0, 2]] > 1280) or np.any(detections[:, [1, 3]] > 720):
            raise AssertionError(f"Coordinates were not restored/clipped for {size}")
        print(f"DFL synthetic check {size}x{size}: OK ({len(detections)} detections)")
    return 0
if __name__ == "__main__": raise SystemExit(main())
