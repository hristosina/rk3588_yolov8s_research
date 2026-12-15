"""Fast structural checks shared by smoke and full benchmark runs."""

from __future__ import annotations


def validate_yolov8_runtime(runtime, input_size: int) -> None:
    if len(runtime.inputs) != 1:
        raise ValueError(f"YOLOv8 expects one RKNN input, got {len(runtime.inputs)}")
    expected = (1, input_size, input_size, 3)
    actual = tuple(runtime.inputs[0].shape)
    if actual != expected:
        raise ValueError(
            f"RKNN input shape {actual} does not match configured NHWC RGB shape {expected}"
        )
    if len(runtime.outputs) != 9:
        raise ValueError(f"YOLOv8 DFL expects 9 RKNN outputs, got {len(runtime.outputs)}")
