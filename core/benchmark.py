#!/usr/bin/env python3
"""Sequential, resumable-by-run RKNN benchmark for one model at a time."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import statistics
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import psutil

from runtime import RKNNRuntime
from smoke_test import IMAGE_EXTENSIONS, postprocess, preprocess_with_timing
from validation import validate_yolov8_runtime


NPU_LOAD = Path("/sys/class/devfreq/fdab0000.npu/load")
NPU_FREQUENCY = Path("/sys/class/devfreq/fdab0000.npu/cur_freq")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def percentile(values: list[float], value: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), value))


def statistics_record(values: list[float]) -> dict:
    if not values:
        return {key: None for key in ("count", "mean", "median", "std", "min", "max", "p90", "p95", "p99")}
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "std": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
        "p90": percentile(values, 90),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
    }


class ResourceSampler:
    def __init__(self, process: psutil.Process, interval: float = 0.2) -> None:
        self.process = process
        self.interval = interval
        self.started_ns = 0
        self.samples: list[dict] = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="resource-sampler", daemon=True)

    @staticmethod
    def _read(path: Path) -> str | None:
        try:
            return path.read_text(encoding="ascii").strip()
        except OSError:
            return None

    def _run(self) -> None:
        self.process.cpu_percent(None)
        psutil.cpu_percent(None)
        pattern = re.compile(r"^(\d+)@(\d+)Hz$")
        while not self.stop_event.wait(self.interval):
            load_text = self._read(NPU_LOAD)
            match = pattern.match(load_text or "")
            self.samples.append(
                {
                    "elapsed_ms": (time.perf_counter_ns() - self.started_ns) / 1e6,
                    "rss_mib": self.process.memory_info().rss / 1024**2,
                    "process_cpu_percent": self.process.cpu_percent(None),
                    "system_cpu_percent": psutil.cpu_percent(None),
                    "npu_devfreq_load_raw": float(match.group(1)) if match else None,
                    "npu_frequency_hz": int(match.group(2)) if match else (
                        int(self._read(NPU_FREQUENCY)) if self._read(NPU_FREQUENCY) else None
                    ),
                }
            )

    def __enter__(self) -> "ResourceSampler":
        self.started_ns = time.perf_counter_ns()
        self.thread.start()
        return self

    def __exit__(self, *_args) -> None:
        self.stop_event.set()
        self.thread.join(timeout=max(2.0, self.interval * 3))


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("models.json"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--quality-confidence", type=float, default=0.001)
    parser.add_argument("--performance-confidence", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.70)
    parser.add_argument("--max-detections", type=int, default=300)
    parser.add_argument("--sample-interval", type=float, default=0.2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--core-mask", type=int, default=7)
    parser.add_argument("--progress-every", type=int, default=100)
    return parser.parse_args()


def discover(dataset: Path, limit: int | None) -> list[tuple[str, Path]]:
    records: list[tuple[str, Path]] = []
    for scenario_dir in sorted(path for path in dataset.iterdir() if path.is_dir()):
        image_dir = scenario_dir / "images"
        if not image_dir.is_dir():
            continue
        for image in sorted(image_dir.iterdir()):
            if image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS:
                records.append((scenario_dir.name, image))
                if limit is not None and len(records) >= limit:
                    return records
    if not records:
        raise ValueError(f"No scenario images found in {dataset}")
    return records


def detection_records(predicted: np.ndarray, class_names: list[str]) -> list[dict]:
    return [
        {
            "bbox_xyxy": [float(value) for value in row[:4]],
            "score": float(row[4]),
            "class_id": int(row[5]),
            "class_name": class_names[int(row[5])],
        }
        for row in predicted
    ]


def write_resources(path: Path, samples: list[dict]) -> None:
    fields = [
        "elapsed_ms", "rss_mib", "process_cpu_percent", "system_cpu_percent",
        "npu_devfreq_load_raw", "npu_frequency_hz",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(samples)


def main() -> int:
    args = arguments()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    candidates = [item for item in config["models"] if item["id"] == args.model]
    if len(candidates) != 1:
        raise ValueError(f"Unknown or duplicate model id: {args.model}")
    model_config = candidates[0]
    model_path = args.models_dir / model_config["filename"]
    images = discover(args.dataset, args.limit)
    args.output.mkdir(parents=True, exist_ok=False)
    timings_path = args.output / "timings.csv"
    predictions_path = args.output / "predictions.jsonl"
    manifest_path = args.output / "manifest.json"
    resources_path = args.output / "resource_samples.csv"
    process = psutil.Process(os.getpid())
    class_names = list(config["class_names"])
    input_size = int(config["input_size"])
    prepare = preprocess_with_timing(model_config)
    manifest = {
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "model": model_config,
        "enhancement": model_config.get("enhancement", {"method": "baseline"}),
        "model_path": str(model_path.resolve()),
        "model_size_bytes": model_path.stat().st_size,
        "model_sha256": sha256(model_path),
        "runtime_path": str(args.runtime.resolve()),
        "runtime_sha256": sha256(args.runtime),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {"numpy": np.__version__, "opencv": cv2.__version__, "psutil": psutil.__version__},
        "dataset": str(args.dataset.resolve()),
        "image_count": len(images),
        "class_names": class_names,
        "parameters": {
            "input_size": input_size,
            "warmup": args.warmup,
            "quality_confidence": args.quality_confidence,
            "performance_confidence": args.performance_confidence,
            "nms_iou": args.nms_iou,
            "max_detections": args.max_detections,
            "npu_core_mask": args.core_mask,
            "resource_sample_interval_seconds": args.sample_interval,
            "image_decode_in_timing": False,
            "npu_utilization_available": False,
            "npu_counter_note": (
                "debugfs rknpu/load is unreadable; devfreq load is stored as a raw "
                "diagnostic value and must not be interpreted as utilization because "
                "the board reports 100 even while idle"
            ),
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    timing_fields = [
        "index", "scenario", "image", "width", "height", "enhancement_ms",
        "standard_preprocess_ms", "preprocess_ms",
        "inference_ms", "postprocess_performance_ms", "postprocess_quality_ms",
        "total_performance_ms", "performance_detections", "quality_detections", "rss_mib",
    ]
    timer_rows: list[dict] = []
    sampler: ResourceSampler | None = None
    try:
        first = cv2.imread(str(images[0][1]), cv2.IMREAD_COLOR)
        if first is None:
            raise ValueError(f"Cannot decode {images[0][1]}")
        warmup_input, _, _ = prepare(first, input_size)
        rss_before_load = process.memory_info().rss / 1024**2
        load_started = time.perf_counter_ns()
        with RKNNRuntime(args.runtime, model_path, core_mask=args.core_mask) as runtime:
            manifest["load_ms"] = (time.perf_counter_ns() - load_started) / 1e6
            manifest["rss_before_load_mib"] = rss_before_load
            manifest["input_attributes"] = [vars(value) for value in runtime.inputs]
            manifest["output_attributes"] = [vars(value) for value in runtime.outputs]
            validate_yolov8_runtime(runtime, input_size)
            for _ in range(max(0, args.warmup)):
                runtime.infer(warmup_input)
            manifest["rss_after_warmup_mib"] = process.memory_info().rss / 1024**2
            run_started = time.perf_counter_ns()
            with ResourceSampler(process, args.sample_interval) as sampler:
                with timings_path.open("w", newline="", encoding="utf-8") as timing_stream, predictions_path.open("w", encoding="utf-8") as prediction_stream:
                    writer = csv.DictWriter(timing_stream, fieldnames=timing_fields)
                    writer.writeheader()
                    for index, (scenario, image_path) in enumerate(images):
                        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                        if image is None:
                            raise ValueError(f"Cannot decode {image_path}")
                        started = time.perf_counter_ns()
                        input_array, transform, preparation_times = prepare(image, input_size)
                        prepared = time.perf_counter_ns()
                        outputs = runtime.infer(input_array)
                        inferred = time.perf_counter_ns()
                        performance = postprocess(
                            model_config["postprocess"], outputs, transform, input_size,
                            len(class_names), args.performance_confidence, args.nms_iou,
                            args.max_detections,
                        )
                        performance_done = time.perf_counter_ns()
                        quality = postprocess(
                            model_config["postprocess"], outputs, transform, input_size,
                            len(class_names), args.quality_confidence, args.nms_iou,
                            args.max_detections,
                        )
                        quality_done = time.perf_counter_ns()
                        height, width = image.shape[:2]
                        row = {
                            "index": index, "scenario": scenario, "image": image_path.name,
                            "width": width, "height": height,
                            "enhancement_ms": preparation_times["enhancement_ms"],
                            "standard_preprocess_ms": preparation_times["standard_preprocess_ms"],
                            "preprocess_ms": preparation_times["preprocess_ms"],
                            "inference_ms": (inferred - prepared) / 1e6,
                            "postprocess_performance_ms": (performance_done - inferred) / 1e6,
                            "postprocess_quality_ms": (quality_done - performance_done) / 1e6,
                            "total_performance_ms": (performance_done - started) / 1e6,
                            "performance_detections": len(performance),
                            "quality_detections": len(quality),
                            "rss_mib": process.memory_info().rss / 1024**2,
                        }
                        writer.writerow(row)
                        timing_stream.flush()
                        timer_rows.append(row)
                        prediction_stream.write(json.dumps({
                            "index": index, "scenario": scenario,
                            "image": image_path.name, "width": width, "height": height,
                            "detections": detection_records(quality, class_names),
                        }, ensure_ascii=False) + "\n")
                        prediction_stream.flush()
                        processed = index + 1
                        if processed % max(1, args.progress_every) == 0 or processed == len(images):
                            elapsed_seconds = (time.perf_counter_ns() - run_started) / 1e9
                            rate = processed / elapsed_seconds if elapsed_seconds else 0.0
                            remaining_seconds = (
                                (len(images) - processed) / rate if rate else None
                            )
                            print(
                                f"PROGRESS model={args.model} images={processed}/{len(images)} "
                                f"scenario={scenario} rate={rate:.3f}_img_s "
                                f"eta_s={remaining_seconds:.0f}",
                                flush=True,
                            )
            manifest["measured_wall_ms"] = (time.perf_counter_ns() - run_started) / 1e6
        write_resources(resources_path, sampler.samples if sampler else [])
        metrics = {}
        for key in ("enhancement_ms", "standard_preprocess_ms", "preprocess_ms", "inference_ms", "postprocess_performance_ms", "postprocess_quality_ms", "total_performance_ms", "rss_mib"):
            metrics[key] = statistics_record([float(row[key]) for row in timer_rows])
        total_mean = metrics["total_performance_ms"]["mean"]
        manifest["summary"] = metrics
        manifest["summary"]["fps_from_mean_total"] = 1000.0 / total_mean if total_mean else None
        manifest["summary"]["sequential_throughput_fps"] = len(timer_rows) * 1000.0 / manifest["measured_wall_ms"]
        if sampler and sampler.samples:
            for key in ("process_cpu_percent", "system_cpu_percent", "npu_devfreq_load_raw", "npu_frequency_hz"):
                values = [float(item[key]) for item in sampler.samples if item[key] is not None]
                manifest["summary"][key] = statistics_record(values)
        manifest["status"] = "complete"
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0
    except BaseException as error:
        if sampler is not None:
            write_resources(resources_path, sampler.samples)
        manifest["status"] = "failed"
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest["processed_images"] = len(timer_rows)
        manifest["error"] = {"type": type(error).__name__, "message": str(error)}
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
