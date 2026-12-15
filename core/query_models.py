#!/usr/bin/env python3
"""Read RKNN model metadata through the official RKNN Runtime C API.

This command does not run inference and does not infer tensor semantics from names.
It records the attributes reported by the runtime for subsequent adapter selection.
"""

from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
from typing import Any


class TensorAttr(C.Structure):
    _fields_ = [
        ("index", C.c_uint32),
        ("n_dims", C.c_uint32),
        ("dims", C.c_uint32 * 16),
        ("name", C.c_char * 256),
        ("n_elems", C.c_uint32),
        ("size", C.c_uint32),
        ("fmt", C.c_int),
        ("type", C.c_int),
        ("qnt_type", C.c_int),
        ("fl", C.c_int8),
        ("zp", C.c_int32),
        ("scale", C.c_float),
        ("w_stride", C.c_uint32),
        ("size_with_stride", C.c_uint32),
        ("pass_through", C.c_uint8),
        ("h_stride", C.c_uint32),
    ]


class InputOutputCounts(C.Structure):
    _fields_ = [("n_input", C.c_uint32), ("n_output", C.c_uint32)]


class RuntimeVersion(C.Structure):
    _fields_ = [("api_version", C.c_char * 256), ("drv_version", C.c_char * 256)]


FORMATS = {0: "NCHW", 1: "NHWC", 2: "NC1HWC2", 3: "UNDEFINED"}
TYPES = {
    0: "FLOAT32",
    1: "FLOAT16",
    2: "INT8",
    3: "UINT8",
    4: "INT16",
    5: "UINT16",
    6: "INT32",
    7: "UINT32",
    8: "INT64",
    9: "BOOL",
    10: "INT4",
}
QUANTIZATION = {0: "NONE", 1: "DFP", 2: "AFFINE_ASYMMETRIC"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decode_c_string(value: bytes) -> str:
    return value.split(b"\0", 1)[0].decode("utf-8", errors="replace")


def checked(result: int, operation: str, model: Path) -> None:
    if result != 0:
        raise RuntimeError(f"{model.name}: RKNN {operation} failed with code {result}")


def attr_to_dict(attr: TensorAttr) -> dict[str, Any]:
    fmt = int(attr.fmt)
    dtype = int(attr.type)
    quantization = int(attr.qnt_type)
    return {
        "index": int(attr.index),
        "name": decode_c_string(bytes(attr.name)),
        "shape": [int(value) for value in attr.dims[: attr.n_dims]],
        "elements": int(attr.n_elems),
        "size_bytes": int(attr.size),
        "size_with_stride_bytes": int(attr.size_with_stride),
        "format_id": fmt,
        "format": FORMATS.get(fmt, f"UNKNOWN_{fmt}"),
        "type_id": dtype,
        "type": TYPES.get(dtype, f"UNKNOWN_{dtype}"),
        "quantization_id": quantization,
        "quantization": QUANTIZATION.get(quantization, f"UNKNOWN_{quantization}"),
        "fractional_length": int(attr.fl),
        "zero_point": int(attr.zp),
        "scale": float(attr.scale),
        "width_stride": int(attr.w_stride),
        "height_stride": int(attr.h_stride),
        "pass_through": int(attr.pass_through),
    }


class Runtime:
    def __init__(self, library: Path) -> None:
        self.library = library.resolve()
        self.lib = C.CDLL(str(self.library))
        self.lib.rknn_init.argtypes = [
            C.POINTER(C.c_uint64),
            C.c_void_p,
            C.c_uint32,
            C.c_uint32,
            C.c_void_p,
        ]
        self.lib.rknn_init.restype = C.c_int
        self.lib.rknn_query.argtypes = [C.c_uint64, C.c_int, C.c_void_p, C.c_uint32]
        self.lib.rknn_query.restype = C.c_int
        self.lib.rknn_destroy.argtypes = [C.c_uint64]
        self.lib.rknn_destroy.restype = C.c_int

    def query_model(self, model: Path) -> dict[str, Any]:
        model = model.resolve()
        context = C.c_uint64()
        checked(
            self.lib.rknn_init(
                C.byref(context), C.c_char_p(str(model).encode("utf-8")), 0, 0, None
            ),
            "init",
            model,
        )
        try:
            counts = InputOutputCounts()
            version = RuntimeVersion()
            checked(
                self.lib.rknn_query(context, 0, C.byref(counts), C.sizeof(counts)),
                "query input/output counts",
                model,
            )
            checked(
                self.lib.rknn_query(context, 5, C.byref(version), C.sizeof(version)),
                "query runtime version",
                model,
            )
            result: dict[str, Any] = {
                "model": str(model),
                "filename": model.name,
                "size_bytes": model.stat().st_size,
                "sha256": sha256(model),
                "runtime_library": str(self.library),
                "runtime_api_version": decode_c_string(bytes(version.api_version)),
                "driver_version": decode_c_string(bytes(version.drv_version)),
                "inputs": [],
                "outputs": [],
            }
            for key, command, count in (
                ("inputs", 1, counts.n_input),
                ("outputs", 2, counts.n_output),
            ):
                for index in range(int(count)):
                    attr = TensorAttr(index=index)
                    checked(
                        self.lib.rknn_query(
                            context, command, C.byref(attr), C.sizeof(attr)
                        ),
                        f"query {key}[{index}]",
                        model,
                    )
                    result[key].append(attr_to_dict(attr))
            return result
        finally:
            if context.value:
                checked(self.lib.rknn_destroy(context), "destroy", model)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runtime = Runtime(args.runtime)
    report: dict[str, Any] = {"models": [], "errors": []}
    for model in args.models:
        try:
            report["models"].append(runtime.query_model(model))
        except Exception as error:  # Keep evidence for every model in a batch.
            report["errors"].append(
                {"model": str(model.resolve()), "error": f"{type(error).__name__}: {error}"}
            )
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
