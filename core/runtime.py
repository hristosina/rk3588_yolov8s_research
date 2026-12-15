"""Minimal generic binding to the pinned RKNN Runtime C API.

Derived from ``rk3588/railway-monitoring/railway/detector.py`` and generalized
to arbitrary input/output counts.  Output buffers are always requested as
float32 so post-processing is independent of the model's internal precision.
"""

from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
from pathlib import Path

import numpy as np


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


class Input(C.Structure):
    _fields_ = [
        ("index", C.c_uint32),
        ("buf", C.c_void_p),
        ("size", C.c_uint32),
        ("pass_through", C.c_uint8),
        ("type", C.c_int),
        ("fmt", C.c_int),
    ]


class Output(C.Structure):
    _fields_ = [
        ("want_float", C.c_uint8),
        ("is_prealloc", C.c_uint8),
        ("index", C.c_uint32),
        ("buf", C.c_void_p),
        ("size", C.c_uint32),
    ]


@dataclass(frozen=True)
class Attribute:
    index: int
    name: str
    shape: tuple[int, ...]
    elements: int
    fmt: int
    dtype: int
    quantization: int
    zero_point: int
    scale: float

    @classmethod
    def from_c(cls, attr: TensorAttr) -> "Attribute":
        return cls(
            index=int(attr.index),
            name=bytes(attr.name).split(b"\0", 1)[0].decode("utf-8", errors="replace"),
            shape=tuple(int(value) for value in attr.dims[: attr.n_dims]),
            elements=int(attr.n_elems),
            fmt=int(attr.fmt),
            dtype=int(attr.type),
            quantization=int(attr.qnt_type),
            zero_point=int(attr.zp),
            scale=float(attr.scale),
        )


NUMPY_TO_RKNN_TYPE = {
    np.dtype(np.float32): 0,
    np.dtype(np.float16): 1,
    np.dtype(np.int8): 2,
    np.dtype(np.uint8): 3,
    np.dtype(np.int16): 4,
    np.dtype(np.uint16): 5,
    np.dtype(np.int32): 6,
    np.dtype(np.uint32): 7,
    np.dtype(np.int64): 8,
    np.dtype(np.bool_): 9,
}


class RKNNRuntime:
    def __init__(self, library: str | Path, model: str | Path, core_mask: int = 7) -> None:
        self.library_path = Path(library).resolve()
        self.model_path = Path(model).resolve()
        self.context = C.c_uint64()
        self.lib = C.CDLL(str(self.library_path))
        signatures = {
            "rknn_init": [C.POINTER(C.c_uint64), C.c_void_p, C.c_uint32, C.c_uint32, C.c_void_p],
            "rknn_query": [C.c_uint64, C.c_int, C.c_void_p, C.c_uint32],
            "rknn_set_core_mask": [C.c_uint64, C.c_int],
            "rknn_inputs_set": [C.c_uint64, C.c_uint32, C.POINTER(Input)],
            "rknn_run": [C.c_uint64, C.c_void_p],
            "rknn_outputs_get": [C.c_uint64, C.c_uint32, C.POINTER(Output), C.c_void_p],
            "rknn_outputs_release": [C.c_uint64, C.c_uint32, C.POINTER(Output)],
            "rknn_destroy": [C.c_uint64],
        }
        for name, argument_types in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes = argument_types
            function.restype = C.c_int

        try:
            self._check(
                self.lib.rknn_init(
                    C.byref(self.context),
                    C.c_char_p(str(self.model_path).encode("utf-8")),
                    0,
                    0,
                    None,
                ),
                "init",
            )
            self._check(self.lib.rknn_set_core_mask(self.context, core_mask), "set core mask")
            counts = InputOutputCounts()
            self._check(
                self.lib.rknn_query(self.context, 0, C.byref(counts), C.sizeof(counts)),
                "query input/output counts",
            )
            self.inputs = self._query_attributes(1, int(counts.n_input))
            self.outputs = self._query_attributes(2, int(counts.n_output))
            if len(self.inputs) != 1:
                raise ValueError(f"Expected one model input, got {len(self.inputs)}")
        except BaseException:
            self.close()
            raise

    def _check(self, result: int, operation: str) -> None:
        if result != 0:
            raise RuntimeError(
                f"{self.model_path.name}: RKNN {operation} failed with code {result}"
            )

    def _query_attributes(self, command: int, count: int) -> list[Attribute]:
        attributes = []
        for index in range(count):
            raw = TensorAttr(index=index)
            self._check(
                self.lib.rknn_query(self.context, command, C.byref(raw), C.sizeof(raw)),
                f"query tensor {command}:{index}",
            )
            attributes.append(Attribute.from_c(raw))
        return attributes

    def infer(self, array: np.ndarray) -> list[np.ndarray]:
        array = np.ascontiguousarray(array)
        expected = self.inputs[0]
        if tuple(array.shape) != expected.shape:
            raise ValueError(f"Input shape {array.shape} does not match {expected.shape}")
        type_id = NUMPY_TO_RKNN_TYPE.get(array.dtype)
        if type_id is None:
            raise ValueError(f"Unsupported input dtype: {array.dtype}")
        input_value = Input(
            index=0,
            buf=array.ctypes.data,
            size=array.nbytes,
            pass_through=0,
            type=type_id,
            fmt=expected.fmt,
        )
        self._check(
            self.lib.rknn_inputs_set(self.context, 1, C.byref(input_value)),
            "set input",
        )
        self._check(self.lib.rknn_run(self.context, None), "run")
        raw_outputs = (Output * len(self.outputs))(
            *[
                Output(want_float=1, is_prealloc=0, index=index)
                for index in range(len(self.outputs))
            ]
        )
        self._check(
            self.lib.rknn_outputs_get(
                self.context, len(self.outputs), raw_outputs, None
            ),
            "get outputs",
        )
        try:
            result = []
            for attribute, output in zip(self.outputs, raw_outputs):
                expected_bytes = attribute.elements * np.dtype(np.float32).itemsize
                if int(output.size) != expected_bytes:
                    raise ValueError(
                        f"Output {attribute.index} returned {output.size} bytes; "
                        f"expected {expected_bytes} float32 bytes"
                    )
                flat = np.ctypeslib.as_array(
                    C.cast(output.buf, C.POINTER(C.c_float)),
                    shape=(attribute.elements,),
                )
                result.append(flat.copy().reshape(attribute.shape))
            return result
        finally:
            self._check(
                self.lib.rknn_outputs_release(
                    self.context, len(self.outputs), raw_outputs
                ),
                "release outputs",
            )

    def close(self) -> None:
        if self.context.value:
            self.lib.rknn_destroy(self.context)
            self.context.value = 0

    def __enter__(self) -> "RKNNRuntime":
        return self

    def __exit__(self, _type, _value, _traceback) -> None:
        self.close()
