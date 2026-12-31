"""Verified BF16 weight storage and single-vector projections on Metal."""

from functools import cache
from pathlib import Path

import mlx.core as mx
import numpy as np

from .codec import is_supported, pack

_KERNELS = Path(__file__).with_name("kernels")


def supports_matvec(rows: int, columns: int) -> bool:
    # MLX changes the reduction order for short inputs and very wide matrices.
    return is_supported(rows, columns) and 64 < columns < 16 * rows


def is_contiguous(weight: mx.array) -> bool:
    return np.asarray(weight.view(mx.uint16)).flags.c_contiguous


@cache
def _kernel(operation: str, *inputs: str):
    source = (_KERNELS / f"{operation}.metal").read_text()
    if "bias" in inputs:
        operation += "_bias"
        source = "#define HAS_BIAS\n" + source
    return mx.fast.metal_kernel(
        name=f"texel_{operation}",
        input_names=["payload", "literals", *inputs],
        output_names=["out"],
        header=(_KERNELS / "panel.metal").read_text(),
        source=source,
    )


class MetalMatrix:
    def __init__(self, weight: mx.array):
        if weight.dtype != mx.bfloat16 or weight.ndim != 2 or not is_contiguous(weight):
            raise ValueError("Expected a contiguous BF16 matrix")
        words = weight.view(mx.uint16)
        packed = pack(np.asarray(words))
        self._shape = packed.shape
        self._base = packed.base
        self._payload = mx.array(packed.payload)
        self._literals = mx.array(packed.literals)
        if not mx.array_equal(self.unpack().view(mx.uint16), words).item():
            raise ValueError("Metal round trip changed weight bits")

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    @property
    def nbytes(self) -> int:
        return self._payload.nbytes + self._literals.nbytes

    def _run(
        self,
        operation: str,
        shape: tuple[int, ...],
        threads: int,
        after: mx.array | None = None,
        **inputs: mx.array,
    ) -> mx.array:
        rows, columns = self.shape
        payload = self._payload if after is None else mx.depends(self._payload, after)
        kernel = _kernel(operation, *inputs)
        return kernel(
            inputs=[payload, self._literals, *inputs.values()],
            template=[("Rows", rows), ("Columns", columns), ("Base", self._base)],
            grid=(threads, 1, 1),
            threadgroup=(256 if rows >= 4096 else 128, 1, 1),
            output_shapes=[shape],
            output_dtypes=[mx.bfloat16],
        )[0]

    def unpack(self, *, after: mx.array | None = None) -> mx.array:
        """Wait for the activation to avoid unpacking all prefill weights at once."""
        rows, columns = self.shape
        return self._run("unpack", self.shape, rows * columns // 16, after=after)

    def gather(self, ids: mx.array) -> mx.array:
        """Look up embedding rows, wrapping negative indices and zeroing invalid IDs."""
        if ids.dtype not in (mx.int32, mx.uint32):
            raise ValueError("Expected int32 or uint32 token IDs")
        columns = self.shape[1]
        shape = (*ids.shape, columns)
        if ids.size == 0:
            return mx.zeros(shape, dtype=mx.bfloat16)
        return self._run("gather", shape, ids.size * columns // 4, ids=ids.reshape(-1))

    def project(self, x: mx.array, bias: mx.array | None = None) -> mx.array:
        rows, columns = self.shape
        if not x.ndim or x.shape[-1] != columns:
            raise ValueError(f"Expected an input of width {columns}")
        if bias is not None and (bias.dtype != mx.bfloat16 or bias.shape != (rows,)):
            raise ValueError(f"Expected a BF16 bias of length {rows}")
        if (
            x.size != columns
            or x.dtype != mx.bfloat16
            or not supports_matvec(rows, columns)
        ):
            weight = self.unpack(after=x)
            return x @ weight.T if bias is None else mx.addmm(bias, x, weight.T)
        shape = (*x.shape[:-1], rows)
        if bias is None:
            return self._run("matvec", shape, rows * 8, vector=x)
        return self._run("matvec", shape, rows * 8, vector=x, bias=bias)
