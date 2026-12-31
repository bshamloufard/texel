"""In-place packing of standard MLX layers for inference."""

from dataclasses import dataclass, field

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten

from .metal import MetalMatrix, is_contiguous, supports_matvec


@dataclass(frozen=True)
class PackingReport:
    layers: tuple[str, ...]
    original_bytes: int
    packed_bytes: int


class _PackedLayer(nn.Module):
    def __init__(self, matrix: MetalMatrix, source: nn.Module):
        super().__init__()
        self.matrix = matrix
        self.bias = source.get("bias")
        self.train(source.training)

    @property
    def weight(self) -> mx.array:
        return self.matrix.unpack()

    def as_linear(self, x: mx.array) -> mx.array:
        return self.matrix.project(x, self.bias)


class PackedLinear(_PackedLayer):
    def __call__(self, x: mx.array) -> mx.array:
        return self.as_linear(x)


class PackedEmbedding(_PackedLayer):
    def __call__(self, ids: mx.array) -> mx.array:
        if ids.dtype in (mx.int32, mx.uint32):
            return self.matrix.gather(ids)
        return self.weight[ids]


@dataclass
class _WeightGroup:
    weight: mx.array
    layers: dict[str, nn.Linear | nn.Embedding] = field(default_factory=dict)

    def compress(self) -> MetalMatrix | None:
        if self.weight.dtype != mx.bfloat16 or not supports_matvec(*self.weight.shape):
            return None
        if any(
            "bias" in layer and layer.bias.dtype != mx.bfloat16
            for layer in self.layers.values()
        ):
            return None
        if not is_contiguous(self.weight):
            return None

        mx.clear_cache()
        matrix = MetalMatrix(self.weight)
        return matrix if matrix.nbytes < self.weight.nbytes else None

    def install(self, model: nn.Module, matrix: MetalMatrix) -> None:
        replacements = {}
        for path, layer in self.layers.items():
            if id(layer) not in replacements:
                kind = PackedEmbedding if isinstance(layer, nn.Embedding) else PackedLinear
                replacements[id(layer)] = kind(matrix, layer)
            model.update_modules(tree_unflatten([(path, replacements[id(layer)])]))


def _group_by_weight(model: nn.Module) -> dict[int, _WeightGroup]:
    groups: dict[int, _WeightGroup] = {}
    for path, layer in model.named_modules():
        if path and type(layer) in (nn.Linear, nn.Embedding):
            group = groups.setdefault(id(layer.weight), _WeightGroup(layer.weight))
            group.layers[path] = layer
    return groups


def pack_model(model: nn.Module) -> PackingReport:
    """Replace one shared weight at a time so the original can be released."""
    pending = _group_by_weight(model)
    names: list[str] = []
    original_bytes = packed_bytes = 0
    while pending:
        _, group = pending.popitem()
        matrix = group.compress()
        if matrix is None:
            continue
        group.install(model, matrix)
        names.extend(group.layers)
        original_bytes += group.weight.nbytes
        packed_bytes += matrix.nbytes

    return PackingReport(tuple(names), original_bytes, packed_bytes)
