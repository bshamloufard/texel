"""Lossless 12-bit panels. A zero tag redirects eight words to the literal table."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def is_supported(rows: int, columns: int) -> bool:
    return (
        rows > 0
        and columns > 0
        and rows % 4 == 0
        and columns % 4 == 0
        and rows * columns <= 1 << 30
    )


def _choose_base(words: NDArray[np.uint16]) -> int:
    columns = words.shape[1]
    rows = min(len(words), 65536 // columns)
    sample = words[: rows + rows % 2].reshape(-1, 2, columns // 4, 4)
    high_bits = (sample >> 8) & 127
    lowest = high_bits.min(axis=(1, 3)).ravel()
    highest = high_bits.max(axis=(1, 3)).ravel()
    bases = np.arange(121)[:, None]
    fits = (bases <= lowest) & (highest < bases + 8)
    return int(fits.sum(axis=1).argmax())


def _panel_chunks(
    words: NDArray[np.uint16], payload: NDArray[np.uint32]
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    columns = words.shape[1]
    panels = words.reshape(-1, 4, columns // 4, 4).swapaxes(1, 2)
    low = payload[: words.size // 4].reshape(-1, 2)
    tags = payload[words.size // 4 :]
    batch = max(1, (1 << 20) // (4 * columns))
    for start in range(0, len(panels), batch):
        block = panels[start : start + batch]
        first = start * columns // 2
        groups = slice(first, first + block.size // 8)
        yield block, low[groups], tags[groups]


@dataclass(frozen=True, slots=True, eq=False)
class PackedMatrix:
    shape: tuple[int, int]
    base: int
    payload: NDArray[np.uint32]
    literals: NDArray[np.uint16]

    @property
    def nbytes(self) -> int:
        return self.payload.nbytes + self.literals.nbytes

    def unpack(self) -> NDArray[np.uint16]:
        words = np.empty(self.shape, dtype=np.uint16)
        literals = self.literals.reshape(-1, 2, 4)
        for block, low, tags in _panel_chunks(words, self.payload):
            pairs = tags.view(np.uint8).reshape(-1, 4)
            codes = np.stack((pairs, pairs >> 4), axis=1).astype(np.uint16)
            high_bits = (codes & 7) + self.base
            groups = low.view(np.uint8).reshape(-1, 2, 4) | (high_bits << 8)
            groups |= (codes & 8) << 12
            escaped = np.flatnonzero(tags == 0)
            groups[escaped] = literals[low[escaped, 0]]
            block[:] = groups.reshape(block.shape)
        return words


def pack(words: NDArray[np.uint16]) -> PackedMatrix:
    if words.dtype != np.uint16 or words.ndim != 2:
        raise ValueError("Expected a 2D matrix of uint16 words")
    if not is_supported(*words.shape):
        raise ValueError(f"Unsupported matrix shape {words.shape}")

    base = _choose_base(words)
    payload = np.empty(words.size // 8 * 3, dtype=np.uint32)
    literals = []
    count = 0
    for block, low, tags in _panel_chunks(words, payload):
        groups = block.reshape(-1, 2, 4)
        offsets = ((groups >> 8) & 127) - base
        codes = offsets | ((groups >> 12) & 8)
        low.view(np.uint8).reshape(groups.shape)[:] = groups
        tags.view(np.uint8).reshape(-1, 4)[:] = codes[:, 0] | (codes[:, 1] << 4)

        escaped = np.flatnonzero((offsets > 7).any(axis=(1, 2)) | (tags == 0))
        if escaped.size:
            literals.append(groups[escaped].ravel())
            tags[escaped] = 0
            low[escaped, 0] = np.arange(count, count + escaped.size)
            low[escaped, 1] = 0
            count += escaped.size

    table = np.concatenate(literals) if literals else np.zeros(8, dtype=np.uint16)
    return PackedMatrix(words.shape, base, payload, table)
