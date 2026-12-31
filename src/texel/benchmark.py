"""Compare two greedy requests with fresh caches on the same model."""

from contextlib import closing
from dataclasses import dataclass, fields
from hashlib import sha256
from itertools import chain
from time import perf_counter_ns

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import KVCache, make_prompt_cache

from .model import PackingReport, pack_model


@dataclass(frozen=True)
class Request:
    prompt: tuple[int, ...]
    max_tokens: int
    eos: frozenset[int] = frozenset()

    def __post_init__(self):
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("Token limit must be a positive integer")
        if not self.prompt:
            raise ValueError("Prompt must contain at least one token")
        for token in chain(self.prompt, self.eos):
            if type(token) is not int or not 0 <= token < 2**32:
                raise ValueError(f"Invalid token ID {token!r}")


@dataclass(frozen=True)
class Trace:
    tokens: tuple[int, ...]
    logits: bytes
    logprobs: bytes
    cache: bytes

    def verify(self, other: "Trace") -> None:
        for field in fields(self):
            if getattr(self, field.name) != getattr(other, field.name):
                raise ValueError(f"Mismatch in packed {field.name}")


@dataclass(frozen=True)
class Timing:
    first_ns: int
    request_ns: int
    tokens: int

    @property
    def request_tps(self) -> float:
        return self.tokens * 1e9 / self.request_ns

    @property
    def decode_tps(self) -> float | None:
        if self.tokens == 1:
            return None
        return (self.tokens - 1) * 1e9 / (self.request_ns - self.first_ns)


@dataclass(frozen=True)
class Comparison:
    packing: PackingReport
    pack_ns: int
    tokens: tuple[int, ...]
    stock: Timing
    packed: Timing


def _fingerprint(arrays: list[mx.array]) -> bytes:
    finite = [mx.all(mx.isfinite(array)) for array in arrays]
    if not mx.all(mx.stack(finite)).item():
        raise ValueError("Nonfinite values in inference output")
    digest = sha256()
    for array in arrays:
        digest.update(f"{array.dtype}{array.shape}".encode())
        digest.update(np.ascontiguousarray(array.view(mx.uint8)))
    return digest.digest()


def measure(model: nn.Module, request: Request) -> tuple[Trace, Timing]:
    prompt = mx.array(request.prompt, dtype=mx.uint32)
    mx.eval(prompt)
    logits: list[mx.array] = []
    scores: list[mx.array] = []
    tokens: list[int] = []
    arrivals: list[int] = []

    def capture_logits(_, values: mx.array) -> mx.array:
        logits.append(values)
        return values

    start = perf_counter_ns()
    cache = make_prompt_cache(model)
    if not cache or not all(isinstance(layer, KVCache) for layer in cache):
        raise ValueError("This comparison requires a full KV cache in every layer")
    stream = generate_step(
        prompt,
        model,
        max_tokens=request.max_tokens,
        prompt_cache=cache,
        logits_processors=[capture_logits],
    )
    with closing(stream):
        for token, logprobs in stream:
            arrivals.append(perf_counter_ns() - start)
            token_id = int(token)
            tokens.append(token_id)
            scores.append(logprobs)
            if token_id in request.eos:
                break

    extent = len(request.prompt) + len(tokens)
    if len(logits) != len(tokens) + 1 or any(layer.offset != extent for layer in cache):
        raise ValueError("Unexpected MLX-LM lookahead or cache length")
    state = [tensor for layer in cache for tensor in layer.keys_and_values()]
    mx.eval(state, logits, scores)
    trace = Trace(
        tuple(tokens), _fingerprint(logits), _fingerprint(scores), _fingerprint(state)
    )
    return trace, Timing(arrivals[0], arrivals[-1], len(tokens))


def compare(model: nn.Module, request: Request) -> Comparison:
    """Run stock first, pack the model in place, and reject any bit mismatch."""
    prime = Request(request.prompt[:16], min(3, request.max_tokens), request.eos)
    warmup, _ = measure(model, prime)
    reference, stock = measure(model, request)

    start = perf_counter_ns()
    report = pack_model(model)
    if not report.layers:
        raise ValueError("No eligible BF16 matrices compressed")
    pack_ns = perf_counter_ns() - start

    candidate, _ = measure(model, prime)
    warmup.verify(candidate)
    result, packed = measure(model, request)
    reference.verify(result)
    return Comparison(report, pack_ns, result.tokens, stock, packed)
