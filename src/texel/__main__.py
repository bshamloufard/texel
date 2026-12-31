import argparse
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .benchmark import Comparison


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="texel",
        description="Compare stock and packed decoding on a local MLX checkpoint.",
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()
    if not (args.checkpoint / "config.json").is_file():
        parser.error("Expected a local model directory containing config.json")
    if not args.prompt or args.max_tokens < 1:
        parser.error("Provide a nonempty prompt and a positive token limit")

    try:
        from mlx_lm import load
    except ModuleNotFoundError as error:
        if error.name not in {"mlx", "mlx.core", "mlx_lm"}:
            raise
        parser.error("Install Texel with the metal extra on an Apple silicon Mac")

    from .benchmark import Request, compare

    try:
        model, tokenizer, *_ = load(str(args.checkpoint.resolve()))
        prompt = tuple(tokenizer.encode(args.prompt))
        request = Request(prompt, args.max_tokens, frozenset(tokenizer.eos_token_ids))
        result = compare(model, request)
    except ValueError as error:
        parser.error(str(error))

    print_comparison(result)
    print(tokenizer.decode(list(result.tokens)))


def print_comparison(result: "Comparison") -> None:
    report = result.packing
    print(f"{len(report.layers)} layers packed in {result.pack_ns / 1e9:.2f} s")
    print(
        f"{report.original_bytes:,} original bytes → {report.packed_bytes:,} packed bytes"
    )
    print(
        f"Matched tokens, logits, log probabilities and KV for {len(result.tokens)} outputs"
    )
    for name, timing in (("Stock", result.stock), ("Packed", result.packed)):
        decode = "n/a" if timing.decode_tps is None else f"{timing.decode_tps:.2f} tok/s"
        print(
            f"{name:6}  first token {timing.first_ns / 1e6:.1f} ms  "
            f"request {timing.request_tps:.2f} tok/s  decode {decode}"
        )


if __name__ == "__main__":
    main()
