# Using Texel

Texel packs BF16 weights for inference on Apple silicon. It finds standard linear layers and embeddings in a loaded MLX model, verifies every reconstructed bit, and keeps a packed matrix only when it saves space. The checkpoint on disk stays unchanged.

During single-token decoding, the [Metal kernel](../src/texel/kernels/matvec.metal) reconstructs weights as it multiplies them. During prompt processing, each layer restores a temporary BF16 matrix for MLX. Token lookups read rows directly from the packed embedding table.

## Compare a local model

Use Python 3.11 or newer on an Apple silicon Mac with Metal. Start with an unquantized BF16 checkpoint that MLX-LM can load.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[metal]'
texel /path/to/checkpoint --prompt "The sky at dawn" --max-tokens 32
```

The [comparison](../src/texel/benchmark.py) warms up and measures stock MLX, packs the same model in memory, then repeats with fresh caches. It reports timings only after the generated token IDs, raw decode logits, log probabilities and final key/value cache match bit for bit. It includes the iterator's extra forward pass in the logits and cache checks.

- **Request throughput** includes prompt processing through the last returned token.
- **Decode throughput** counts the gaps between the first and last tokens. A single output has no decode interval.
- **Storage** counts the weight arrays replaced and their packed payloads. Shared matrices count once. Packing, verification and model loading are outside the request clock.

Use a single comparison to check compatibility. Timing varies with warmup, memory pressure and run order.

## Use an existing MLX model

```python
from mlx_lm import generate, load
from texel.model import pack_model

model, tokenizer = load("/path/to/checkpoint", lazy=True)
report = pack_model(model)
print(report.original_bytes, report.packed_bytes)
print(generate(model, tokenizer, prompt="The sky at dawn", max_tokens=32))
```

[`pack_model`](../src/texel/model.py) changes the model in place for inference. Keep the original checkpoint for training and saving. Packed buffers live outside MLX's trainable parameter tree.

Texel selects contiguous BF16 matrices with rows and columns divisible by 4, more than 64 columns, and at most 2³⁰ words. When the column count reaches 16 times the row count, Texel leaves the projection with MLX to preserve its reduction order. Unsupported layers, custom subclasses and other precisions keep their original implementations. The comparison command requires a standard full KV cache in every layer.

## Inspect the format

The [NumPy codec](../src/texel/codec.py) also runs without MLX. Install with `python -m pip install .` and pass the raw bits as a two-dimensional `uint16` array.

```python
import numpy as np
from texel import pack

words = np.full((4, 128), 0x3F80, dtype=np.uint16)
words[0, 0] = 0x8000
packed = pack(words)
np.testing.assert_array_equal(packed.unpack(), words)
```

A group contains four adjacent words from each of two neighboring rows. A 12-bit code preserves the low byte, sign and an offset into a shared exponent window. Groups outside the window and reserved zero tags use the original eight words. The [Metal decoder](../src/texel/kernels/panel.metal) shares that layout across lookup, projection and reconstruction.

## Verify the work

```sh
python -m unittest discover -s tests -v
python research/check.py
```

The CPU tests cover all 65,536 word patterns. With the Metal extra, tests also exercise GPU reconstruction and small, locally initialized Qwen2, Llama and GPT-2 models. No checkpoint download is required.

On an M1 Pro, the comparison also passed with two pretrained BF16 checkpoints.

| Checkpoint | Replaced layers | Original bytes | Packed bytes | Outputs checked |
| --- | ---: | ---: | ---: | ---: |
| [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1) | 253 | 6,171,394,048 | 4,644,807,968 | 128 |
| [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) | 211 | 268,959,744 | 202,081,184 | 64 |

Both saved about a quarter of the weight bytes. Packed SmolLM2 decoded more slowly than stock in one check and slightly faster in another. Measure your own workload before choosing a representation.

The [original paper and benchmark tables](../research/README.md) document a separate Qwen2.5-3B experiment. Its 34.64 tokens/s result used a specialized Replay Pair decoder. The package here generalizes the earlier panel format and needs its own performance measurements.
