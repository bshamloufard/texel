# Texel

Texel packs BF16 weights losslessly for MLX on Apple silicon. The GPU reads fewer bytes and reconstructs each weight inside the Metal kernel.

https://github.com/user-attachments/assets/dc384cd1-29a2-4588-afcf-deae169e1b36

In this replay, our **Replay Pair prototype** reaches token 128 while native MLX is on token 86. Across 16 paired runs of Qwen2.5-3B-Instruct on an M1 Pro, decoding was **47.5% faster** (34.34 vs 23.29 tokens/s). A separate 28-run study reached **34.64 tokens/s**.

The **multi-model package** uses a different decoder. On a 65-token prompt it reached **26.40 tokens/s** vs **23.22** for stock MLX.

```sh
python -m pip install '.[metal]'
texel /path/to/bf16-model --prompt "The sky at dawn"
```

[Usage](docs/usage.md) · [Benchmarks](research/README.md) · [Paper](research/Texel.pdf)
