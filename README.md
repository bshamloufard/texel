# Texel

Texel packs BF16 weights losslessly for MLX on Apple silicon. The GPU reads fewer bytes and reconstructs each weight inside the Metal kernel.

https://github.com/user-attachments/assets/35ecbbb7-8ef1-42e8-a81b-774065ac04e4

The video replays 16 paired runs of Qwen2.5-3B-Instruct on an M1 Pro. Our **Replay Pair prototype** decoded **47.5% faster** than native MLX (34.34 vs 23.29 tokens/s). It reached **34.64 tokens/s** in a separate 28-run study.

The **multi-model package** uses a different decoder. On a 65-token prompt it reached **26.40 tokens/s** vs **23.22** for stock MLX.

```sh
python -m pip install '.[metal]'
texel /path/to/bf16-model --prompt "The sky at dawn"
```

[Usage](docs/usage.md) · [Benchmarks](research/README.md) · [Paper](research/Texel.pdf)
