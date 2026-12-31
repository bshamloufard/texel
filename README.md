# Texel

Texel packs BF16 weights losslessly for MLX on Apple silicon. A Metal kernel restores the weights as it multiplies them, keeping them compressed until the GPU needs them.

https://github.com/user-attachments/assets/4b2f9994-eb69-4229-b8a9-adad367ec0e5

Our **Replay Pair prototype** decoded Qwen2.5-3B-Instruct at **34.64 tokens/s** on an M1 Pro. The video replays a separate study against native MLX.

This **multi-model package** uses a different decoder. On a 65-token prompt it reached **26.40 tokens/s** versus **23.22** for stock MLX.

```sh
python -m pip install '.[metal]'
texel /path/to/bf16-model --prompt "The sky at dawn"
```

[Usage](docs/usage.md) · [Benchmarks](research/README.md) · [Paper](research/Texel.pdf)
