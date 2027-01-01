# Texel research report 1.0

[Paper](Texel.pdf) · [Manuscript](Texel.md) · [Results by configuration](data/summary.csv)

The original Replay Pair decoder sustained **34.64 tokens/s and 219.08 useful GB/s** across 28 runs of Qwen2.5-3B-Instruct on one M1 Pro. Each run used the same 4,096-token prompt and 128 greedy outputs. Including prompt processing, throughput fell to 11.16 tokens/s. Useful bandwidth measures the original BF16 work per second. Physical memory traffic was outside this measurement.

## What the video shows

The 28-run study selected Replay Pair from 14 configurations without a native MLX control. [A race to 128 tokens](../README.md#texel) uses [16 paired runs](data/gaps.csv) from a separate study on the same Mac (`Fifth`, arms `native` and `replay_pair`). The video starts the clock at the first token and replays the mean arrival time of each subsequent token at normal speed.

| Decoder | Time from token 1 to 128 | Pooled tokens/s |
| --- | ---: | ---: |
| Native MLX | 5.45 s | 23.29 |
| Replay Pair | 3.70 s | 34.34 |

The film shows the first three observations from the 4,096-token prompt and replays the first 128 tokens of the model’s report. The excerpt ends mid-sentence at the token limit. On the mean timeline, Replay Pair reached token 128 at 3.698 s. Native MLX had returned token 86 at 3.669 s and would return token 87 at 3.712 s. Each of the 42 birds represents one token in that gap.

Both returned the same 128 tokens in every pair. Replay Pair decoded 47.5% faster in this comparison. A separate stock repeat failed the study's stability check. The [paper](Texel.md#6-replication-and-stock-controls) includes the outlier and the other controls. The 30.3% storage reduction refers to serialized matrix bytes, excluding the original embedding retained for lookup.

## What the package runs

Replay Pair combined several weight layouts, fused projections and reused an execution plan tailored to this model. The [package](../docs/usage.md) instead packs individual MLX layers in one format. This checkout contains the prototype's paper and timing data. The prototype runtime is separate.

On the same M1 Pro and BF16 checkpoint, we ran five stock requests, packed the model, then ran five packed requests. Each used a fresh cache and 128 greedy outputs. Each group started with a short warmup. All token IDs, decode logits, log probabilities and final KV contents matched bit for bit.

| Decoder | Five decode times in seconds | Pooled tokens/s |
| --- | --- | ---: |
| Stock MLX | 5.219552, 5.160851, 5.471349, 6.254403, 5.242619 | 23.22 |
| Texel package | 4.259222, 5.323724, 5.221598, 4.892184, 4.354472 | 26.40 |

We used the model's chat template with one user message and the generation prompt enabled (65 input tokens).

> Write a vivid 200-word description of sunrise on Mars from the point of view of a rover. Start with the words 'The first light' and use no heading.

Rates vary with prompt, run order and memory pressure. On the original 4,096-token input we stopped repeated testing under memory pressure. One completed request per decoder in separate processes matched bit for bit and measured 23.13 tokens/s for stock and 19.93 for the package. This single check cannot isolate the effect of prompt length.

## Verify the public tables

From the repository root, run these checks with Python 3.10+ and `shasum`. They work offline without model weights or a GPU.

```sh
(cd research && shasum -a 256 -c SHA256SUMS)
python3 research/check.py
```

The checksums cover the original paper, figures and four CSVs. The [verifier](check.py) matches 66,040 [token gaps](data/gaps.csv) to 520 [trials](data/trials.csv), checks block order and recalculates all 176 timing summaries and [paired comparisons](data/paired.csv). Each decode interval spans 127 gaps. Pooled rates divide total work by total elapsed time.

## Verify the original records

The manuscript's paths refer to the original study archive. The public checkout includes the derived tables. The archive also contains raw logs, local paths, machine diagnostics and the original scoring programs.

If you have the archive and its checksum, run the full audit from their directory with Python 3.11+.

```sh
shasum -a 256 -c Texel-research-1.0.zip.sha256
study=$(mktemp -d)
unzip -q Texel-research-1.0.zip -d "$study"
cd "$study/Texel"
python3 -B -S paper/bundle.py --check
python3 -B -S paper/audit.py --full
```

This rebuilds the tables from recorded events and checks the saved output fingerprints. Repeating inference requires the original runtime and checkpoint described in the archive's `paper/README.md`.
