# Bit-exact decoding on Apple M1 Pro

**Project Texel**  |  Research report 1.0  |  28 December 2026

## Abstract

A dense decoder can do more useful work per memory transfer if it reconstructs stored weights inside the matrix-vector kernel. We measured this trade-off on one 16 GB M1 Pro using the original BF16 Qwen2.5-3B-Instruct checkpoint, a fixed 4,096-token prompt and 128 greedy outputs at batch one. We combined reversible weight layouts, a fused feed-forward projection and a per-request execution plan. Direct comparisons against stock inference covered raw logits, normalized scores and the key-value cache, including the iterator's extra forward pass.

Across 28 complete requests, Replay Pair delivered **34.64 tokens/s and 219.08 useful GB/s** between the first and last returned IDs. It had the fastest pooled time among 14 configurations chosen for comparison. Its lead over the next reader was 0.004 tokens/s. A separate collection with Pair fixed in advance measured 34.34 tokens/s and 217.21 useful GB/s. Another packed reader narrowly led there, and a stricter repeat-control check failed.

| Boundary for Replay Pair | Tokens/s | Useful GB/s |
|---|---:|---:|
| First to last ID, 28 requests | 34.64 | 219.08 |
| First ID through complete cache exposure | 34.13 | 215.88 |
| Prompt submission to last ID | 11.16 | 70.59 |
| First to last ID, separate 16-request collection | 34.34 | 217.21 |

*Table 1. Pooled rates. Useful bandwidth credits the original BF16 matrices and prior cache. Physical controller traffic was measured separately on other configurations.*

## What the measurements establish

All 44 complete Pair decodes exceeded 200 useful GB/s at both delivery boundaries. The observations concern one repeated input on one device. They support an absolute throughput result more strongly than a ranking of nearly tied implementations. The full request includes a long prompt-processing phase that puts 200 useful GB/s well out of reach in this experiment.

The remaining target of 50 tokens/s requires removing 8.87 ms per gap. Selective reads, smaller files and verified Neural Engine execution each worked in isolation. Their overheads prevented a faster end-to-end result. We provide the timing records, scoring programs and results of the numerical checks.

---

# 1. Workload and accounting

## One causal request

The model is Qwen2.5-3B-Instruct [1, 2]. The prompt consists of synthetic weather observations from an island observatory and a request for a report. The frozen token IDs determine the input. We ran a single greedy stream with the installed iterator, original stop policy and an empty cache for every request. No sampling or speculative candidates were used. All measured requests reached the limit of 128 IDs.

| Constant | Value used for both collections |
|---|---|
| Hardware | Apple M1 Pro, 16 GiB unified memory, arm64 |
| Platform | macOS 27.2.1, Python 3.12.2, NumPy 2.5.5 |
| Runtime | MLX and MLX Metal 0.33.0, MLX-LM 0.32.2 |
| Geometry | 36 layers, width 2,048, feed-forward width 11,008 |
| Attention | 16 query heads, 2 KV heads, 128 elements per head |
| Precision | BF16 weights and KV, stock accumulation and rounding |
| Prompt chunks | 2,048 and 2,047 IDs, then one final prompt ID |

*Table 2. The checkpoint revision, prompt fingerprint and environment files are identified in the reproduction appendix. The registered hardware architecture is applegpu_g13s.*

## Logical work per token

Count the tied embedding once as the vocabulary projection. The 253 matrices contain 3,085,697,024 elements. Each layer contributes three feed-forward matrices, query and output projections, and two narrower key and value projections. For one traversal the original matrix bytes M and the prior KV bytes K per position are

```
M = 2 × 2,048 × [151,936 + 36 × (3 × 11,008 + 2 × 2,048 + 2 × 256)]
  = 6,171,394,048 bytes
K = 2 × 36 × 2 × 2 × 128 = 36,864 bytes per position
C = 127 × M + K × (4,096 + ... + 4,222) = 803,238,350,848 bytes
```

The mean prior context is 4,159 positions. Each gap earns 6,324,711,424 bytes on average. For n requests and T seconds summed across their 127-gap intervals, throughput is 127n / T and useful GB/s is nC / (10^9 T). At fixed workload, a 200 useful GB/s crossing requires 31.62 tokens/s.

Whole requests earn 128 IDs and C + M = 809,409,744,896 bytes each. By convention prefill earns one matrix pass. Vectors, rereads, writes, scratch space and the unpaid successor earn no extra credit. Their execution costs remain in the clocks that contain them.

---

# 2. A reversible GPU decoder

## Select a representation by projection

BF16 has a sign bit, eight exponent bits and seven fraction bits. We retain its low byte exactly, including the lowest exponent bit, and exploit the concentrated distribution of the remaining exponent bits. Signs, uncommon patterns and exceptions have explicit representations. The average of 11.15622 stored bits per matrix element includes headers, tables, literal values, alignment and guards. Every recovered operand still has its original 16 bits.

| Projection | Records | Reader and purpose |
|---|---:|---|
| Vocabulary | 1 | Compact stream with lane masks and corrections |
| Query, key and value | 36 | Joined rows, shared table for corrections and literals |
| Attention output | 36 | Regular 12-bit body with exact exceptions |
| Early feed-forward | 16 | Aligned gate/up and down in layers 0 to 7 |
| Late gate and up | 28 | Paired rows, short codes and fused activation |
| Late down | 28 | Short codes, original reduction order |

*Table 3. The 145 records in Pair cover all 253 source matrices. Joining projections shares an input vector. It preserves the individual output rows.*

## From stored bits to a dot product

In the compact stream a lane handles 16 weights across rows and column steps. The record stores low bytes, two-bit high-byte residues and signs. A mask marks corrections. Counting preceding set bits locates the correction byte, and a table supplies the adjustment. An unsupported pattern uses literal high bytes. A row base and a cursor address the stream. Early layers have different exception rates, which motivated special layouts.

The late feed-forward format uses a 680-byte core per 512 weights. A table lookup per eight words handles common patterns and an escape path extends the address for rare values. The first 3,984 entries precede literal entries. Packed integer additions restore the high bytes. A separate inverse reconstructs bits by position, so it can catch mistakes in the shader's rotations.

Replay Pair permutes late rows so that one 32-lane SIMD group computes a gate row and its matching up row. After the first reduction it looks up the stock BF16 activation while finishing the second reduction. It then multiplies at the original precision. This avoids exchanging two sets of intermediate rows between groups. Replay All assigns the two projections to separate groups.

**Storage boundary.** Pair uses 4,303,090,140 serialized matrix bytes, 30.27% below raw matrices. The graph binds 723 fixed arrays totaling 4,303,693,132 bytes. Those include biases, gains and a 131,072-byte activation table. The original embedding remains available for input lookup. The 28-file Pair conversion and check stage took 33.30 seconds on top of earlier builds. Neither count measures resident process memory.

---

# 3. Execution and bit identity

## Preserve the arithmetic path

For a one-row product the reference Metal kernel distributes 128 columns across 32 lanes [3]. Each lane processes four adjacent elements in order and accumulates in FP32. The five reduction stages must preserve the reference grouping. The QKV bias enters before the final BF16 conversion. A dot result of 1 + 1/256 followed by a bias of -1 distinguishes this path from rounding the dot separately, which can erase the residual.

The installed iterator queues one successor. The full call schedule is two prompt chunks and 129 single-input calls. It returns only 128 IDs. Offsets 4,095 and 4,096 use the ordinary projection wrappers. At 4,097 the implementation constructs an execution plan from the current graph. The remaining 127 applications use that plan with fresh data. Construction and binding occur inside the measured iterator.

```
For each request, load the chosen representation and prime separately.
Start with an empty cache and process the full prompt.
At each single input, bind the current hidden state, position and cache.
    Recover operands in registers and evaluate rows in reference order.
    Extend BF16 history and use the original greedy dependency.
    Record each delivered ID. Grant no credit to the queued successor.
Drain the iterator, synchronize and expose the full cache for comparison.
```

The plan retains kernel order, shapes, slots and immutable arrays. The KV prefix of 4,096 positions stays fixed within a request. Attention copies live keys and values into a growing suffix as it consumes them. The plan never carries an answer or a prior request's KV. Each measured replay request accounts for 18,705 joined projection uses, 128 grouped steps and 36,992 grouped kernel evaluations.

## What was compared

| Direct comparison per implementation | Extent | BF16 words |
|---|---|---:|
| Raw vocabulary logits | 4,224 × 151,936 | 641,777,664 |
| Normalized log scores | 129 × 151,936 | 19,599,744 |
| Final keys and values | 72 × 2 × 4,224 × 128 | 77,856,768 |
| Total distinct fields | 131 call boundaries | 739,234,176 |

*Table 4. Direct verification compared words, including signed zero, and rejected nonfinite values. Rechecking all live prefixes accounted for 10,004,576,256 KV comparisons with repetition.*

A separate untimed run checked these fields against stock. Timed observed runs checked IDs, stopping, 128 score rows, raw single-input logits including the successor, cache commitments and dispatch counts. Untouched native exposes IDs, scores and cache only. These checks establish identity on the tested trace. They provide no general proof for arbitrary inputs or compilers.

---

# 4. Experimental design

## Two questions, two collections

We asked whether an exact decoder could exceed 200 useful GB/s, then whether a particular reader was faster than strong alternatives. The first question uses absolute rates. The second needs contemporaneous controls. We report the two collections separately because their competitors, acquisition code, registered hypotheses and schedules differ.

| Design | Race | Fifth |
|---|---|---|
| Registered primary | Fork Pair | Replay Pair |
| Principal comparison | Six packed references | Replay All and stock controls |
| Measured requests | 14 arms × 28 blocks | 8 arms × 16 blocks |
| Preliminary jobs | 28 short, 14 warm | 14 short, 8 warm |
| Total retained jobs | 434 | 150 |
| New observations | 392 × 127 gaps | 128 × 127 gaps |
| Timing process | 6,531.87 seconds | 2,267.18 seconds |

*Table 5. Local registrations and checks preceded measurement. A block contains one complete request per arm. The timing process includes preliminary jobs, setup and intervals between jobs.*

Both used two balanced Williams squares. Each arm occupies every position once per square, and each ordered predecessor pair occurs once within rows. Race used seeds 282161 and 282162. Fifth enrolled two independent seeds. No timed request inherited weights already bound to another job, a previous execution plan, a cache or a response. Files and the system's filesystem cache could remain warm.

## Clocks and decision rules

Every job loaded its model and ran a separate 16-ID, three-output prime. The request clock starts with pretokenized input and includes cache creation and prefill. Decode starts upon delivery of ID 1 and ends at ID 128. The second decode clock adds close, synchronization and exposure of all 72 cache arrays. The first pull can enqueue work ahead. Both endpoints keep 127 gaps in the numerator. Post-run hashing and laboratory inspection have separate costs.

Require both the median of complete-trial rates and the rate from summed times to exceed a bandwidth threshold. For a relative win require a within-block median of peer time divided by primary time above one and a ratio of sums above one, at both decode endpoints. Fifth also requires stock-to-repeat median elapsed ratios in [0.95, 1.05] for both decode and request. Pooled repeat ratios give a stricter sensitivity check.

We retained every scored observation. All 868 Race thermal readings were nominal and power samples showed AC. These are descriptive comparisons of measurements on a shared host. Gaps share cache state, neighboring jobs share conditions, and tuning reused the same prompt. We treat each full block as the comparison unit and make no population-level significance claim.

---

# 5. The 28-block result

Replay Pair delivered 3,556 credited gaps in **102.661557001 seconds**. Dividing those counts gives 34.63808756 tokens/s. The logical byte count gives 219.07590807 useful GB/s. The two squares separately gave 218.75 and 219.41 useful GB/s. The table retains every configuration in descending pooled decode order.

| Configuration | Median TPS | Pooled TPS | Useful GB/s | Exposed GB/s |
|---|---:|---:|---:|---:|
| Replay Pair | 34.6632 | 34.6381 | 219.08 | 215.88 |
| Fork All | 34.8170 | 34.6344 | 219.05 | 215.37 |
| Both Fork All | 34.7558 | 34.6265 | 219.00 | 215.15 |
| Both Fork Pair | 34.6999 | 34.5963 | 218.81 | 214.89 |
| Both All | 34.6606 | 34.5684 | 218.64 | 214.88 |
| Fork Pair, primary | 34.6902 | 34.5088 | 218.26 | 214.57 |
| Both Pair | 34.6135 | 34.4748 | 218.04 | 214.15 |
| Early Fork Pair | 34.5400 | 34.3713 | 217.39 | 213.65 |
| Strip Fork Pair | 34.4450 | 34.3473 | 217.24 | 213.04 |
| Replay All | 34.6473 | 34.3326 | 217.14 | 213.07 |
| Width Down | 34.3947 | 34.2901 | 216.88 | 213.32 |
| Width All | 34.4238 | 34.2345 | 216.52 | 212.77 |
| Width Pair | 34.3603 | 34.2197 | 216.43 | 212.27 |
| Replay Down | 34.4174 | 34.1924 | 216.26 | 212.23 |

*Table 6. Both GB/s columns are pooled useful rates. Width rebuilds the grouped graph. Down uses short codes only on late down projections, All also uses them on late gate/up, and Pair changes their row layout. Fork replaces layer 1. Strip and Early modify output or early gate/up readers. Both combines those two changes. Non-Width entries use replay.*

## Why no new reader displaced Pair

Fork Pair saved 3,355,560 serialized bytes in layer 1. It won 15 of 28 blocks against Pair at ID delivery, with paired median ratio 1.00224 and pooled ratio 0.99627. With exposure the ratios fell to 0.99894 and 0.99391. The primary passed the 200 and 204.8 tests but missed its comparative criterion. Race included no stock control.

**Selection matters.** Pair led Fork All by just 10.936 ms in total. Each won 14 blocks. In a post hoc check, omitting each block in turn placed the pooled Fork All / Pair ratio between 0.99917 and 1.00128. Pair led in 18 of these 28 recalculations. Its pooled lead is an observation, with little basis for claiming a durable performance difference.

---

# 6. Replication and stock controls

The study named Fifth used a different collector and scoring implementation on the same Mac. Pair was selected in advance after a 12-block development comparison where it led All by 0.28% on total decode time. Their only differences occur in the 28 late gate/up projections. Fifth reversed that small advantage.

| Configuration | Median TPS | Pooled TPS | Useful GB/s | Exposed GB/s |
|---|---:|---:|---:|---:|
| Replay Pair, primary | 34.607 | 34.343 | 217.208 | 213.821 |
| Replay All | 34.654 | 34.456 | 217.924 | 214.349 |
| Replay Down | 34.398 | 34.316 | 217.040 | 213.977 |
| Width Down | 34.084 | 34.128 | 215.849 | 212.886 |
| Matched raw | 24.296 | 22.970 | 145.281 | 144.913 |
| Untouched native | 23.474 | 23.289 | 147.296 | 146.987 |
| Observed stock | 23.566 | 23.441 | 148.258 | 147.937 |
| Identical stock repeat | 23.516 | 21.144 | 133.733 | 133.477 |

*Table 7. Sixteen blocks per row. The last two columns are pooled useful rates. The earlier narrative gave 130.241 for exposed stock repeat. That value excludes KV. The full-credit result above follows the event ledger and original detailed tables.*

## The comparator changes the conclusion

Pair beat untouched native in 16 of 16 blocks for decode and 16 of 16 for the warm request. Native / Pair elapsed ratios were 1.4721 by paired median and 1.4746 pooled for decode. Pooled ratios fell to 1.2374 for the request and 1.1049 with model setup and prime. These ratios measure the entire implementation change. The matched raw control also changes execution details, and the independent effect of compression remains unidentified.

Against All, Pair won eight delivery blocks and seven exposed blocks. Pooled All / Pair ratios were 0.996715 and 0.997535. All also led when challengers were chosen using the other square for the availability test. Pair's superiority criterion failed. Both readers cleared 200 and 204.8 at both endpoints.

## The failed repeat check

Median stock/repeat ratios passed. Pooled decode ratios of 0.902029 and 0.902255 missed the stability band. The repeat in zero-based block 11 took 14.642 seconds versus 5.391 for stock. Its first gap alone took 2.978 seconds. The cause is unresolved. Deleting that block would recover the pooled test, so its inclusion matters. All 302 power and thermal samples showed AC and nominal state. Fifth recorded peaks of 7.554 GB in MLX and 6.452 GB in sampled resident memory across the process. Sampling cannot exclude intervening disturbances.

---

# 7. Sensitivity to the timing boundary

![Figure 1. Decode rates for every Replay Pair request in the two studies.](figures/trials.svg)

*Figure 1. One segment per complete Pair request, ordered within each collection. The endpoints show the cost of waiting for the extra forward and full cache. The 200 reference line applies to useful GB/s. The two studies have different control sets.*

## Cost of making the result available

| Race boundary | Median s | Pooled TPS | Useful GB/s |
|---|---:|---:|---:|
| ID 1 to ID 128 | 3.664 | 34.64 | 219.08 |
| ID 1 through cache exposure | 3.713 | 34.13 | 215.88 |
| ID 1 through laboratory inspection | 4.127 | 30.80 | 194.81 |
| Submission to ID 128 | 11.276 | 11.16 | 70.59 |
| Submission through cache exposure | 11.329 | 11.11 | 70.26 |
| Preparation through exposure | 14.675 | 8.64 | 54.64 |
| Full job through release | 15.335 | 8.25 | 52.19 |

*Table 8. The first three rows credit 127 gaps. The last four credit 128 outputs. Medians are computed on the indicated interval. Adding median component times would give a different statistic.*

The median first ID arrived after 7.619 seconds. Closing and materializing added 1.519 seconds in total over 28 runs. Extending the decode clock through the cache digest alone gave 209.56 useful GB/s. Including the other laboratory checks dropped below 200. With full exposure and no KV credit, Pair still delivered 210.65 pooled and 205.39 in the slowest Race request. Fifth gave 208.64 pooled under this stricter credit.

## Short windows answer a different question

The median Race gap lasted 28.539 ms and the longest 46.692 ms. None of 3,556 lasted 20 ms or less. All 1,792 overlapping 64-gap windows exceeded 200 useful GB/s even with the terminal wait where applicable. At 16 gaps, 27 of 3,136 exposed windows missed 200. Shared gaps prevent treating these windows as additional independent trials.

---

# 8. Development evidence

## From a faster operator to a faster request

The initial design explored texture compression and software packing. Across nine checkpoints the two sampling studies overlapped, leaving 20,152,320 distinct held-out weight positions. The samples favored exponent windows on small groups. In a later layer 18 test, the best texture reader took 0.407 ms of GPU time against 0.367 ms for Short. An early GPT-2 CPU pilot also showed how comparing a parallel implementation with a weaker baseline can overstate the contribution of packing.

| Experiment | Blocks | Decode TPS | Useful GB/s | Statistic |
|---|---:|---:|---:|---|
| Apple, initial packed | 4 | 27.84 | 176.10 | Median |
| Horizon, shape-specific | 4 | 30.55 | 193.21 | Median |
| Crest, fused development | 4 | 32.26 | 204.01 | Median |
| Crest, separate retest | 6 | 32.03 | 202.56 | Median |
| Second, Short Down | 8 | 33.11 | 209.39 | Pooled |
| Third, Replay36 | 10 | 31.72 | 200.64 | Pooled |
| Fourth, Replay36 | 16 | 34.43 | 217.76 | Pooled |

*Table 9. Earlier primary workloads in development order. These studies used the same long prompt under different conditions. Cross-row subtraction cannot isolate the effect of a kernel. The Third rate uses 1,270 gaps in 40.033199792 seconds.*

The first vocabulary projection reached 211.5 useful GB/s, but generation was slower. Initial packed decoding beat untouched MLX-LM by a paired median factor of 1.222. Duplicate stock controls failed. Horizon's battery result fell to 29.92 tokens/s in the AC check. Crest's first separate retest pooled 201.50 useful GB/s, falling to 200.62 through drain. Five of six trials cleared 200. An alternative decoder narrowly led that retest.

## Changes that did not hold up

Second ran its measured jobs on battery after a power change. Third reached a median 214.53 useful GB/s, yet pooled only 197.20 with exposure. The simpler Width36 control pooled 213.53 before exposure. In Fourth, Replay36 cleared 204.8 through exposure on all 16 trials. The changing order argues for keeping the rebuilt graph in the comparison.

We also adapted Binade's two-panel prefetch [5]. The tested readers matched 10,664 kernel outputs including warmups, but none passed the speed rule. Explicit read-ahead took 5.313 ms against 5.141 and 5.107 ms for unchanged copies. A revised attention schedule later peaked at 35.92 tokens/s, then fell to 28.57. Its eight-request pooled rate of 33.49 trailed controls at 34.02 and 34.03. Power changed in block two. The AC-only sensitivity kept the same decision.

---

# 9. What can safely remain unread?

## Certifying a rounding decision

A greedy winner alone cannot establish the original score of a losing token. Normalization uses the whole vocabulary. Similarly, a small hidden activation can still change a downstream word. A valid shortcut needs a certificate at a boundary where the original computation rounds, or it must recover the missing information before accepting the result.

For each candidate row, bound the original ordered FP32 result using the terms already read, a bound on the missing contribution and an allowance for rounding. If both endpoints map to the same BF16 word with the required sign, the interval certifies that word. Otherwise obtain the correction data and replay the ordered calculation. Refuse a missing required packet. The bound must enclose the actual numerical path, including bias and reduction order.

## A successful proof with an unfavorable cost

In a layer 1 feed-forward experiment, a protected evaluator withheld 1,289,392 of 1,482,090 optional packets. It replayed 10,696 rows and corrected 67 tentative errors. All 2,796,032 raw gate/up outputs, 1,398,016 activated outputs and 260,096 downstream outputs matched across 127 inputs. Denying requested data on three challenge inputs produced 4,733 explicit refusals.

| Layer 1 implementation | Gate/up, µs | With down, µs | GFX read MB | Write MB |
|---|---:|---:|---:|---:|
| Small, strongest static | 413.3 | 630.0 | 97.15 | 2.17 |
| Static two-way | 561.1 | 804.6 | 97.19 | 3.24 |
| Selective with fallback | 1,392.7 | 1,674.5 | 97.36 | 4.68 |

*Table 10. Component timing on captured inputs, 508 calls per label and case. GFX counters for the path including down came from a separate pass. These are system-wide channels.*

Withholding **87.00% of optional packets** reduced the logical gate/up volume by just 1.25% against its own static representation. The core, metadata and replays still cost time. The selective path with down consumed 2.66 times the strongest static interval. The measured read counter offered no corresponding improvement.

## How far could a cheaper proof go?

A sampled row-cut analysis gave 113.68 MB of optimistic gross savings per gap with 128-byte transfers and a free choice of ranking. A separate 13-direction calculation inspired by KeyWi [9] gave 385.39 MB before proof costs, or 350.32 MB with two norm fields and 16-bit coordinates. These are estimates for specific panels and representations. They overlap and cannot be added to another codec's savings.

---

# 10. GPU and Neural Engine

## Preserve the result across a device boundary

The first direct half-precision convolution changed 74,034 of 260,096 BF16 outputs. For an exact split, we separated a correction bit from layer 18 weights and decomposed one activation into signed binary digits. Subset sums fit exactly in half precision. The GPU reconciled the integer correction with a bound on the original FP32 accumulation. Ambiguous rows used the original arithmetic. Deliberately corrupted predictions forced 2,048 correct replays.

The live experiments moved corrections for 2,048 vocabulary rows to the Neural Engine. The signed version used three bits per coefficient. The GPU independently checked integer predictions. Dispatch, synchronization, checking, fallback and the unpaid successor remained in the workload. A GPU-only worker at the same handoff helped distinguish the cost of crossing that boundary from the cost of the arithmetic.

| Collection and path | Blocks | Pooled TPS | Exposed TPS |
|---|---:|---:|---:|
| Original split, direct Replay36 | 8 | 34.615 | 34.146 |
| Original split, GPU worker | 8 | 31.612 | 31.198 |
| Original split, checked hybrid | 8 | 31.015 | 30.517 |
| Revised split, direct Replay Pair | 3 | 31.04 | 30.40 |
| Revised split, GPU worker | 3 | 26.37 | 25.85 |
| Revised split, checked hybrid | 3 | 26.75 | 25.49 |

*Table 11. Compare paths within each collection. The revised screen ran on battery, retained all stalls and stopped before a planned 230-job study. The direct GPU path won each matched hybrid comparison. The original signed split made 1,024 predictions. Its 79,936 ambiguous rows forced replay of 155,616 rows because the layout reads pairs.*

## Evidence for hardware activity

Core ML placement preferences alone cannot verify execution. We compared CPU-only, GPU-only and Neural Engine controls, examined prediction receipts, and sampled device-specific controller reads and interrupts. In the revised live screen, two controls showed over 1.7 GB of Neural Engine reads despite issuing no predictions. The registered attribution test failed. That screen cannot independently establish simultaneous execution.

A separate resource test gave both engines ready inputs on disjoint tasks. Hardware counters and interrupts supported joint activity. System reads reached 164 to 165 GB/s, while the best combined rate for finished packed payload was 152.72 GB/s. GPU controls delivered 156.47 and 157.75 GB/s. Those rates use a separate payload definition and exclude a model-level merge. Both engines draw on shared memory. More controller traffic did not translate into more completed work.

---

# 11. Smaller representations

## Entropy coding and the cost of access

The complete matrix census found no positive or negative zero among 3,085,697,024 words. A reversible asymmetric numeral system (ANS) representation achieved 10.80217 bits per weight. On the AC vocabulary-head screen its shared decoder delivered 43.8 useful GB/s against 206.8 for the earlier 12-bit panel and lost all 24 matched blocks. Variable-length decoding introduced dependency and refill costs. The experiment did not isolate their individual effects.

| Representation | Decimal bytes | Scope |
|---|---:|---|
| Original BF16 | 6,171,394,048 | Matrices only |
| Horizon 12-bit | 4,644,559,376 | Matrices, exceptions included |
| Replay Pair | 4,303,090,140 | Matrices, live GPU reader |
| ANS census | 4,166,526,812 | Sum of encoded matrices |
| Repeated-pair selection | 4,093,970,173 | Matrices, CPU recovery |
| Flight | 3,974,580,172 | All 434 tensors, CPU recovery |

*Table 12. Serialized sizes. The full Flight volume and matrix-only representations have different coverage. Runtime footprint, controller transfer and token time require separate measurements.*

## Repeated subsequences and expanded formats

Inspired by grammar-compressed linear algebra [7, 8], we encoded repeated adjacent or lane-aligned word pairs while preserving column identities and arithmetic order. Two complete counters agreed. Granting every eligible duplicate free coverage included 4.574% of words, concentrated in the vocabulary. Actual references saved 1.70 entropy bytes on average and cost 1.93 bytes for an address.

The pair format grew by 8,524,792 bytes against its own literal control. Selecting the smaller format per matrix saved 1,286,378 bytes across only seven winners. A reverse-order rebuild reproduced all 506 records. A separately written inverse recovered every word. A second avenue, exact storage as power-of-two-scaled E4M3 [10], failed a necessary test on every one of 96,428,032 aligned groups of 32.

## The most compact verified archive

Flight restored both original shard digests and passed direct comparison for all 434 tensors. Its standalone inverse took 73.56 seconds, including 54.51 in restoration calls. Selective layer 1 access produced 673,093 disjoint correction runs across the trace. Separately, the 150,994,944-byte KV prefix compressed to 71,281,794 bytes and an independent inverse matched all words. Neither CPU result demonstrates a fast integrated GPU reader.

---

# 12. What 50 tokens/s would require

The Race mean for Pair was 28.870 ms. A sustained 50 tokens/s allows 20.000 ms per interval. This requires 30.72% less time or 44.35% more throughput. At the fixed credit it corresponds to 316.24 **useful** GB/s. Whether a particular implementation can deliver that rate depends on actual transfers and on how much other work can overlap them.

![Figure 2. Per-gap traffic scenarios and a 20 ms budget.](figures/budget.svg)

*Figure 2. Decimal GB per gap. Only Width36 comes from GPU read counters. Pair and Flight are cost models with different boundaries. The markers show transfer budgets in 20 ms at an observed rate and the chip's published bandwidth [4].*

## What the counters measured

In a separate ten-block instrumented schedule, Width36 earned 217.34 useful GB/s at 34.36 tokens/s. The GFX read channel measured 4,576.67 MB per gap, or 157.27 GB/s. GFX writes added 71.98 MB per gap. System reads totaled 161.70 GB/s, including the GPU. These system-wide controller channels can include other processes. They cannot establish the exact physical traffic of Replay Pair in Race.

## Where the 893 MB estimate comes from

A single Pair matrix pass plus mean prior KV would require 222.82 GB/s at 50 tokens/s. A more favorable model assumes one scan of Flight with selective layer 1 access, a compressed prefix, BF16 suffix, input lookup and a new KV write. This costs 4,038.323 MB per gap, or 201.916 GB/s. Applying Width36's rate as a sensitivity gives

```
20 ms × 157.272 GB/s = 3,145.44 MB available
4,038.323 - 3,145.44 = 892.883 MB remaining to remove
```

Including the unpaid successor raises Flight to 4,070.218 MB, requiring 203.51 GB/s. Even a 204.8 GB/s scenario leaves only 25.78 MB before other traffic. These estimates grant free decompression and ideal reuse. They identify the scale of a useful next experiment. A complete GPU implementation would still have to pay for those operations.

---

# 13. Interpretation and open problems

## Relation to earlier work

Reversible exponent coding appears in NF12, Binade and DFloat11 [5, 6, 11]. Our result depends on the cost of expanding operands in the exact reduction that consumes them. A smaller interchange file can require additional transfers or a serial decode. Published results on other chips, quantized targets, different batch sizes or prompts cannot serve as control measurements here. Grammar compression [7, 8] and directional certificates [9] inspired separate tests of redundancy and selective access.

The closing review on 28 December 2026 logged 79 search groups across Exa, Parallel, web and academic full-text retrieval. Its 731 distinct normalized URLs include duplicates of the same research and irrelevant results. We followed leads from preprints, author code, engineering reports, benchmark repositories, forums and practitioner discussions. Search coverage was limited by indexing delays, unavailable queries and inaccessible posts. The review establishes no priority claim.

## Which paths remain plausible?

**Avoid a large, contiguous part of the core.** The strongest selective test skipped optional refinements while leaving almost the entire core intact. A new reader would need cheap, conservative certificates for whole transfer units. It must preserve every required output, including losing logits, and recover ambiguous rows in reference order. The next screen should measure transferred bytes and complete operator time together.

**Keep dependencies local.** A GPU-native predictive codec could outperform the CPU archive if it reconstructs predecessors without rereading or writing most of a tensor. Additional tests of transposed up/down signs suggested only 4.24 MB gross savings per scan before paying for the predictor. A complete first-layer QKV lookup also worked, but its 584,064,544-byte table and shared head narrowly lost to both controls through exposure. A proposed gain needs an explicit budget for its auxiliary state.

**Test generalization and startup separately.** New enrollments should hold Pair and All fixed against native and duplicate stock controls, preserve the original workload as the primary, and report new prompts and devices separately. Capture memory pressure, power transitions and wall time across sessions. The prompt-to-first-ID cost deserves its own experiment. Even a zero-time decode could not bring the median 7.619-second prefill interval inside the 4.047 seconds allowed by 200 useful GB/s for the complete request.

## Conclusion

On this device and trace, exact packed inference sustained 34.64 tokens/s and 219.08 useful GB/s. The separate same-host collection supports the 200 crossing. The nearest readers changed order, the stricter repeat control failed, and no tested solution attained 50 tokens/s. We retain Replay Pair as the reference implementation and leave the broader limit open.

---

# A. Reproducing the evidence

## Offline audit

The companion archive contains source, the frozen IDs, experiment plans, direct-comparison receipts, timing ledgers, failed attempts and four derived CSVs. From the extracted project root, use Python 3.11 or newer. The following commands read existing observations without loading the checkpoint.

```
python3 -B -S paper/audit.py
python3 -B -S paper/audit.py --full
```

The first command checks seven pinned files and reconstructs 520 measured requests and 66,040 intervals. The extended command also executes both Race readers, checks their table, runs 24 Fifth tests, reconciles two scoring methods and rechecks Flight and grammar records. The audit uses summed nanoseconds. Each nanosecond denominator converts bytes directly to decimal GB/s.

| Study and interval | Gaps | Summed ns | TPS | Useful GB/s |
|---|---:|---:|---:|---:|
| Race, delivered | 3,556 | 102,661,557,001 | 34.638088 | 219.075908 |
| Race, exposed | 3,556 | 104,180,625,461 | 34.133026 | 215.881540 |
| Fifth, delivered | 2,032 | 59,168,168,291 | 34.342790 | 217.208239 |
| Fifth, exposed | 2,032 | 60,105,577,626 | 33.807179 | 213.820649 |

*Table 13. Unrounded time denominators for Replay Pair. Each trial earns 803,238,350,848 bytes. The 127-gap credit stays fixed when exposure is added.*

## A fresh measurement has more dependencies

The original development Mac retains the checkpoint, compiled extensions, packed matrices, private references and runtime under `.texel/`. The archive excludes those assets. The companion guide documents the local asset check, new proof, registration, fresh collection and scoring commands, plus the installation and archive-building records. A fresh machine needs those assets reconstructed and its environment independently validated.

```
Model     Qwen/Qwen2.5-3B-Instruct
Revision  aa8e72537993ba99e69dfaafa59ed015b17504d1
Prompt    evals/apple/prompts.json   (key 4096)
SHA-256   8fc87eeeed0057babd5561c1fa41465009480048a40d296a5f4d6a0b244f38f0
```

The fingerprint identifies the entire prompt file. Local checksums detect changes to these artifacts. They cannot authenticate the original host or repeat floating-point inference. The paper's consolidation added no new timed runs. Both acquisitions share the same hardware, model factories and development input.

---

# B. References and evidence map

## Primary references

[1] Qwen et al. [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115v2). arXiv 2412.15115, version 2, 2025.

[2] Qwen. [Qwen2.5-3B-Instruct, checkpoint tree](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1). Hugging Face, pinned revision in Appendix A.

[3] MLX contributors. [Metal matrix dispatch](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/matmul.cpp) and [GEMV kernel](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/kernels/gemv.h). MLX v0.33.0. See also the [generation iterator](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/generate.py) in MLX-LM.

[4] Apple. [MacBook Pro technical specifications, M1 Pro chip](https://support.apple.com/en-us/111901). Published memory bandwidth of 200 GB/s.

[5] G. Shafir. [Binade design and R4 representation](https://github.com/GuyShafir/binade/blob/b8a0afa207627244997388a7012759f17469545b/DESIGN.md). Implementation revision b8a0afa, 2026.

[6] T. Zhang et al. [70% Size, 100% Accuracy. Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float (DFloat11)](https://arxiv.org/abs/2504.11651v3). arXiv 2504.11651, version 3, 2026.

[7] P. Ferragina et al. [Improving Matrix-vector Multiplication via Lossless Grammar-Compressed Matrices](https://arxiv.org/abs/2203.14540v2). arXiv 2203.14540, version 2, 2022.

[8] F. A. Louza, G. Manzini and G. P. Telles. [Hybrid Compression for Memory-Efficient Matrix-Vector Multiplication](https://arxiv.org/abs/2611.18792v2). arXiv 2611.18792, version 2, 2026. [Author implementation](https://github.com/felipelouza/mm-repair-hybrid/tree/7f090f5ef61c41ce71a0de5b894cf35e0e31e4b5).

[9] Y. Gao et al. [Loose Bounds Move Bytes. Certifying Quantized KV Cache Reads](https://arxiv.org/abs/2612.31856v1). arXiv 2612.31856, version 1, 2026.

[10] ninfer-3090 contributors. [NemoChonk storage experiment](https://github.com/ashalliants/ninfer-3090/pull/838). Pull request 838, December 2026.

[11] dphnAI. [NF12 format specification](https://github.com/dphnAI/nf12/blob/master/docs/SPEC.md). Software design reference.

## Primary local records

| Subject | Relative path under evals/crest/ |
|---|---|
| Contract and controls | METHODS.md, RECORD.md, ../APPLE.md |
| Layout and numerical path | compact/, clasp/duet/, clasp/replay/, bits/, trail/ |
| Tables 1, 5, 6, 8 and 13 | prism/race/PLAN.md, RESULTS.md, TABLES.md |
| Tables 5, 7 and 13 | fifth/PLAN.md, TABLES.md, records/first/ |
| Development and selection | witness/, second/, third/, fourth/, PAIR.md |
| Selective reads | parallax/tree/star/adaptive/gpu/fused/ |
| Hybrid and counters | tandem/live/, tandem/latch/, tandem/traffic/ |
| Compression | prism/flight/, prism/cache/phrase/, finalpass/ |
| Review and exclusions | DECISIONS.md, finalpass/README.md |

*The reproduction guide links the exact logs, scripts and local checks. The full literature and practitioner search record accompanies the primary references above.*
