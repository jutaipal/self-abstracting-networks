# Functional alignment before hierarchical primitive transfer

[Neuron_alignment.pdf](Neuron_alignment.pdf) · [Frozen protocol](PROTOCOL.md) · [Alignment API](../../san/hasa/neuron_alignment.py) · [Full records](results/) · [Earlier transfer study](../primitive_transfer/README.md)

**No reliable compression advantage over shuffling.** Matching improved held-out response correlations to 0.51 in both layers. The aligned four-round program kept every ordinary decision. Its 100-byte permutation code more than consumed the 76.25-byte mean gain over unaligned transfer. With the same alignment charge, 36 of 39 donor shuffles and 25 of 39 image-pair shuffles tied the real program. The test is specific to the frozen writer, architecture, split and error limit.

2027-01-01 · math-graph-rank-splits · Codex, GPT-6. Baseline `f0a9652eb87041be971d4dbca8e98d52c01704eb`. Protocol `bbd4bde825288cb52bdb930f704c83aea928d637`. API `eaf5496cf5b8fe45b3c31aea3f626acd418b246d`. Experiment and NA-01 `14dde61f4e1353e76e0c2c1c47ac5907d677f5d0`. Selection, scores and nulls `af2879297e477e2c6971ba5aae21b100faa1c9c6`. Bundles through `fdd61ff9feffd8c62fea1f3856a89698e6ca1ccd`.

## Question and design

> OK, can you derive the functional neuron alignment from the data itself, then repeat the hierarchical primitive transfer between independently trained networks? Does it now beat shuffled controls after accounting for the MDL of alignment?

The [previous fitted models and row manifest](../primitive_transfer/results/) are fixed. We verified their hashes, disjoint indices and minimum raw-pixel Euclidean distance of 10.0995 between splits. Four float32 ReLU MLPs (75101–75104, 64 → 96 → 64 → 10) shared 582 training and 133 validation images. Eight separate fits (75201–75208) shared 585 other training images and 134 other validation images. No refitting. Donors and recipients use disjoint examples. All eight recipients share one test block of 357 digit images. It was evaluated in earlier work. Handwriting author IDs are unavailable. The 2,856 predictions are repeated measures. This is a paired exploratory study with no claim of generalization to new writers or tasks.

We fixed the first donor as reference. On the first 384 donor training examples, remove the mean of each neuron's activation trace and normalize to unit length. A constant trace contributes zero. For reference neuron i and candidate j let the score be

$$S_{ij}=0.9\,\langle a_i,a'_j\rangle+0.1\,\langle z_i,z'_j\rangle,$$

where a and z denote the standardized post-ReLU and pre-ReLU traces. Minimizing the summed weighted squared distances is equivalent to maximizing the sum of scores under a bijection, since the sum of the squared norms is invariant under permutation. Solve the assignment independently in each layer. Pre-activations provide a second signal for rarely active units. These weights and reference are design choices fixed before evaluation. Only the maps are inferred. No class labels, predictions, validation or test inputs enter the assignment. The 198 remaining donor training images are held out of matching only.

For row-vector activations, transform each matrix to $P_{l-1}^T W_l P_l$ and each bias to $b_l P_l$, fixing image and output axes. Since ReLU commutes with permutations, the intermediate factors cancel in real arithmetic. Under float32 the largest observed logit difference from permutation alone was 0.00000763, with no class changes across both test conditions. All 12 networks recovered their 1,920 deliberately permuted units in aggregate (seeds 94000 + model ID), including bit-exact restored logits. This positive control tests a known symmetry. It leaves uniqueness across fits unresolved. For method background see Ainsworth, Hayase & Srinivasa, [Git Re-Basin](https://arxiv.org/abs/2209.04836), §3.1, ICLR 2023.

| Mean over eight recipients | First hidden layer | Second hidden layer |
|---|---:|---:|
| Fitted post-ReLU correlation | 0.5765 | 0.5451 |
| Held-out correlation | 0.5101 | 0.5099 |
| Original order, held out | 0.0257 | 0.0007 |
| Shuffled image pairs, held out, 39 draws | 0.0165 | 0.0173 |
| Exact assignment agreement between two 192-image fits | 41.93% | 48.63% |
| Units varying on held-out probes | 86.50 / 96 | 52.75 / 64 |

## What is charged

The new opt-in API leaves the default writer and neutral prices unchanged. Rank the permutations jointly as $r_{96}64!+r_{64}$ using zero-based factorial ranks. The range requires $\lceil\log_2(96!64!)\rceil=795$ bits or 100 bytes after padding. One length byte appears in **every** arm, including original order (zero length). The inverse follows from the code. No second map is needed. Expansion in the original order recovers the **approximate** weights with exact biases. The standalone graph already contains its library, coefficients, topology and bias data. Neither donor checkpoints nor calibration images are needed by the decoder. Archiving the three nonreference donor maps as well would add 300 bytes shared, or 37.5 bytes each across eight recipients, assuming known widths. All numbers refer to raw codes under a common decoder, excluding research logs and ZIP metadata.

| Per recipient at e = 0.005 | Bytes | Gain over original order |
|---|---:|---:|
| Dense with common length byte | 52,418 | — |
| Original order with transfer | 21,665.25 | 0 |
| Aligned, prediction only | 21,589 | 76.25 |
| Aligned, order recoverable | 21,689 | −23.75 |

Across the eight models the gross savings were 0, 0, 0, 0, 610, 0, 0, 0 bytes. Only 75205 paid for its map. A [post hoc check](optional_order.py) picked the shorter feasible program per recipient using the existing length byte and favouring original order on ties. That gave 21,601.5 bytes, with one changed class and eight ordinary passes. Applying this same choice to both nulls, 38/39 weight shuffles and 39/39 image shuffles tied that length and all panels passed. This saving is consistent with trying a second order. Omitting maps from all aligned and matched-null arms leaves both ranks unchanged.

## Writer and prediction checks

Align the donors before learning shared slopes. Their vocabulary grows through 256, 320, 384 and 448 entries. Each merge builds on two retained children over adjacent input blocks, giving widths 2, 4, 8 and 16. ReLU boundaries stay fixed. See the [earlier derivation](../primitive_transfer/README.md) for the amplitude update. The primitive table costs 1,802 bytes within the 21,588-byte tree. The fully merged program makes 6,464, 3,232, 1,616 and 808 calls by level, with 808 remaining amplitudes. Mean multiplies decrease from 12,928 dense to 12,457.75. This is a storage comparison. No latency benefit is claimed.

Each trajectory keeps one penalty from the recorded 12-value grid and chooses a prefix. Minimize raw bytes, then measured error, then candidate index. Require joint relative Frobenius weight error ≤ e after decoding, unchanged validation decisions and at most 0.001 nats added mean validation negative log likelihood (NLL). Use a literal fallback if necessary. None was needed. Validate against the original unpermuted model. All choices are saved before the benchmark scores its test predictions. The original-order tree hashes equal the previous study's at both tolerances. A test pass requires no accuracy loss and at most 0.001 nats mean added NLL for that model. A changed class can still count as a pass.

| Arm | Bytes at 0.5% | Ordinary passes / 8 | Class changes | Left passes / 8 | Bytes at 0.25% | Ordinary passes / 8 |
|---|---:|---:|---:|---:|---:|---:|
| Aligned, equal prices | 21,689 | 8 | 0 | 4 | 24,965.5 | 8 |
| Original order | 21,665.25 | 8 | 1 | 5 | 24,788.25 | 8 |
| Shuffled donor weights, first draw | 21,689 | 7 | 2 | 6 | 24,902.875 | 7 |
| Shuffled image pairs, first draw | 21,772.25 | 8 | 2 | 3 | 24,935.625 | 8 |
| Fixed geometric grid | 19,190 | 7 | 2 | 5 | 23,968.125 | 7 |
| Fresh recipient library | 21,689 | 7 | 3 | 4 | 24,806.75 | 7 |
| One round | 35,762 | 8 | 1 | 4 | 35,762 | 8 |
| Require witnessed higher expressions | 35,762 | 8 | 1 | 4 | 35,762 | 8 |
| Math price 2 | 21,689 | 8 | 0 | 4 | 24,543.875 | 8 |
| Cycle 1, 0.5, 2, 1 | 21,689 | 8 | 0 | 4 | 25,450.375 | 8 |
| Cycle 1, 2, 0.5, 1 | 21,689 | 8 | 0 | 4 | 24,620.625 | 8 |
| Math price 0.5 | 21,689 | 8 | 0 | 4 | 25,029.125 | 8 |

At 0.5% the aligned programs used 0.2861% mean weight error. Ordinary accuracy stayed at 86.7647%, mean NLL moved from 0.704180 to 0.704325 and the largest per-model increase was 0.000968. Mean calibration error moved from 0.07080 to 0.07031, mean worst-class recall stayed 0.71181 and mean confident errors stayed 15.5. Shifting images one pixel left changed 10 of 2,856 decisions relative to the same shifted dense inputs. Mean accuracy moved from 39.356% to 39.391%, mean NLL from 3.75730 to 3.75815. Four models missed the gate. At 0.25% one ordinary decision changed. Both cycles and both other fixed prices reproduced the neutral **bytes** for all eight at 0.5%. The 0.25% sweep favoured constant price 2 among those schedules. No price was selected on test data.

## Paired controls and statistical interpretation

Each of 39 draws (87101–87139) keeps the entire eight-model panel together. For the weight control, shuffle entries within each incoming donor weight vector, preserving every value, then relearn the vocabulary. For the image control, apply a fresh permutation of recipient probe rows consistently to all units and layers of that recipient. Leave donor signatures and vocabulary fixed and solve the assignment again. Both controls pay 100 bytes per map. Each draw uses independent streams indexed by draw and network within the relevant group. The statistic is the panel's mean ordered code length at e = 0.005. The one-sided Monte Carlo comparison is $(1+\#\{T_b\le T_{real}\})/40$, with Bonferroni adjustment for two comparisons. These conditional shuffles assess specific null mechanisms. Their validity as population tests would require exchangeability under those nulls.

| Control | Mean bytes | Range of panel means | Tied / 39 | Raw p | Adjusted p | Ordinary passes / 312 | Shift passes / 312 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scramble donor weights | 21,701.42 | 21,689–22,093.75 | 36 | 0.925 | 1.000 | 277 | 154 |
| Break image pairing | 21,779.29 | 21,689–22,301 | 25 | 0.650 | 1.000 | 304 | 165 |

The lower observed mean is driven by a few longer runs. Even requiring every recipient in a tied panel to pass the ordinary test leaves 8 donor shuffles and 19 image shuffles tied. We keep all failures in the primary comparison. A fixed grammar prefix pays for masks throughout. Each additional full merge removes a four-byte amplitude and adds at most two bytes of index. The control runner uses this bound only if the fully merged last prefix beats all other fully merged prefixes, passes both gates and beats the literal reference. Otherwise it evaluates the full grid. SHA-256 checks against exhaustive runs passed on all eight real programs and all 16 first-draw controls.

## What transfers?

Using forced four-round trees, compare an entire ordered expression with donor expressions at the same layer, input block and output, then anywhere in the bank for its width. Exact matches require identical ordered tokens. For a candidate direction d and local weights x, the best real scale is $x^Td/(d^Td)$. Its relative residual is $\sqrt{1-\cos^2(x,d)}$. The local 0.5% bound is deliberately separate from the network-wide budget. This audit uses the first draw of each control.

| Inputs | Blocks | Aligned exact anywhere | Within 0.5% anywhere | Exact at position | Within 0.5% at position | Mean best absolute cosine at position, real / image shuffle |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 25,856 | 3 | 13 | 0 | 0 | 0.717 / 0.710 |
| 8 | 12,928 | 0 | 0 | 0 | 0 | 0.537 / 0.517 |
| 16 | 6,464 | 0 | 0 | 0 | 0 | 0.408 / 0.374 |

Four-input exact matches anywhere numbered 3 for shuffled weights, 4 for shuffled image pairs and 2 for original order. Corresponding approximate counts were 18, 13 and 15. None of these arms yielded a larger whole expression within the local tolerance. The slightly stronger directional agreement after matching is descriptive.

**Goal.** Learn a correspondence that shortens a complete, predictive description of another model.

**DISPROVEN on this panel.** Permutation matching alone was insufficient for the specified win. The current writer codes scalar directions at fixed widths and groups adjacent inputs. Once every merge is possible, it earns no extra bits from better-matched positions. Inactive units, low split agreement and the lack of almost identical whole blocks also limit interpretation.

**DEFERRED.** A conditional code might use a matching donor block to predict a short correction. A necessary condition for improvement over a comparator of length B is that the resulting reference, corrections, library and wiring together use fewer than B − 800 bits, after cancelling common headers. Any additional side information must be paid. Permutation symmetry alone gives no guarantee.

**Next falsification.** Freeze a predictor of the residual per block, compare with local coding and the same two rematched shuffles on new disjoint fits and a fresh test block. Count every reference, shared predictor, map and correction. Retain a matched block only when it reduces total held-out cost at fixed error and predictive gates.

## Reproduction and audit

From the repository root with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. ReportLab 4.4.10 is needed for the brief only. Use the committed checkpoints. Compressed-byte repeatability was checked on this host.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
nohup python3 -m unittest discover -s tests -p test_neuron_alignment.py
nohup python3 -m benchmarks.aligned_transfer.study "$out"
nohup python3 -m benchmarks.aligned_transfer.controls "$out"
nohup python3 -m benchmarks.aligned_transfer.bodies "$out"
nohup python3 -m benchmarks.aligned_transfer.replay "$out" "$out/recheck"
nohup python3 -m benchmarks.aligned_transfer.verify "$out" "$out/recheck"
nohup python3 -m benchmarks.aligned_transfer.optional_order "$out"
nohup cmp "$out/optional_order.json.gz" benchmarks/aligned_transfer/results/optional_order.json.gz
nohup python3 benchmarks/aligned_transfer/brief.py
```

The opt-in call `aligned, order = align_neurons(reference, candidate, X)` accepts a common, unlabelled probe matrix in original input units. Use `encode_ordered(program, order)` for a standalone code and `graph, order = decode_ordered(blob)` to recover it. For an ordered payload `order.inverse().apply(graph.expand())` restores the original neuron axes. A zero map length returns `None`. The pilot accepts hidden widths up to 255 and at most 255 bytes of map payload.

[NA-01](../../BUGS.md) stopped the first draft at timing export after the maps and choices were saved. After approval, standardizing timing keys and adding a regression test allowed a fresh run. Both original frozen files matched byte for byte. Replaying the original choices via individual sessions reproduced all 192 SHA-256 hashes, the complete scores, 40 saved program payloads, 80 logit arrays and eight label arrays. Both independent control runs and both body audits matched byte for byte. The replay shares the decoder and numerical kernels with the search. The local regression suite ran 61 tests including five new ones.

The [results directory](results/) holds the audit maps, serialized vocabulary and candidate traces, selected indices, decoded scores with per-class and tail metrics, the frozen and evaluated shuffle panels, expression counts, optional-order choices, timing data and eight ZIP bundles. Each ZIP contains five primary programs and the label and score arrays. In the traces only candidates that reached validation have validation fields. Timing is excluded from deterministic comparisons. Panel preparation took 0.646 s and the aligned search averaged 0.461 s per recipient across both tolerances together on this run. Selection file SHA-256 is `240deda843ea24dfb982573c55a8505f619cdb270260963989538534e1835244`.

**Follow-up.** [Approximate transfer and hierarchical residuals](../residual_transfer/README.md) lets a partial match reduce the cost of correcting a recipient. Matched donors saved 34–39 bytes over the two planned shuffles on the first panel. The corresponding local code was 1,690 bytes smaller at identical predictions.
