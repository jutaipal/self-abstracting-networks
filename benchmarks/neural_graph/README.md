# Reversible compression of trained neural networks

[Follow-up on ordinary float32 networks](../float_primitives/README.md) learns shared directions at a specified error limit and measures class changes, probability quality, deferral and speed.

[Three-page research brief](Neural_graphs.pdf) · [Frozen protocol](PROTOCOL.md) · [Call-price follow-up](CALLS.md) · [Machine records](results/) · [Neural archive](../../san/hasa/neural_archive.py) · [Shared signed sums](../../san/hasa/neural_graph.py)

**Practical recommendation.** For a trained float32 ReLU multilayer perceptron, save the smallest lossless archive and execute the original arithmetic after decoding. For an already ternary network, save packed weights and compile the executable graph once with `prices=(1.,)`. Reuse the plan for repeated inference. Keep the original model as the reference. On these networks hierarchy paid, cycling did not improve it. There is no change to default H-ASA activity, prediction, or model selection.

## Reproduce one case without training

Run at the repository root on the research branch. The archives in [74101.zip](results/74101.zip) contain both trained models, the standalone signed graph and predictions.

```bash
nohup python3 - <<'PY'
from zipfile import ZipFile
from san.hasa import read_archive, write_archive, read_sums, write_sums
with ZipFile("benchmarks/neural_graph/results/74101.zip") as f:
    float_net = read_archive(f.read("float74101.snr"))
    net = read_archive(f.read("int74101.snr"))
    saved = read_sums(f.read("int74101.sgn"))
    assert write_archive(float_net)[0] == f.read("float74101.snr")
    equal, _ = write_sums(net, prices=(1.,))
    cycle, trace = write_sums(net, prices=(1., .125, 8., .125, 1.))
    assert equal.code() == cycle.code() == saved.code()
    assert write_sums(cycle.restore(), prices=(1., .125, 8., .125, 1.))[0].code() == cycle.code()
    print(len(cycle.code()), sum(layer.additions for layer in cycle.layers))
    print([s["definitions"] for s in trace["layers"][0]["steps"]])
    alternative, _ = write_sums(net, pricing="calls", staged=True,
                                 prices=(1., .5, 1.5, .5, 1.))
    print(len(alternative.code()))
PY
```

Expected output includes 11,113 bytes, 4,650 signed additions, first-layer definition counts [0, 144, 144, 40, 144, 144] and 11,223 alternative bytes. For your own weights, construct `DenseReLU(tuple(W), tuple(b), divisor)` with matrices in input-by-output order and one bias per output. Hidden activations are ReLU. The last layer is linear. Float32 matrices and biases use input divided by the divisor. Ternary int8 matrices and int32 biases use integer inputs with output divided by the divisor. Feed a two-dimensional batch to `.logits(X)`. The public entry points live in `san.hasa`. This opt-in compiler runs after fitting and does not train or quantize a supplied model.

## Exactly what changed

**A real primitive.** In layer 1 of seed 74101 the writer stored symbol 71 = pixel 7 + pixel 59, then symbol 86 = pixel 3 + symbol 71. Fifteen neurons refer directly to 86 with either sign. IDs start at one. These are shared arithmetic operations within one layer. Their interpretation as visual concepts and transfer to other models are untested.

**Certificate.** At each output replace a consistent pair of signed terms by one signed call. Earlier references form an acyclic graph. Each expansion must have disjoint support within an output. The decoder expands in reverse order and rejects overlapping contributions and unused symbols. After every pass, the writer compares each coefficient against the frozen matrix. Thus each preactivation is identical by distribution of the sign through the sum. Keeping biases and the ReLU boundary fixed preserves all later activations by induction. For each layer with width d, the integer evaluator checks the bound d times the previous absolute bound plus the largest absolute bias against the int64 limit. The final division is unchanged. The guarantee applies to accepted inputs. This avoids reassociating floating-point dot products, which could change rounding.

**Byte accounting.** SGN1 starts with 9 bytes, including depth and divisor. For a layer with h outputs, k definitions and L readout references the charge is 6 + 6h + 4k + 2L bytes. It includes three 16-bit counts, all int32 biases, two signed int16 references per definition, output lengths and every call. The circuit executes k + L signed additions per example, accumulating into each bias. The bit ledger allocates one sign bit to mathematics and 15 address bits to graph wiring per reference. Definition bits are a subset of the bill. Never add them twice. Prices only steer proposals. The winning complete program pays actual bytes, then breaks ties on additions. Source code, inference scratch memory and the shared decoder are outside the model bill for all methods.

For coefficient rows u and v, the larger of the same-sign and opposite-sign joint counts is (|u| · |v| + |u · v|)/2. A definition used c times saves c – 1 additions and 2c – 4 bytes. With definition price p its search saving in words is c – 2p. This changes eligibility but preserves the ranking at a given state. The writer can inline expensive leaves, renumber the survivors and mine again. The follow-up instead charges original references 1 and references to learned symbols r, including in definitions. A pair with operand prices a,b saves c(a+b–r) – a – b weighted words. This can change the ordering. No arbitrary fee is added to either language.

SNR1 is a separate storage format. It pays the mode, dimensions, divisor, per-layer lengths and tags, all biases and all coefficient data. For float32 a per-layer high-bit dictionary stores a code, an escape for missing heads and every low bit. Varying the price changes dictionary sizes, e.g. 31 → 63 → 7 → 63 → 31 entries in the first layer of 74101. The catalogue is fixed and the neutral selection is deterministic. For ternary weights five base-three digits fit in one byte. A portfolio compares raw, byte-shuffled and bit-shuffled layouts with raw, zlib and XZ wrappers against the specialized codecs. Counts include the selected wrapper. These are weight encodings. Only the signed graph eliminates arithmetic.

## Locked pilot

Digits from scikit-learn, 64 → 96 → 64 → 10, two hidden layers, paired seeds 74101–74104. Float and ternary models were trained separately. Adam over 70 epochs, batch 64, validation NLL checkpoint. The ternary model uses straight-through gradients and divisors 4, 8, 8 after 1/16 input scaling. The frozen integer logits use divisor 4096. Compression sees weights alone. The 1,169 training, 267 validation and 357 locked test rows are contiguous blocks after purging earlier examples within raw-pixel Euclidean distance 10 of later blocks. Each cross-split minimum was 10.100 rounded. Test covariates entered the prespecified duplicate filter only. Writer identities are unavailable. The one-column right shift is a paired stress test with zero fill. Neither shifted images nor training seeds supply independent test cohorts.

| Model | Test accuracy | NLL | ECE | Worst recall | Confident errors / 357 | 99th NLL percentile | Error AUROC | Shift accuracy | Shift NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 89.92% | 0.389 | .048 | .694 | 0 | 4.28 | .920 | 47.62% | 2.045 |
| Float32 | 89.78% | 0.381 | .048 | .701 | 10.75 | 6.09 | .928 | 53.15% | 2.517 |
| Ternary | 89.50% | 0.392 | .023 | .681 | 4.50 | 4.84 | .912 | 53.57% | 2.119 |
| Permuted train labels, float | 4.76% | 2.342 | .097 | 0 | 0 | 2.92 | .349 | 7.00% | 2.399 |
| Permuted train labels, ternary | 6.72% | 2.323 | .065 | 0 | 0 | 2.65 | .464 | 5.60% | 2.324 |

Means over four runs except the linear baseline and the single permuted-label pair (74101, label seed 75002). NLL is in nats. ECE uses ten equal confidence bins. The descriptive high-confidence threshold is 0.90. Mean loss on confident errors was 4.73 and 5.00 respectively for the two neural series. AUROC flags any error using one minus confidence. The linear baseline matches the neural accuracies closely. The pilot tests preservation of a function, including its errors. All ten models recovered every parameter bit and matched all 7,140 ten-component logit vectors exactly, including 3,570 shifted vectors. All four signed plans per integer network matched the same reference in Python and C. The nonlinear positive control also matched an independent absolute-value formula on all 625 integer inputs.

| Storage in bytes, four-seed mean | Dense raw | Dense zlib | Best generic tested | Specialized winner |
|---|---:|---:|---:|---:|
| Float32 | 52,426 | 48,641.50 | 45,246.25 bit shuffle + zlib | 44,653.75 prefix dictionary |
| Ternary | 13,642 | 3,672.25 | 3,542 bit shuffle + XZ | 2,947.75 packed trits + zlib |

The reductions against dense bytes are 14.83% and 78.39% respectively. Relative to the strongest generic layouts tested, these are 1.31% and 16.78%. The ternary archive is a different trained model from the float archive. The execution plan is larger than the packed weights. Store one representation or count both if retaining both.

| Executable ternary graph | Definitions | Signed adds | Program bytes | C batch ms | Search ms |
|---|---:|---:|---:|---:|---:|
| Sparse, unshared | 0 | 9,611.25 | 20,269.50 | 1.462 | 3 |
| Flat sharing | 330.25 | 5,674.25 | 13,056 | 1.076 | 131 |
| Nested, equal prices | 384 | 4,653.75 | 11,122.50 | 0.905 | 211 |
| Nested, definition cycle | 384 | 4,653.75 | 11,122.50 | 0.872 | 353 |
| One incoming shuffle per seed | 384.75 | 5,145.75 | 12,108 | — | — |

Flat motifs use only original inputs. Nested motifs reach depth 5–6. Sharing cuts signed additions 51.58% versus sparse and 17.99% versus flat. Graph bytes fall 45.13% versus sparse. Means of seven-block medians for a batch of 357, nine warm calls per block in the same C kernel, including output division. Preparation and training excluded. Equal and cycling programs are byte-identical, so their timing difference is noise. The dense float32 NumPy reference averaged 0.269 ms. No general speed advantage over optimized dense inference follows. Whole-process peak RSS was 169.4 MiB. Timing varies between runs.

## Does shifting price help?

The original five visits used prices 1, 0.125, 8, 0.125, 1 against five equal visits with a 144-definition per-layer cap. Seed 74101 cycled from 383 definitions to 105 and back to 383, with 4,650 → 6,314 → 4,650 additions. Every selected plan came from the first neutral pass. The cheap phase cannot create one-use definitions and the hidden layers had filled their caps. This test falsifies an extra benefit for the tested schedule.

After seeing this result we specified [another comparison](CALLS.md), opening the same 144 slots over five stages. These reused models supply exploratory evidence only. All decoded coefficient arrays matched. All 25 runs reproduced both sets of logits. Prices steer the writer, while layer selection always uses actual serialized bytes.

| Price for learned references | Program bytes | Signed additions | Search ms |
|---|---:|---:|---:|
| 1 throughout | 11,122.50 | 4,653.75 | 315 |
| 0.5 throughout | 11,394 | 4,785.75 | 323 |
| 1.5 throughout | 11,575 | 4,908.50 | 356 |
| 1, 0.5, 1.5, 0.5, 1 | 11,217.50 | 4,702.25 | 358 |
| 1, 1.5, 0.5, 1.5, 1 | 11,194 | 4,689.50 | 295 |

Both cycles changed the graph and lost to neutral pricing on each of the four models. This leaves open whether richer operator families or overlapping alternatives reward repricing. The current compiler is greedy and no global optimum is claimed.

## How much sharing survives chance?

The extra [permutation diagnostic](results/shuffle.json) uses one neutral pass, frozen models and 39 paired draws (82001–82039). Within each output column permute input positions independently. Apply the same coordinate permutations across seeds. The test statistic is the four-seed mean signed addition count. Each output keeps its exact count of −1, 0 and +1 values. For the trained models this statistic was 4,653.75 compared with a shuffle mean of 5,142.76 (range 5,114.25–5,157), 9.51% fewer additions. The exploratory lower-tail Monte Carlo value is (1 + 0)/40 = 0.025 under this exchangeability null. The permuted-label network used 4,536 compared with 4,521.33 shuffled (p = .85). Its baseline has fewer nonzeros, so compare it only to its own shuffles. Float32 with permuted labels still compressed to 44,648 bytes.

About 90% of the absolute addition savings survived randomization. The 489 additional saved operations may reflect alignment of inputs, e.g. common blank pixels, hidden-unit usage or spatial dependencies. This null destroys those properties. It does not separate semantic reuse from frequency effects, establish independent-writer generalisation or show that primitive transfer works. The shuffle test was added after the first outcomes. The two values are descriptive and unadjusted.

## Verification and provenance

2027-01-01 · `math-graph-rank-splits` · [protocol](https://github.com/jutaipal/self-abstracting-networks/commit/a1c1c13a951d64da0318bbe741b3c9df753007fe) · implementation 48c15501 · primary records e9964a2f · frozen model bundles 30899d92 · follow-up plan a306586d · calls and permutation code 3d450fd2. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, GCC 14.2.0, Linux x86-64. The graph API is bounded to small networks, with at most 2,048 input plus candidate slots per layer, 32 layers and four million decoded matrix entries. All procedures here are local CPU runs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=benchmarks/neural_graph
out=$(mktemp -d)
nohup gcc -std=c11 -Wall -Wextra -Werror -O3 -shared -fPIC "$d/sum_kernel.c" -o "$out/kernel.so"
nohup python3 -m benchmarks.neural_graph.pilot "$out/raw" "$out/kernel.so"
nohup python3 -m benchmarks.neural_graph.pack "$out/raw" "$out/results"
nohup python3 -m benchmarks.neural_graph.calls "$out/results" "$out"
nohup python3 -m benchmarks.neural_graph.shuffle "$out/results" "$out/shuffle.json"
nohup gzip -dc "$d/results/results.json.gz" | cmp - "$out/raw/results.json"
nohup gzip -dc "$d/results/calls.json.gz" | cmp - "$out/calls.json"
nohup cmp "$d/results/shuffle.json" "$out/shuffle.json"
nohup python3 -m unittest discover -s tests -p 'test_neural_graph.py'
```

The first run's timings are retained. Replaying the primary experiment reproduced model archives, programs, logits, split indices and metrics byte for byte on the same host. The separate call traces reproduced too. Exact repeats across different numerical libraries are not assumed. SHA-256 of uncompressed results.json is `6b9da1e5179add888b2a2d4b4fb74e5ceaeff51e8b6391e7af7b41e520bbfc2d`. For calls.json it is `ecb3509fbbcb151c5f5f851f049741569c776043fad91dbe44a6f20bfdeed4f9`.

- [Main records](results/results.json.gz) include all per-layer trajectories, codec sizes, training histories, per-class scores, confidence metrics and hashes. [Splits](results/splits.json), [primary timings](results/runtime.json), [additional traces](results/calls.json.gz) and [additional timings](results/calls_ns.json) accompany them. The bundles contain the actual .snr and .sgn binaries and logits.npz per seed. [Linear](results/linear.zip) includes y in locked order. The raw predictions suffice to recompute all reported evaluation metrics.
- [The signed graph tests](../../tests/test_neural_graph.py) include exhaustive trit coding, float special values, malformed bytes, arithmetic bounds, nested reuse and a brute-force comparison of call-priced choices. The three-page PDF is generated by `nohup python3 benchmarks/neural_graph/brief.py` with ReportLab 4.4.10.

## Frontier and next discriminating test

**Goal.** Discover reusable computations in independently trained networks with full precision and obtain exact compression or a separately certified error bound.

**Where this stops.** Exact executable sharing was demonstrated only on ternary affine layers, not arbitrary float32 models, convolutions, transformers or biological benchmarks. A dictionary of float prefixes cannot by itself save a dot product. The original [polynomial writer](../polynomial_graph/README.md) and [hierarchy](../polynomial_graph/hierarchy/README.md) cover different input languages. A variable cost B for a shared dictionary pays off across networks only if aggregate savings on the unseen networks exceed B plus every call and adapter.

**Clues.** Cycles can dismantle and regenerate a hierarchy, yet a uniform two-operand definition penalty changes no rankings. Call reweighting changed decisions and lost. Overlapping supports, larger bodies and a second model to amortize the dictionary could change this outcome.

**Likely unlock.** Learn on disjoint models, then freeze definitions and permit a literal fallback. Compare exact replay and packed bytes to a per-model compiler and a shuffled dictionary at equal search time. For floating point preserve the original reduction order unless an independent numerical certificate covers the change.

**Smallest discriminating experiment.** Freeze a dictionary on one training seed and evaluate the price of transferring it to another seed with feature alignment included in the bill. Reject a transfer claim unless it beats independent compression, matched nulls and a fixed-price search on unseen networks. A biologically grounded prediction benchmark remains deferred.

Relevant context includes [the digits collection](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), [ZipNN](https://arxiv.org/abs/2411.05239) for lossless weight coding and [Unrolling Ternary Neural Networks](https://arxiv.org/abs/1909.04509) for common subexpressions in ternary inference. The measured comparisons here use the local baselines specified above.
