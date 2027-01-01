# Persistent primitive discovery across trained networks

[Three-page brief](Primitive_transfer.pdf) · [Primary protocol](PROTOCOL.md) · [Complete-body follow-up](TRANSPLANT.md) · [Compiler](../../san/hasa/primitive_transfer.py) · [Raw records](results/)

**The hierarchy transferred as a way to encode weights. We found little evidence that donor-specific computations transferred.** At a 0.5% joint weight-error limit, all eight independently fitted recipient networks preserved ordinary accuracy within the specified log-loss gate. One of 2,856 class decisions changed. The frozen dictionary used 21,664 bytes per network on average. A shuffled-donor dictionary used 21,588 and passed the same eight checks. The fixed grid was smaller but passed five. Larger expressions almost always had to be assembled afresh.

## What is persistent?

The [previous pair sweep](../float_primitives/README.md) optimized each visit independently. The new opt-in session stores the accepted child expressions, their amplitudes and their squared norms. A parent operates on two adjacent retained children in one affine layer. The four rounds cover 2, 4, 8 and 16 input coordinates. Every ReLU boundary and bias stays fixed. Backtracking restores the previous program byte for byte. A new penalty starts another trajectory. Moving a price within a trajectory keeps the entire prefix.

The donor library starts with up to 256 actual float32 slopes from the earlier pair writer, sampled near equally spaced angles. Ordered left and right operands and a swap bit express a call as u + mv. Later rounds keep all earlier slopes and add up to 64 new observed ratios of child amplitudes in previously underrepresented angular gaps. No target data enter those fits. Each generation retains the symbol numbering and the permitted prefix size. On the primary data the dictionary grew through 256, 320, 384 and 448 entries. A separate arm read the actual eight FPG1 programs saved by the previous experiment. Those earlier models had overlapping training images, so only the new donors support the disjoint training comparison.

If disjoint child vectors have squared norms s and t and fitted scalar coefficients a and b, the parent coefficient and extra squared error are

$$c=\frac{sa+mtb}{s+m^2t},\qquad \Delta=\frac{st(b-ma)^2}{s+m^2t}.$$

These follow by minimizing s(a−c)² + t(b−mc)². Order the larger absolute coefficient first and compare the two dictionary neighbours of b/a. The swap bit preserves the argument order. Accept a merge when both children exist and 32r − B ≥ λΔ / mean(w²). Here r is the math price, B is the oriented index width, and the fixed mask stream is paid for the entire level. Use a common unweighted byte count for final selection. This is a greedy path with an explicit rollback operation. It does not claim global optimality.

### Minimal replay

Run from the repository root. The supplied archive lets you check the hierarchy without training.

```bash
nohup python3 - <<'PY'
from pathlib import Path
from zipfile import ZipFile
from san.hasa import TransferSession, read_tree, transfer_sweep, select_tree
from benchmarks.primitive_transfer.fit import network, dictionaries, blocks
root = Path("benchmarks/primitive_transfer/results")
v = dictionaries(root)["transfer"]
m = network(root,75201)
s = TransferSession(m,v)
first = s.advance()
for price in (.5,2.,1.):
    print(s.advance(price,1.e5).prepare()[1])
for _ in range(3):
    s.undo()
assert s.current().code()==first.code()
data,_ = blocks()
plans = [g for path in transfer_sweep(m,v) for g in path]
best,_ = select_tree(m,plans,*data["target_validation"],e=.005)
with ZipFile(root/"75201.zip") as f:
    recovered = read_tree(f.read("transfer.bin"))
assert best.code()==recovered.code()
print(recovered.prepare()[1])
PY
```

The public entry point `learn_vocabulary(donors)` accepts ordinary float32 DenseReLU networks with input widths divisible by 16. The validation selector uses the earlier flat literal fallback, limiting layer outputs to 255 in this pilot. A selected fallback is a PairNetwork and decodes with `read_pairs`. The hierarchical graph is self-contained. Use `prepare()` to build a callable that interns identical expressions with the same physical inputs. Use `expand()` to reconstruct the approximate weight matrices independently. The session can return to its original weights. A standalone compressed program cannot reconstruct discarded precision.

## Trained transfer experiment

Four donors (75101–75104) used 582 training and 133 validation images. Eight recipients (75201–75208) used 585 other training and 134 other validation images. After the near-duplicate filter, the closest pair across all five splits was 10.10 raw-pixel units apart. [Row manifest](results/splits.json). The 357 locked examples are shared by all recipients and were used in prior work. There are eight independent initializations, not eight independent test cohorts. Writer identities are missing. The two groups share task, architecture and preprocessing. Each model was trained separately using the [earlier recipe](../neural_graph/train.py). Donor weights, codes and dictionary sizes were frozen before recipient training. No recipient fine-tuning or hidden-neuron alignment was performed.

Selection allowed at most 0.005 or 0.0025 relative Frobenius perturbation across all matrices, no validation class changes and mean validation NLL increase at most 0.001 nats. Lower raw bytes win, then lower measured error. All choices were frozen before evaluation. A test pass required no accuracy loss and at most 0.001 additional mean NLL. The diagnostic shift moves each image left one column. The 0.5% results follow.

| Method | Mean bytes | Multiplications | Test changes | Test passes | Shift changes | Shift passes |
|---|---:|---:|---:|---:|---:|---:|
| Original dense weights | 52,417 | 12,928 | 0 | 8 | 0 | 8 |
| Half storage then dense | 26,561 | 12,928 | 0 | 8 | 2 | 8 |
| Prior local pair compiler, math price 2 | 49,956 | 10,538 | 1 | 7 | 6 | 5 |
| Single donor round | 35,661 | 12,462 | 2 | 8 | 6 | 6 |
| Strict donor bodies | 35,661 | 12,462 | 2 | 8 | 6 | 6 |
| Four rounds, transferred vocabulary | 21,664 | 12,462 | 1 | 8 | 11 | 5 |
| Learn again on each recipient | 21,588 | 12,460 | 2 | 8 | 11 | 5 |
| Shuffled donor weights | 21,588 | 12,462 | 1 | 8 | 9 | 4 |
| Reuse archived FPG1 donors | 21,588 | 12,463 | 1 | 8 | 8 | 2 |
| Keep first slopes, grow only expressions | 20,113 | 12,462 | 3 | 7 | 8 | 6 |
| Fixed angular grid, 256 slopes | 19,089 | 12,463 | 1 | 5 | 7 | 4 |

Ordinary accuracy was 86.76% before and after neutral transfer. Mean NLL went from 0.70418 to 0.70420, worst class recall was 0.7118, calibration error changed from 0.0708 to 0.0702 and high-confidence errors averaged 15.5 per seed in both. The changed decision was wrong in both models. Shifted accuracy went from 39.36% to 39.39%. The earlier numerical guard is specific to the earlier pair format and is not a guarantee here. Predictions can change on other inputs.

The full, unconditional four-level trajectory uses 35,661 → 27,435 → 23,451 → 21,588 bytes. Mean weight error rises from 0.179% to 0.238%, 0.269% and 0.284%. The selected neutral programs all reached depth four. Relative to the original the storage reduction was 58.67% and relative to one level it was 39.25%. The arithmetic reduction was only 3.61%. This is primarily a reduction in storage. There is no wall-clock inference speed claim.

TRP1 stores a header, widths, full hidden and output biases, a presence bit per potential node, a packed slope index with its swap bit for each active node and one float32 amplitude per surviving root. Child positions are implicit. Parent calls preserve all earlier indices. Costs include the entire 1,802-byte vocabulary per deployed network. Storing one copy for eight models would give 20,087.5 bytes per model before shared-container framing. The fixed grid is derived by a formula, saving dictionary bits. Counts exclude the common decoder, training history and temporary search state.

## Does a price cycle help once history is retained?

| Math prices over four rounds | Bytes at 0.5% | Bytes at 0.25% |
|---|---:|---:|
| 1 throughout | 21,664.25 | 24,787.25 |
| 0.5 throughout | 21,718.00 | 25,325.88 |
| 2 throughout | 21,591.38 | 24,382.50 |
| 1, 0.5, 2, 1 | 21,644.75 | 25,312.13 |
| 1, 2, 0.5, 1 | 21,820.88 | 24,373.88 |

All five schedules passed on all eight ordinary models at both tolerances. At 0.5% the first cycle saved 19.5 bytes on average against equal pricing, entirely from one network. Constant 2 was smaller. At 0.25% the reverse cycle beat equal pricing on every seed, yet improved on constant 2 by only 8.625 bytes on average, winning four of eight pairs. The fixed grid used only 23,889 bytes at 0.25% and passed eight checks. The paths now differ, but neither cycle is a stable winner.

## Did whole expressions transfer?

Under full merging, only 2 of 25,856 recipient four-input patterns matched a donor pattern. None of 12,928 eight-input or 6,464 sixteen-input patterns matched. These are exact ordered body comparisons after coding. Position can change and the final gain is free. Every pair token was observed in donors, including both operand orders. The selected primary graphs contained 25,809 four-input calls with the same two matches. Enforcing the observed grammar on higher levels made the one-round program preferable.

The [direct transplant assay](TRANSPLANT.md) searched every complete donor body using nearest normalized directions of both signs. It copied the whole ordered tree and fitted just one scalar. Only 15 of 25,856 four-input blocks met a **local** 0.5% relative error, and none of the larger blocks did. In contrast, under a **network-wide** 0.5% error cap, many low-energy blocks can be individually imprecise. The following totals use the latter cap plus validation checks, choosing inexpensive perturbations first.

| Inputs | Recipient blocks | Donor bodies copied | Shuffled bodies copied | Standalone bytes with donor bodies |
|---|---:|---:|---:|---:|
| 4 | 25,856 | 2,794 | 2,841 | 51,940 |
| 8 | 12,928 | 35 | 38 | 55,283 |
| 16 | 6,464 | 0 | 0 | 55,726 |

Each width was tested separately. Unused blocks stay literal. Even a zero-body assay pays dictionary and mask overhead. These are reach measurements. The original is preferable to the last two. The planted control recovered all levels exactly in a network with different output gains.

In 39 additional exploratory permutations, inputs were shuffled independently within donor output columns, preserving their full weight multisets. All eight recipients remained fixed as one panel. The mean number of local four-input hits was 17.08 (range 11–25) versus 15 observed. Upper-tail Monte Carlo p = 0.80. Full-depth mean error was 0.28392% versus 0.28368% shuffled, lower-tail p = 0.70. Both Bonferroni-adjusted values equal 1. The null destroys coordinate dependence. The pilot shows no specific transfer advantage and cannot establish equivalence of the populations.

## Reproduction and handoff

2027-01-01 · math-graph-rank-splits · plan c05a725b · compiler f86a6c5e · training archives 08a987e4 · retrieval plan 25538fa5 · primary records 2bf9028a · deployed bundles fe0f6f83 and ec60a97f · donor retrieval and nulls 4ca563b7. From the repository root use Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
nohup python3 -m unittest discover -s tests -p test_primitive_transfer.py
nohup python3 -m benchmarks.primitive_transfer.fit "$out"
nohup python3 -m benchmarks.primitive_transfer.pilot "$out" "$out"
nohup python3 -m benchmarks.primitive_transfer.retrieve "$out" "$out"
nohup python3 -m benchmarks.primitive_transfer.null "$out" "$out/null.json"
for f in decisions.json.gz metrics.json.gz retrieval.json.gz retrieval_scores.json.gz null.json; do
    nohup cmp "$out/$f" "benchmarks/primitive_transfer/results/$f" || exit 1
done
```

The same-host repeat reproduced all model bytes, selection traces, predictions, retrieval and permutation results. Timings are separate. The [records](results/) include model archives, frozen vocabulary hashes, training histories, assignments and per-class and tail diagnostics. Recipient ZIPs retain the primary selected programs, source and selected intervention logits, and labels. Uncompressed trace entries for candidates skipped after identifying a shorter feasible program do not imply a validation failure. [Tests](../../tests/test_primitive_transfer.py) cover planted transfer, strict rejection, arithmetic replay, price-dependent ancestry, rollback, literal fallback and corrupted input.

**Goal.** Find learned higher-order operators whose transfer improves total description length over a geometric library.

**Where this stops.** The search binds adjacent coordinates and a fixed binary tree. Hidden units in independently fitted networks have no common order. The vocabulary transfers numerical ratios without identifying the meaning of each input. The controls rule out attributing the current savings to task-specific motifs.

**Clues.** The planted test shows that the transfer mechanism is capable of copying a real expression. The generic grid and shuffled donors leave almost no evidence for a benefit from learned wiring in ordinary digit MLPs.

**Likely unlock.** Learn functional correspondences on a separate calibration set. Include each permutation, sign, scale and adapter in the bill.

**Smallest discriminating test.** Apply known function-preserving hidden-unit permutations to a donor. Measure recovery before and after alignment, then freeze the aligner and test new networks against matched shuffles.

**Follow-up.** [Functional alignment and charged transfer](../aligned_transfer/README.md) recovered all planted permutations and matched responses across independent fits. Most shuffled codes tied after charging the order. No same-position four-, eight- or sixteen-input expression reached the local 0.5% tolerance after optimal rescaling.
