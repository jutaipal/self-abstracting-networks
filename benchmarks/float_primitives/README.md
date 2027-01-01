# Sharing computations in ordinary float32 networks

[Follow-up on persistent primitives](../primitive_transfer/README.md) carries earlier operations into four rounds and tests transfer to independently trained recipients.

[Research brief](Float_primitives.pdf) · [Frozen protocol](PROTOCOL.md) · [Guard follow-up](GUARD.md) · [Graph compiler](../../san/hasa/float_primitives.py) · [Margin check](../../san/hasa/float_guard.py) · [Recorded results](results/)

**Use a small error budget and verify the final classifier.** On eight trained digit classifiers, a 0.5% relative weight-error cap and a fixed 2× price on coefficients saved 19.1% of scalar multiplications. All 2,856 ordinary image–model decisions agreed with their sources. The same policy changed eight decisions on shifted images. Cycling gave no advantage over the fixed settings at this tolerance. For storage alone, half precision was substantially smaller. For speed, the original optimized dense kernels won.

## What we carried over from the other threads

- [Local rank-one sharing](https://github.com/jutaipal/self-abstracting-networks/blob/e95acd52cafa2cd903311bf0fd78f054eed6f703/benchmarks/neural_forms/README.md) found approximate proportionality in small trained weight blocks and left predictive effects open. Here the shared directions are executable and evaluated after every downstream nonlinearity.
- [Semantic translation](https://github.com/jutaipal/self-abstracting-networks/blob/fa3b00324c97356b8d818b32acabd25fbdda19b4/benchmarks/urhasa/sc_hasa/README.md) exposed decision reversals near thresholds. We compare actual classes to the source and provide an optional margin check that can defer.
- [Optimal wormholes](https://github.com/jutaipal/self-abstracting-networks/blob/83b5d157deee751a7c86e21be36dcefd38667e54/benchmarks/optimal_wormholes/README.md) separates temporary search costs from retained programs. [Finite translation](https://github.com/jutaipal/self-abstracting-networks/blob/e0cbb45e29595de68495887b20969043ce5cb7ad/benchmarks/urhasa/discovery/README.md) motivates comparing orderings with matched resources. [Axiom selection](https://github.com/jutaipal/self-abstracting-networks/blob/85470fc8d2a6ca824fa3dfdd662af0faf693a63b/benchmarks/urhasa/axiom_mdl/README.md) motivates paying for the vocabulary. These are design inputs. The numeric experiment is new and separate from those studies.

## Use it

The compiler is opt-in. Default H-ASA and the [lossless neural writer](../neural_graph/README.md) remain unchanged. No new training or rounding to a lower precision is required. From the repository root, run this small example with NumPy, SciPy and scikit-learn.

```bash
nohup python3 - <<'PY'
from zipfile import ZipFile
from san.hasa import (read_archive, pair_sweep, select_pairs, read_pairs,
                      make_class_guard, guarded_classes)
from benchmarks.neural_graph.train import dataset

with ZipFile("benchmarks/float_primitives/results/74101.zip") as f:
    source = read_archive(f.read("source.snr"))
(_, (Xv, yv), (Xtest, _)), _ = dataset()
plans = pair_sweep(source, prices=(2.,))
g, visits = select_pairs(source, plans, Xv, yv, e=.005, nll_slack=.001)
saved = g.code(packed=True)
standalone = read_pairs(saved)
print(standalone.bill(), len(saved))
guard = make_class_guard(source, standalone)
classes, scores, radii = guarded_classes(standalone, guard, Xtest)
print("referred", (classes < 0).sum())
PY
```

For your own model pass a `DenseReLU` with float32 input-by-output matrices, float32 biases and a common input divisor. All layer input widths must be even and output widths at most 255 in this pilot. Hidden layers are ReLU and the last layer is linear. The sweep supports up to 128 visits per batch, with a memory limit on layer size times visits. `prices=(1.,)` is neutral, `prices=(1.,.5,1.,2.,1.)` cycles, and `unit_only=True` restricts the learned vocabulary to fixed sums and differences. Keep validation independent. A returned class of −1 requires the source decision or abstention. The compressed scores remain approximate even if the class is accepted.

## The actual primitive

In seed 74101 at 0.5% with 2× math price, five first-layer units share

$$u=x_{13}+0.48838112 x_{14}.$$

With one-based indices, neurons 57, 16, 61, 77 and 20 multiply that common value by −0.266390, 0.220618, 0.329711, −0.166543 and 0.205968 respectively. This replaces ten multiplications with six including the definition. It is a computational factor. Whether it transfers or has semantic meaning is unknown.

For each adjacent input pair arrange its output vectors by angle modulo π. An interval of n outputs has a two-row matrix B. Its least-squares common direction is the leading eigenvector of BBᵀ. The squared residual equals the smaller eigenvalue. Normalize the larger direction component to 1, recording the orientation, slope and n least-squares amplitudes. Fixed sums and differences avoid the slope word. Input pairing, the angular cut and the limit of 16 outputs are restrictions. The solver optimizes over this catalogue only.

The raw FPG1 program has a 16-byte file header and three header bytes per layer. It stores all biases. A shared layer pays one count byte per input pair, then two bytes per definition and one output index per call. Uncovered entries retain two float32 coefficients. A learned interval uses n + 1 floats and a fixed one uses n. For math price r, before distortion the learned interval saves 4r(n−1) − (n+2) weighted bytes. A fixed interval saves 4rn − (n+2). Dynamic programming chooses the best disjoint intervals, subtracting lambda times squared residual divided by mean squared network weight. The fit uses double precision and the actual error gate remeasures the rounded binary32 program. Dense fallback is available. Optional packing bit-shuffles the math stream and compresses the complete data with zlib. The choice criterion uses raw neutral bytes. Compression and source decoding software are common costs outside the program.

The writer expands each output from the immutable source at every price, so a return to the original prices and lambda must reproduce the original bytes. It did. Holding the proposal set fixed, order cannot help this exact interval search. Price changes can still alter which candidates a finite sweep visits. This does not test a history-dependent learner that carries new symbols between different networks.

## Outcome

Four frozen classifiers (74101–74104) and four newly trained seeds (74201–74204) used the [same training recipe](../neural_graph/train.py) and [split](results/splits.json). Each is a 64 → 96 → 64 → 10 dense MLP, with 12,928 network weights and 170 biases. The split has 1,169 training, 267 validation and 357 test images after a near-duplicate purge using input distances. Writer IDs are absent. The test images were used to evaluate earlier work. The four fresh fits replicate training variability only. The left shift moves each image one column with zero fill. It is a paired stress test.

Let e bound the joint Frobenius weight perturbation relative to the norm of all original matrices. Biases stay exact. Twenty-five penalties from 100 to 10⁸ are geometrically spaced for every schedule. Require no validation class changes and at most 0.001 nats added mean validation log loss. Freeze before testing. All results below are means except counts. Test pass means no accuracy drop and at most 0.001 nats of added mean test log loss **for each seed**. This is an experimental tolerance, chosen before measuring the graphs. No selection uses test scores.

| Limit | Price | Raw bytes | Packed bytes | Multiplies saved | Changed decisions / 2,856 | Test pass / 8 | Changed after shift |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | Original | 52,417 | 45,074 | 0% | 0 | 8 | 0 |
| 0.1% | Equal | 51,820 | 44,463 | 3.2% | 0 | 8 | 1 |
| 0.5% | Equal or either cycle | 49,164 | 41,758 | 14.3% | 0 | 8 | 8 |
| 0.5% | Double | 49,836 | 41,276 | 19.1% | 0 | 8 | 8 |
| 1% primary | Equal or either cycle | 46,983 | 39,734 | 21.9% | 2 | 7 | 16 |
| 1% | Double | 47,974 | 39,673 | 24.7% | 1 | 7 | 16 |
| 1% | Half | 49,094 | 42,264 | 10.8% | 2 | 7 | 18 |
| 1% | Unit only, equal | 51,176 | 44,048 | 4.1% | 2 | 7 | 12 |
| 2% | Equal | 44,856 | 37,861 | 28.1% | 6 | 5 | 24 |
| 2% | Down first | 45,899 | 38,870 | 24.5% | 5 | 4 | 25 |
| 2% | Up first | 45,902 | 38,777 | 25.1% | 4 | 5 | 23 |

At the primary 1% limit the two changes corrected classification errors. Seed 74202 still missed the log-loss gate at +0.001079 nats. The stricter 0.5% double-price candidate averaged 0.390% realized error, 1,593 definitions, 4,023 calls and 10,452.5 multiplications. No seed fell back to the unmodified model there. Its largest test NLL increase was 0.000591. The 0.5% recommendation is exploratory given that the 1% primary setting missed its criterion.

| Test model | Accuracy | NLL | ECE | Worst recall | Errors at ≥90% confidence | Error AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Source | 89.81% | .372777 | .0480 | .7014 | 9.875 | .9294 |
| Double, 0.5% | 89.81% | .372782 | .0482 | .7014 | 9.875 | .9293 |
| Equal, 1% | 89.88% | .372514 | .0491 | .7014 | 9.875 | .9282 |
| Double, 0.5%, shifted | 42.89% | 3.261415 | .3837 | .0105 | 64.375 | .7418 |
| Source, shifted | 42.82% | 3.261452 | .3829 | .0141 | 64.5 | .7431 |

The stronger prior lossless archive averages 44,655 bytes. Double pricing at 0.5% saved 7.57% against that baseline and 8.43% against the same-format packed dense model. As a separate storage baseline, rounding coefficients to float16 then expanding to float32 needed an estimated 26,561 bytes including headers and float biases. It changed zero ordinary classifications, passed all eight NLL checks and retained every dense multiply. SVD truncation to 1% per layer cost more coefficients than dense storage in every layer. The logistic regression baseline from the earlier pilot scored 89.92%.

**Does cycling help?** Both schedules returned the same programs as neutral at 0.5% and 1%. Post hoc, rotating both schedules through every starting phase yielded 48 ties and 32 larger raw programs across 80 comparisons at each limit, with zero smaller ones. At 2%, 14 of 80 were smaller. Those rotations were evaluated on validation feasibility and byte counts only. These are dependent comparisons. Raising a fixed math price improved arithmetic and packed storage here, while neutral minimized raw program length at the tighter tolerances. No basis for a general cycling benefit emerged.

**Chance sharing.** Removing the prediction constraint for the weight-only shuffle control gave 46,682 bytes on average versus 46,718 after independently permuting each output's weights at e = 1%. The permuted-label network also admitted 565 definitions at validation selection. Generic approximate collinearity can explain much of the reuse. There is no demonstrated discovery of digit-specific concepts.

## Guard and execution

A constructed example in [the tests](../../tests/test_float_primitives.py) changes the winning class with less than 0.01% weight error. For an optional safeguard, let d bound the Euclidean error of the preceding activation, h be its compact value, W the source matrix and V the real matrix implied by the stored factors. Since ReLU is 1-Lipschitz, in exact arithmetic

$$d' \leq \|W\|_2 d + \|W-V\|_2 \|h\|_2.$$

[The implementation](../../san/hasa/float_guard.py) uses the smaller Gram matrix's absolute row sums to upper-bound squared operator norms. It adds a conservative floating-point allowance using γ = tu/(1−tu), u = 2⁻²⁴, t = 2 times the input width + 10. This covers the per-term operation path in the dense and shared reductions. The extra terms are γ times the source Frobenius norm times d, γ times both Frobenius norms times the compact activation norm and twice γ times the bias norm, plus small numerical padding. The top class is safe under the bound if the compressed margin exceeds √2 times the final radius, by Cauchy–Schwarz. This assumes standard binary32 arithmetic, matching preprocessing, binary64 bound calculations and the documented finite ranges. It is not a machine-checked guarantee for arbitrary accelerators.

The optional sidecar costs 108 bytes. At 0.5% with double pricing it accepted 2,322/2,856 ordinary decisions and 1,298/2,856 shifted decisions, with no accepted mismatches. The remaining cases require abstention or access to the original. Keeping both models locally increases total storage. The check concerns top classes only. It does not protect probability calibration.

The Python/SciPy evaluator averaged 5.18 ms per 357 images including operator construction. With plans prepared once, the [C evaluator](prepared.py) averaged 1.02 ms for compact graphs, 0.96 ms for its literal equivalent and 0.26 ms for optimized dense NumPy. It reproduced the compact logits bit for bit. The literal C reduction differed from BLAS by at most 0.00000763 with no class changes. Means of per-model medians over seven blocks of nine calls, one CPU thread, excluding setup. The prepared runtime expands routing and needs working buffers. Neither archive size nor operation counts establish a runtime or RAM advantage.

## Reproduce and verify

2027-01-01 · math-graph-rank-splits · protocol 7b21c27d · compiler 79341eab · raw outcomes 72b7b50e · frozen bundles a9bc4776 to 0b18811f · guard plan 647d8a8f · checks 124f2cef · guarded models 66912864 · C timing 70095936. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 and GCC 14.2.0 on Linux x86-64. Run from repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=benchmarks/float_primitives
out=$(mktemp -d)
nohup python3 -m unittest discover -s tests -p 'test_float_primitives.py'
nohup python3 -m benchmarks.float_primitives.pilot "$out"
nohup python3 -m benchmarks.float_primitives.audit "$out" "$out"
nohup gcc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared -march=native -ffp-contract=off "$d/kernel.c" -o "$out/kernel.so"
nohup python3 -m benchmarks.float_primitives.prepared "$out" "$out/kernel.so" "$out"
for f in frozen.json.gz scores.json.gz audit.json.gz prepared.json; do
    nohup cmp "$out/$f" "$d/results/$f" || exit 1
done
```

Replays reproduced all scientific records, source archives, logits, guard bytes and selected graphs on this host. Timings vary. The [selection records](results/frozen.json.gz) include the full penalty grid, validation traces, low-rank comparisons, new training histories, shuffle comparisons and hashes of chosen programs. [Prediction records](results/scores.json.gz) include all limits, class-wise recall, 99th-percentile NLL, high-confidence mistakes, severity and shifted scores. [Guard records](results/audit.json.gz) include the deferred indices and starting-phase checks. [Timing](results/prepared_ns.json) is recorded separately. The numbered ZIP bundles hold source networks, primary programs and predictions. Files ending in _guard.zip contain 0.5% double-price programs with the optional sidecar. The control network was trained on permuted labels. The margin and timing checks followed the initial evaluation.

## Frontier

**Goal.** Preserve the full predictive distribution with transferable computations and lower real inference cost.

**Where this stops.** The current dictionaries are local to a single pair in one layer and model. Execution remains slower than optimized dense products. Storage alone favors the lower-precision baseline. Both the shifted outcomes and the 1% primary log-loss failure limit the prediction claim.

**Clues.** The fixed multiplier trades graph routing for fewer coefficients. Similar compression on shuffled weights limits any interpretation as a learned concept. Independent exact interval optima remove path dependence.

**Likely unlock.** Evaluate a reusable dictionary across input pairs with packed and vectorized execution. Include alignment and residual costs. Carrying selected primitives into a second pass could make the path matter.

**Smallest discriminating test.** Freeze the dictionary and multiplier on these networks, then compare it with a new per-model fit and a shuffled vocabulary on independently sourced classifiers with identical search budgets, prediction criteria and matched inference backends.
