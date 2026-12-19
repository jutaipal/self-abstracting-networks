# Research log

## 19 December 2026 · Hypothesis and design

The leading hypothesis is that normalising before a forward–backward–forward pass can reveal small coherent mechanisms in an estimated layer. Test the specific contribution of normalisation. Treat recovery of a compact shared computation and gains in prediction as separate outcomes. The four directions and first tests are in the [branch note](README.md).

## 19 December 2026 · Shared wiring

[Direct graph comparison](CONNECTOME.md) found 2.095× as many rectangles as expected in one worm graph, versus 0.999× across five digit RNNs. The worm ratio remained 1.910× with reciprocal pairs held fixed. The graph comparison motivates a computation test. It cannot identify a biological learning rule.

## 19 December 2026 · First algebraic test

[Proof](THEORY.md) and [20-seed test](LAYER.md). Hard normalised spectral truncation helped on disjoint rules but showed no clear benefit over ordinary truncation on overlapping outputs. The pure cubic operation was particularly poor for rare effects. Next test a signed threshold on input similarity before averaging, allowing shared outputs. Use fresh seeds and include independent adverse controls.
