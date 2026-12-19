# Are shared targets unusually common?

**Yes in this comparison.** Two senders contacting the same two targets form a rectangle in the adjacency matrix. This is the smallest pattern in which three entries of a rank-one block can predict a fourth. Under degree-preserving rewiring, the worm had about twice the expected number of rectangles. Magnitude-thresholded recurrent layers trained on sequential digits were close to expectation.

| Count or ratio | Worm chemical graph | Trained RNNs, mean [range] |
|---|---:|---:|
| Reciprocal pairs / own degree null | 3.728 | 1.044 [0.702, 1.325] |
| Rectangles / own degree null | 2.095 | 0.999 [0.988, 1.012] |
| Rectangles / null also fixing all reciprocal pairs | 1.910 | 1.001 [0.989, 1.013] |

The worm had **233 reciprocal pairs** (null mean 62.5, range 45–81) and **15,382 rectangles** (mean 7,342.3, range 6,844–8,045). Even fixing the reciprocal pairs left a mean of 8,052.4 rectangles (range 7,311–8,596). RNN ratios average five per-network ratios. Rewires measure sensitivity to a graph null, not biological replication.

## What we compared

- [Varshney et al., 2011](https://doi.org/10.1371/journal.pcbi.1001066), *C. elegans*, chemical adjacency only. Apply the authors' [unweighted chemical rule](https://github.com/openworm/VarshneyEtAl2011/blob/3c684013b636d356b133a9bda09fbe27b79b7cbb/datareader.m) to the released matrix. Keep 279 vertices including isolates and 2,194 directed edges. No gap junctions or self-loops.
- Train five 279-unit tanh RNNs from different initialisations on the same stratified split of scikit-learn digits, one pixel row per step. Ten epochs, full backpropagation through eight steps, Adam. Mean test accuracy 97.51% **before** thresholding. For graph analysis keep the 2,194 largest off-diagonal absolute recurrent weights per model. This is a matched edge count, not a claim that the thresholded networks still classify well.
- In binary adjacency $A$, count mutual pairs once. Set $K=AA^\top$. Sum $K_{ij}(K_{ij}-1)/2$ over $i<j$ for rectangles. All four vertices are distinct because the diagonal is empty. Other edges are permitted. This counts non-induced directed bi-fans.
- For each graph and null, start 32 chains independently from the observed graph. Each makes 20 directed target-swap proposals per movable edge, retaining rejections. Forbid loops and duplicates. The stricter control freezes every mutual pair and forbids new mutual pairs. The code verifies all degrees after each chain. These are finite-chain reference distributions without a mixing guarantee.

## Interpretation

The comparison controls size, density and each graph's in- and out-degrees. It leaves anatomy, bilateral symmetry, distance, developmental history, tasks and thresholding unmatched. The signs of worm effects are unknown here. Four anatomical connections do not establish compatible gains, a shared computation, or use of a particular learning algorithm. A dense unpruned RNN would contain every rectangle. A feedforward DAG has no reciprocal pair by construction.

There is independent reason to test recurrent sharing. [Lin et al., Nature 2024](https://doi.org/10.1038/s41586-024-07968-y) report elevated reciprocity in the adult fly relative to a degree-preserving model. [MICrONS, Nature 2025](https://doi.org/10.1038/s41586-025-08840-3) found that mouse neurons with a common input were functionally more alike than a pairwise wiring model predicted. Their trained RNNs also developed similar functional organisation. Functional similarity and the anatomical counts above are different measurements. Neither establishes a universal biological advantage over artificial networks.

## Reproduce

From this directory with Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0, run

```sh
curl -fL https://raw.githubusercontent.com/openworm/VarshneyEtAl2011/3c684013b636d356b133a9bda09fbe27b79b7cbb/ConnOrdered_040903.mat -o /tmp/ConnOrdered_040903.mat
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python connectome.py /tmp/ConnOrdered_040903.mat
```

[Code](connectome.py) verifies the SHA-256 of the external input. [All observations and rewires](graphs.tsv) include seeds, accepted swap counts and unpruned accuracies. The source data remain upstream.
