# Shared targets in fly, worm and trained networks

19 December 2026. Read the included HTML report first. The results are exploratory. The comparison uses the larval fly, with whole-graph descriptors and size-matched ANN tests for selected stages.

## Reproduction

Use a new working directory and Python 3.12 with GCC and G++. The package uses the C core of autoseed_graph 0.1.3, including its native swap functions. Use the pinned revision for compatibility. Run from the run folder. Use the original results folder for inspection. Run the following in a **fresh copy** to force all graphs and references to be regenerated. The code caches completed tables by filename.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 scikit-learn==1.8.0 networkx==3.7
CC=gcc python -m pip install 'git+https://github.com/jutaipal/autoseed_graph.git@08460c38b4cc6fc7565bd2eaf9342581ef7e904d'
python -c 'from autoseed_graph import fastmotifs as fm; assert fm is not None'
mv tables tables_as_delivered
bash reproduce.sh
```

The script writes source data to ../data, then the HTML report to the parent directory. It fetches two worm files and one fly archive and checks SHA-256 digests. No source connectomes or third-party package code are redistributed. See source.py for URLs. The exact installed BLAS, CPU and libraries can affect trained weights. Model files in this branch allow repeating the graph analysis with the original weight matrices. Skip the train.py loop to use them. Source and results for the original worm benchmark are in the [ideas branch](https://github.com/jutaipal/self-abstracting-networks/blob/ideas/ideas/CONNECTOME.md).

## Files

- comparison.tsv joins biological results with seed-pooled ANN ratios, per-model ranges and the biological ratio divided by the trained ratio. An empty ratio means an absent comparison or zero reference expectation. The 21 measures include all 13 connected directed triads.
- estimates.tsv contains individual model and anatomical results. low and high give extrema across rewires. p_two doubles the smaller inclusive Monte Carlo tail with a plus-one correction, capped at one. These are unadjusted screening values. Multiple related comparisons, finite swaps and a single observed graph per animal preclude population significance claims. peak uses autoseed_graph local maxima on triads with counts ≥5 on the side being screened, taking the smoothed ratio or its inverse. This exploratory flag differs from the labelled growth search.
- tables/ contains the observed graph in row one and independent rewiring restarts in subsequent rows. Filename fields give animal, circuit, graph source, seed, minimum synapses and control. Zero seed denotes anatomy. Degree controls use 15 swap proposals per edge. The reciprocal control preserves per-node mutual counts. The class and side controls group edges by both endpoints. The combined control preserves the joint class and side of partners. These are separate controls. earlynoout, earlynoin, highernoout and highernoin remove nodes in the top 5% by out- or in-degree, including ties. inclusiveS adds MS and SI classes to S. inclusiveI adds IM and MI classes to I. core excludes Kenyon cells from the higher fly circuit. relay combines sensory and early relay cells. lateral contains lateral horn neurons.
- seeds.tsv contains all selected three- and four-node labelled growth maxima. The MNI score is the minimum distinct node count across structural roles, so support is not a count of independent occurrences. The smoothed ratio is (observed + 1)/(expected + 1). A>B means A sends to B. Missing edges within a motif are absent. The nulls preserve degree by endpoint class. Each fly cell group uses labels in the published annotation file. The fly index intersects 2,606 of 2,610 unique annotated IDs. The 346 matrix rows lacking a matching label remain in the whole graph only. The worm codes use the suffix after position and side.
- senders.tsv lists the contribution of each sender class pair to bi-fans. A common target count c contributes c(c−1)/2 bi-fans, while shareN counts the pair only once if c ≥ N. shortcut counts directed transitive triangles with other connections allowed. cycle counts oriented three-cycles including those with additional edges. The numbered triad codes are induced, following NetworkX.
- accuracy.tsv reports test accuracies before recurrent sparsification, immediately after it, and after fixed-mask refitting. overlap.tsv compares selected dense trained weights with initial and change-based selections. models/ saves initial and pre-cut recurrent matrices and the refitted dense interlayer matrix for mining. It does not contain complete classifiers. Training from source reconstructs those.
- projections.tsv covers feedforward projections. Seed 0 is biological. Other rows use top-magnitude RNN bridge weights after recurrent refitting. mlp.tsv is a separate two-hidden-layer ReLU classifier test with a 30-epoch budget, six seeds per size and 39 degree rewires per seed. Only the interlayer matrix was thresholded. The file includes accuracy before and immediately after this cut.
- mine.py uses fastmotifs.count_fragments to check primary induced counts against the C++ tally, and autoseed_graph swaps for nulls. grow.py runs fastmotifs.grow on cell-labelled circuits. verify.py checks independent NetworkX and matrix identities on random graphs and tests the saved statistics. Run it after compiling count.cpp, with the pinned package installed. The main trained comparison uses a ratio of summed counts to summed expectations, so the ratio can differ from the average of per-seed ratios.

## Interpretation

The strongest repeated result is excess structured reuse of common targets. A decrease in the number of distinct pairs alongside a rise in bi-fans indicates concentration relative to that circuit’s degree sequence. The total number of shared-target incidences is already fixed by target in-degrees. These statistics are consequently dependent. A direct inference of shared computation requires signs, strengths and activity. Brain region, developmental lineage, physical distance, task and learning rules remain unmatched.
