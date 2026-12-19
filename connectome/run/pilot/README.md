# Whole-network pilot, 19 December 2026

The question was whether local maxima of background-subtracted counts recover planted structure and reveal recurring features in natural and trained networks. All findings are exploratory.

## Reproduction

From connectome/run on Linux, use the source data and six archived worm RNNs described in the parent README. The C library builds automatically with CC or cc. The worker pool uses fork. Reduce workers on memory-limited machines.

```bash
python -m unittest test_local_extension test_extension_fast
python bench_strata.py > toy_matched.txt
python seed_census.py
python local_extension.py --stage whole --workers 5 --output worm_fast.json
python local_extension.py --animal fly --stage whole --workers 4 --output fly.json
python local_extension.py --stage whole --depth 6 --workers 4 --stratified --draws 999 --output worm6.json
```

The tests compare 40 random shuffle and extension cases, overlapping clique histograms, serial and parallel results, and brute-force four-set enumeration. Whole-worm global peak rows were identical with generic grouping and the C clique histogram. Timings were about 28 s with six workers and 3 s with five respectively on this host. These are single runs. The fly screen took 52 s with four workers.

## Planted tests

Each greedy pilot permits three parent tests, 299 draws each, with alpha 0.05 divided by three. The same two seeds and two noise levels were used under both methods. Stratification grouped keys by pooled mean counts with boundaries 1, 4, 16 and 64. A within-group maximum and Bonferroni correction across populated groups retain the original count difference for ranking. Pooled means include the observed row for exchangeability. Both methods used identical proposals until paths diverged.

All four stratified pilots recovered the exact 16 planted eight-sets. Global maxima recovered both sparse pilots and stopped at six in both dense pilots. Both methods stopped immediately on all four rewired controls. The dense stratified pilots exhausted the three-test budget at eight, so spontaneous termination there remains untested. These small paired tests cannot establish false positive rates.

## Reciprocal clique extensions

The complete worm and larval fly graphs contained six and three reciprocal four-cliques respectively. Only this seed type was extended. With 199 draws and a global maximum neither exceeded the ten-parent threshold of 0.005. Minimum adjusted p was 0.175 in worm and 0.04 in fly. The fly peak had only two distinct vertices in its least diverse role.

In a separate stratified worm screen with 999 draws, path (3,7) had 485 distinct six-sets versus 28.49 expected. Two clique neurons project to both new targets and a third projects to one. The p value 0.005 is the smallest attainable with five groups. The method was chosen after exploration and overlapping sets are dependent. A deeper attempt was interrupted during the second parent because grouping 970 ordered embeddings in Python was slow. The saved six-node rerun is complete at its explicit depth cap. No claim of termination at six follows.

## All connected four-node seeds

seed_census.tsv records induced directed four-sets. Model 0 is the worm, other IDs are the six trained digit RNNs. Each stage matches neuron and directed edge counts by pruning absolute weights. Each null preserves individual in, out and reciprocal degrees. Nineteen draws per graph are for descriptive screening only. Codes use the least row-major off-diagonal bit pattern over vertex permutations with bit zero first. Absent rows denote zero in every draw and the observed graph.

Code 602 is a mutual pair with a common upstream input and an extra input to one member. It had the largest positive excess in both worm stages, 16 versus 2.63 in sensory and 1391 versus 898.84 in interneurons. In six higher RNN layers two excesses were positive and four negative. Code 22, a bi-fan missing one edge, had the largest negative excess in both worm stages, 127 versus 203.63 and 5532 versus 7492.79. Five of six higher RNN excesses were positive for code 22. These are post-selection comparisons. Circuit sizes differ and raw excess cannot measure a stage interaction. The census does not test larger extensions for every seed or include a trained fly comparison.
