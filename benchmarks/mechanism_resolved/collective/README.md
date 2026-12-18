# Does grouping before screening help rare effects?

18 December 2026. Paired synthetic pilot on the two-context, additive version
of MR004. This isolates discovery and later reuse. No measured expression,
transfer across real tissues, neural training or graph editing.

## Five new discovery seeds, 42011–42015

| Search | Recovered /557 | Rarest /138 | Rare skill | Test excess MSE | Context contrast MSE | Null MSE |
|---|---:|---:|---:|---:|---:|---:|
| Original selective grouping |210|17|.271|1.258|1.701|.343|
| Rectangles anchored on top 64 |237|26|.327|1.174|1.693|.347|
| All rectangles |253|30|.343|1.152|1.673|.346|

The unrestricted search wins on total recovery in 5/5 seeds against each
control. On rare recovery it wins 4/5 against each, with one tie against
original. Relative to top64 the rare counts change by -2,+1,+1,+2,+2.
The effect of removing the individual screen is smaller than the full
difference from the original. Both rectangle methods use a favourable
structural prior. More discoveries need not imply better calibration.
The small null MSE changes give no evidence of improved false-positive
control. No large mean errors above one on the 120 null strata per method.
These are descriptive, correlated measures. The independent unit is a seed.

Discovery sees the first 4500 training observations. All methods have 96
binary channels, two context-specific coefficient sets, 6000 training rows,
1500 validation rows for ridge selection and 2000 test rows. Pair effects
are disabled. The original selects groups using retest.py's supported mode.
numpy_reference.py contains the corresponding NumPy subset pinned to
38137e50, blob d065f547b24adda5cbaa9e0064ff346cebe54386. NumPy word lookup
replaces the two-strand convolution for synthetic truth.

Each new proposal is a 9-mer family with two positions allowing two
letters each. There are 10,616,832 orientations after strand pairing.
No true identities or variable positions enter discovery. For each
context, accumulate centered residual sums S and counts N, and rank
families by the sum across contexts of S squared divided by (N+1).
The first pass approximates union membership by adding member counts.
Recompute on actual union indicators for the shortlist of up to 2048,
require at least three carriers and select twelve disjoint groups per
round, blocking their words later. Refit jointly for eight rounds.
The matched control requires a member among the top 64 available
singletons with at least three carriers using the same score. Both scan
the same table. Timings exclude construction and are descriptive only.

Effect recovery follows the original signed mean ratio [0.5,1.5] on
32 insertion contrasts per family split across contexts. Skill is one
minus contrast MSE divided by mean squared true change per stratum.
Rarest means insertion ranks 73–96. The context error compares predicted
and true differences on identical test inputs in both contexts. The null
metrics measure errors for zero-beta motifs, including collateral changes.
rare_hit counts rare active families with any major variant represented,
rare_full counts those with all major variants in one group. The major
variants exceed 0.5 single-window true affinity. These coverage metrics
are for diagnostics alone. Output retains the original per-seed results.

## Future learning, six further seeds 42101–42106

Learn a dictionary on the original task, freeze it, sample new inputs,
and draw new signed coefficients with the same active identities.
Target shared uses the same affinity family. Reversed adds an opposing
correction of twice the coefficient for the consensus word of every
active family. This deliberately severe shift tests whether a dictionary
has discarded information. Both tasks share the noise draw. Target
training sizes are nested. Each size uses an additional 1500 validation
labels for selection and 2000 separate test inputs. Lower is better.

| Target | Training | Original | Top64 | All pooled | Same words separate | Adaptive |
|---|---:|---:|---:|---:|---:|---:|
| Shared |500|2.414|2.274|2.246|3.377|2.245|
| Shared |2000|1.949|1.777|1.778|2.107|1.782|
| Shared |6000|1.812|1.618|1.609|1.728|1.601|
| Reversed |500|8.186|8.202|8.219|3.469|3.469|
| Reversed |2000|7.753|7.683|7.705|2.168|2.168|
| Reversed |6000|7.631|7.512|7.542|1.782|1.779|

Adaptive selects pooled, separate or joint readouts with three residual
scales using validation. Scale 0 is pooled and 2 is separate. The other
arms individually tune ridge on the same validation set. The oracle row
in the TSV supplies true affinities only and lacks private corrections.
This is a global choice with an intentionally stark shift. The flexible
learner stores all member identities and may fit more parameters. These
results show the cost of discarding distinctions under shift and little
advantage of full search over top64 for future tasks. Next test sparse
exceptions in unknown families with equal storage and validation budgets.

## Reproduction

Run in a copy of this directory. Scripts overwrite corresponding outputs.
Linux, Python 3.12, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, g++.

```sh
g++ -O3 -std=c++17 -shared -fPIC search.cpp -o search.so
for seed in $(seq 42011 42015); do python collect.py "$seed"; done
for seed in $(seq 42101 42106); do python transfer.py "$seed"; done
python summary.py
```

Smoke reruns of 42011 and 42101 reproduce all reported fields except wall
time after separating the NumPy reference module. The C++ table uses
roughly 170 MB plus working memory. No benchmark test inputs are used for
dictionary training, penalty selection or choosing among readouts.
