# MR001 mini AG: why does the network miss weak motifs?

The learning curve (`../learning_curve/`) shows the network recovers 39/40 motifs given 48000
sequences, so the MR001 failure at n=6000 is not an inability to represent rare motifs. Five arms
at n=6000, seeds 41001/41002, ask which of the usual explanations is responsible. `run.py` is
imported unchanged; only the noise level, the network width and the regression target vary.

| arm | sigma | width | target | tests |
|---|---|---|---|---|
| base | 2 | 32 | y | reference |
| noiseless | 0 | 32 | y | memorisation of label noise |
| lownoise | 0.5 | 32 | y | dose-response on the same |
| narrow | 2 | 8 | y | capacity available for memorisation |
| residual | 2 | 32 | y minus true contribution of ranks 1-12 | interference from strong motifs |

Mean over the two seeds. The residual arm removes ten active identities and
two nulls (ranks 6 and 12), leaving 30 active among 36 remaining candidates.
Version 2 records the denominator directly and leaves original TSVs unchanged.

| arm | network recovered | train excess | test excess | recursive64 recovered |
|---|---|---|---|---|
| base | 4.5/40 | 3.13 | 6.90 | 40/40 |
| noiseless | 7.5/40 | 1.27 | 5.36 | 40/40 |
| lownoise | 7.5/40 | 1.80 | 5.50 | 40/40 |
| narrow | 4.5/40 | 5.18 | 6.69 | 40/40 |
| residual | 0/30 | 4.14 | 4.46 | 30/30 |

The weak-motif deficit persists without label noise and at the tested smaller
width. Removing ranks 1–12 does not restore recovery. It also lowers total
signal variance and the validation-selected epoch falls to 3 or 5. The base
network already recovered only one and zero of these same 30 identities.
These interventions alone cannot identify a unique cause of failure.
