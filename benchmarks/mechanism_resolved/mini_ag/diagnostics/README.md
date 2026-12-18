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

Mean over the two seeds. Functional recovery is out of the 40 active identities; the 8 null identities have zero true effect and are never counted as recovered, they are scored separately by the null response.

| arm | network /40 | train excess | test excess | recursive64 /40 |
|---|---|---|---|---|
| base | 4.5 | 3.13 | 6.90 | 40 |
| noiseless | 7.5 | 1.27 | 5.36 | 40 |
| lownoise | 7.5 | 1.80 | 5.50 | 40 |
| narrow | 4.5 | 5.18 | 6.69 | 40 |
| residual | 0.0 | 4.14 | 4.46 | 30 of the 36 still in the target |

Three candidate explanations fail:

- **Not label noise.** At sigma=0 the network still recovers 6 and 9 of 40 and keeps a 3.9-point
  train-test gap. With no noise in the labels, what it overfits is the random background sequence.
- **Not capacity.** The 4209-parameter network is no better and underfits (train excess 5.18,
  close to its test excess), so removing room to memorise does not redirect it to the weak motifs.
- **Not interference from the strong motifs.** Deleting the true contribution of ranks 1-12 from the
  target leaves the weak motifs untouched and gives the network a cleaner objective; recovery falls
  to 0 of 40 and it stops improving after 3 to 5 epochs. Recursive discovery recovers 30 of the 36
  motifs that remain in the same target, so the evidence is still there.

What is left is the calibration of the search. A motif in roughly 70 of 6000 sequences carries a
per-sequence signal-to-noise ratio near 0.02 and is not separable, by local gradient steps, from the
many background 7-mers that fit as well by chance. `bank()` scores all 8192 canonical 7-mers with a
variance-stabilised statistic, so each candidate is compared against the alternatives that were not
taken; gradient descent has no equivalent comparison. This predicts a threshold in n rather than a
representational limit, which is what the learning curve shows.

Note: in the residual arm the removed motifs carry 6.66 of the 11.44 total signal variance, so that
arm also lowers the overall signal-to-noise ratio; its null-control set additionally contains the 12
removed identities. Two seeds.
