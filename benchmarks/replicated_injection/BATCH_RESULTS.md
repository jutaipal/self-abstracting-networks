# Buying 256 labels did not replace 1,024

[Locked specification](BATCH_PROTOCOL.md) · [Means](results/batch.summary.tsv) · [Contrasts](results/batch.paired.tsv) · [Scores and acquired row indices](results/batch.raw.tar.gz) · [Costs](results/batch.cost.tsv)

**The proposed one-third saving in total labels failed.** On 24 new simulated panels with a supplied dictionary, the admitted prior using expected-gain selection had 2.16 more units of clean MSE than random acquisition of 1,024 labels (paired 95% interval +0.37 to +4.29). It won on only five panels. At the same 256-label acquisition budget its error fell by 3.36 versus random (0.71 to 6.94), winning on 16 panels. These are two different questions. The first was the locked primary comparison.

| Acquisition | All labels | Clean MSE | High / low MSE | Rare recovered | Rare signed | Decoy specificity | Catastrophes | Severity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| None | 1,280 | 228.61 | 1788 / 21.1 | 4.09% | 13.65% | 55.8% | 16.4% | 38.0 |
| Random 256 | 1,536 | 225.80 | 1763 / 21.5 | 4.23% | 12.73% | 60.8% | 16.1% | 38.2 |
| Expected gain 256 | 1,536 | 222.44 | 1726 / 23.1 | 3.88% | 12.87% | 58.2% | 16.5% | 37.4 |
| Variance 256 | 1,536 | 222.27 | 1722 / 23.5 | 4.22% | 13.30% | 55.8% | 16.8% | 36.8 |
| Disagreement 256 | 1,536 | 221.86 | 1725 / 22.5 | 4.41% | 13.11% | 57.9% | 16.6% | 37.2 |
| Random 1,024 | 2,304 | 220.29 | 1703 / 23.6 | 4.63% | 13.55% | 58.3% | 16.2% | 37.5 |

The other comparisons are descriptive. Disagreement was quickest and numerically best at 256. Its difference from random 1,024 was +1.57 (−0.44 to +3.32), which does not establish equivalence. Relative to equal-budget random, expected gain helped high-response rows at the cost of low-response rows. The rare recovery difference was −0.35 percentage points (−1.56 to +0.72). The weak-recovery criterion itself has a large chance component in [the separate CNN study](PWM_RESULTS.md). Rare mean squared effect error for gain was 2.14 versus 2.33 and 2.49 for the random comparators.

For gain selection, tuned ridge scored 238.00 and fixed sharp encoding 278.61. The fixed encoding's 41.9% rare signed sensitivity came with just 1.7% decoy specificity. In raw rows, p and lower describe the policy's shared admission decision. Only the admit arm uses it. The summary leaves activations blank for the other two readouts.

All selectors started with 768 labels and could inspect 4,096 inputs. Each arm additionally spent 512 distinct confirmation labels. The average panel took 33.35 s, including 21.21 s for generation and scanning. Gain used 3.36 s after preparation, variance 2.92 s, disagreement 0.42 s. Average worker peak RSS was 598 MiB. Exact [timings](results/batch.time.tar.gz) are recorded. Follow up with the inexpensive disagreement baseline and with an objective that explicitly values rare responses. Neither the pool nor the assumed linear uncertainty model establishes transfer outside the simulator.
