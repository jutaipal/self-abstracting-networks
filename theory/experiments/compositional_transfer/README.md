# Compositional transfer: first held-out context experiment

Protocol committed before execution at 6ce04e8; source 65924d7. Exact
JS benchmark function executed in four seed batches; CLI wrapper not
separately run. 48 seeds, three scenarios, seven sample prefixes,
1008 paired rows. No target labels used for source model selection.
Leave-one-edge-out selection refits interaction PCA without the left
edge. The source graph is known, and the source evidence is noisy
coefficient vectors after a common parent is assumed removed; not raw
DNA source data. Held-out target regression uses raw Gaussian examples.
All target errors are population excess squared coefficient errors.

The graph has effective resistance .9777778 vs shortest path length 3,
so the best unbiased linear contrast uses 3.068 times less variance
than one path, in the stated equal-noise model. The empirical predictors
use Bayesian graph shrinkage rather than this unbiased contrast.

First tested target count attaining mean excess error <=.5:

| Method | Stable | Revised | Private |
|---|---:|---:|---:|
| Frozen singleton bank | 4 | >128 | >128 |
| Pair-residual PCA | >128 | >128 | >128 |
| Adaptive old/new bank | 4 | >128 | >128 |
| Adaptive + private shrinkage | 8 | 64 | >128 |
| Full graph isotropic | 64 | 64 | 128 |
| Full graph empirical covariance | 64 | 64 | 128 |
| Target-only ridge | 64 | 64 | 64 |
| Oracle interaction span | 4 | 4 | >128 |

Stable: all 48 source decisions retain the old bank. At four target
observations the frozen/adaptive risk is .4861 vs 2.7214 target-only.
This is a positive compositional transfer result with a supplied
composition law, not an advantage attributable to revision.

Revised: source selection replaces the bank in 35/48 seeds; projected
lost energy .9194 vs 1.5124 frozen, .8056 always-replace PCA. At 16
examples risk 1.2765 vs 1.8878 frozen (32.4% lower), but ordinary
PCA 1.1749 and graph covariance 1.0875. None of the fixed rank-four
learners reaches the target, despite the oracle reaching it at four.
Hybrid at 64 .3807 vs covariance .3478. Private target (energy 4):
target-only beats all tested transfer models at 64 (.4849).
The private-hybrid risk at 128 .5082 narrowly misses the threshold;
do not round it into success. No unique advantage of self-abstraction.

The old and revised true banks share two of four directions. A complete
replacement throws away useful old evidence. Next test partial
revision of the bank, keeping capacity and source observations fixed.
The exact same graph, noisy designs and threshold should be reused on
fresh seeds with a matched conventional covariance-shrinkage baseline.
This test is one-step source reconstruction, not repeated nonlinear
graph editing. No actual TF, neural, inference-compute or human data.
