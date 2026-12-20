# Research log

## 19 December 2026 · Hypothesis and design

The leading hypothesis is that normalising before a forward–backward–forward pass can reveal small coherent mechanisms in an estimated layer. Test the specific contribution of normalisation. Treat recovery of a compact shared computation and gains in prediction as separate outcomes. The four directions and first tests are in the [branch note](README.md).

## 19 December 2026 · Shared wiring

[Direct graph comparison](CONNECTOME.md) found 2.095× as many rectangles as expected in one worm graph, versus 0.999× across five digit RNNs. The worm ratio remained 1.910× with reciprocal pairs held fixed. The graph comparison motivates a computation test. It cannot identify a biological learning rule.

## 19 December 2026 · First algebraic test

[Proof](THEORY.md) and [20-seed test](LAYER.md). Hard normalised spectral truncation helped on disjoint rules but showed no clear benefit over ordinary truncation on overlapping outputs. The pure cubic operation was particularly poor for rare effects. Next test a signed threshold on input similarity before averaging, allowing shared outputs. Use fresh seeds and include independent adverse controls.

## 19 December 2026 · Signed row comparisons

[One-step pooling](POOL.md) fixed the shared-output failure across 20 fresh seeds. One reusable profile per input failed when inputs mixed multiple rules. The compiled layer was smaller than the dense one in coherent cases. The experiment also points to a stronger control, applying sparsity after a spectral projection as well as before it.

## 19 December 2026 · Several general profiles per input

[Composition test](COMPOSE.md) on 20 fresh seeds per condition. Projection reduced mixed-input error by 62.2% against single-profile pooling. After adding a validation-tuned spectral control, the difference attributable to preliminary signed pooling was only 2.9% on mixed inputs. It remained substantial for separate and overlapping outputs. [The exact validation gain](THEORY.md) relates a one-dimensional change in abstraction to correlation with fresh evidence.

## 19 December 2026 · From a linear table to a trained ReLU layer

[Signed curvature](nonlinear/ALGEBRA.md) isolates nonlinear changes in slope. The initial test across 12 seeds recovered 23/24 rare bends on orthogonal directions after a compact refit, versus 0/24 before and 22/24 from a direct data moment with the same refit. With 768 examples the edit recovered 6/24. Separate the effect of the matrix from subsequent optimisation. The direct estimator is a serious alternative if starting from scratch.

## 19 December 2026 · Testing the limits

[Handwritten digit parity and residual growth](nonlinear/README.md). On scaled digits the edit used 8.42 units instead of 96 and lost 0.22 percentage points of accuracy. Its MSE rose from .1077 to .1218. In a fresh 20-seed synthetic comparison at 1,536 training examples the hybrid recovered 35/40 rare effects, versus 34/40 when growing from an affine model. Its extra benefit over direct growth was small and uncertain. With 768 training examples both missed most rare effects. The [variance identity](nonlinear/ALGEBRA.md) gives a conditional explanation for how residuals can help.

## 19 December 2026 · Competing rules, co-firing and coordinated edits

[Known rule versus memorised ID](competition/README.md). A paired cross-covariance transfers readout weights exactly when both sets of detectors exist in the four-unit example. In trained networks the input covariance explained most of the improvement. Suppressing self-similarity helped further with one-hot tags but failed with strong dense tags.

[Across four layers](competition/WORMHOLE.md). Chain coverage was a poor predictor of a useful early shortcut. Predictable residuals lost across layers were more informative. In a constructed shared-mode network every gradient vanished at exact collapse. A coordinated edit transmitted the missing contrast without changing any gate. Perturbed starts also recovered under sufficiently long Adam training. These experiments distinguish exact obstruction from finite-time difficulty.

## 19 December 2026 · Feedback, thresholds and calibration

[Can a feedback loop recover a lost distinction?](competition/CIRCULAR.md) A rank-one return recovered a gated contrast exactly and failed on an information-destroying projection with the same firing matrices. The 32 perturbed starts still required a forward edit for rapid recovery among the methods tested. On 80 trained starts a fixed long loop hurt. Validation selection helped on 128 new starts, but output calibration alone was stronger. Combining the two lowered average error while increasing rare-case error. On a further 128 runs a single local correction with an exception check improved average MSE from .44183 to .43600. The rare-case difference remained uncertain.

## 19 December 2026 · Temporary release of recurrent gain

[Stability bound and offline replay](competition/SLEEP.md). A contracting waking mode forgets temporary activity once it settles. On 48 trained starts, bounded feedback at high gain changed rare-case predictions durably only when a separate weight update stored the change. On 64 fresh starts, raising gain during labelled replay lowered calibrated rare error from 1.411 to 1.343 but increased overall error from .411 to .425. Doubling the rare examples during replay gave 1.289 and .417. Crossing the contraction bound showed no clear extra rare benefit.

## 19 December 2026 · Learning what to forget

[Alternating projection and feedback](../replay_lab/REPORT.md) exposed the importance of knowing which transformations preserve a target. Projecting paired differences reduced synthetic MSE from 0.594 to 0.162, yet on translated digits a hard projection erased useful distinctions.

[Graph programs and two informative probes](routes/README.md). With the pilot protocol fixed before scoring, split search reproduced every exhaustive training vote on 72 tasks. It solved 10/12 eight-step switch problems with a median 4.79× speedup on solved pairs. Commuting graphs hid order from all methods. A separate follow-up on single rules recovered the exact word on 22/24 tasks by choosing two graphs that broke this symmetry, versus 4/24 at random. The learner received a known program family. Discovering a valid equivalence inside a network remains open.

## 19 December 2026 · Which paths can be replaced?

[Inside the network](paths/README.md). The preplanned single-source test found 15/16 successful H3 shortcuts under weak distraction and 0/16 at H1. Shuffled labels also admitted shortcuts. Co-firing accompanied the common rule more reliably than the rare exception. Four signed path directions compressed the final two layers more faithfully than gate co-firing. A separate two-moment input transformation reduced strong-tag test MSE from 0.499 to 0.196 on 16 new seeds. Direct labels matched the result. On weak tags the edit raised rare MSE from 0.113 to 0.368. No training speedup has been established.

## 19 December 2026 · Combining competing matrix operations

[Parallel networks and 49 variants for the RTX 3060](parallel/README.md). On 12 pilot seeds, shrinking the input weights outside a shared span every two blocks reduced mean test MSE from .744 to .407. The direct-label version gave .400. Rewinding and rotating were less productive. A better average could hide a missed sign reversal.

[Multiplicative correction and alternating projections](parallel/BANDS.md). A common sign estimate turned a rare reversal into a linear correlation. On 48 fresh seeds, restricting discrete candidates by how well their unrounded projections aligned on new cases reduced four-sign rare MSE from 1.235 to .113 at 2,048 training cases and five-sign rare MSE from 1.640 to .466 at 4,096. With five signs at 2,048 cases the check always fell back to the baseline. It also declined all Gaussian controls and missed useful jittered cases. This demonstrates a shortcut within a specific synthetic family. The larger neural suite awaits a GPU run.

## 19 December 2026 · RTX 3060 confirmation and recursive extraction

[Archive, audit and controls](parallel/rtx3060/README.md). Repeated agreement edits reduced MSE from .4552 to .2324 in 80/80 seed panels, with little advantage from two networks. Direct-label edits gave .2290. Rotation and half rewind lost all 80 comparisons. The candidate projections helped on the sign switch alone. Selecting a replacement by geometry without checking its predictions hurt overall. On fresh low-nuisance independent tasks, subtracting the common fit before seeking a second direction cut MSE from .2855 for parallel fits to .00094. Under high nuisance parallel fitting won 21/24. On shuffled nested controls a better average could accompany worse rare predictions.

## 19 December 2026 · Matched branching experiment ready

[Four matrix searches](branching/README.md) share a budget of 84 proposals each. The test reserves 100 fresh seeds and adds 128 independent nuisance dimensions in a separate paired check, because coordinate rescaling alone need not change a least-squares projection. All 18 CPU smoke cells completed across a pause and resume. Seven checks passed locally. CUDA validation and the full comparison are pending.

## 20 December 2026 · Revising the parent helps on nested rules

[100-seed GPU verification](branching/results/README.md). At 128 inputs reversible search lowered high-nuisance MSE from .0925 to .0387 against branching. The gain came from nested exceptions. With 128 extra nuisance coordinates the advantage disappeared. All four primary comparisons passed. Pure noise exposed overfitting.
