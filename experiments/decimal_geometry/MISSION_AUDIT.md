# Is the SAN mission complete?

**No.** The strongest evidence I found supports useful components and some predictive gains. The remaining question is whether the system can expose a missing assumption, obtain a discriminating observation and use the lesson to predict better on the next problem under matched resources.

Review date 1 January 2027. This is a targeted inspection of source code and stored results across the linked branches. I reanalysed the reported per-element correlations. I did not retrain the biological models or audit every branch.

## What the repository actually asks for

The [main mission](https://github.com/jutaipal/self-abstracting-networks/blob/626656029c898c45c210efccc41344838d0be233/MISSION.md) requires predictive performance on independent sequences, calibrated single-base effects, rare and weak mechanism recovery, sample and cycle efficiency, and productive use of biophysical priors. The [predictive modelling mission](https://github.com/jutaipal/self-abstracting-networks/blob/e7cf3865a0fabd1a422a9ca527b6553a6d70e297/SAN_Predictive_Modelling_Mission.md) adds designing missing observations and measuring transfer with versus without previous lessons. The [finite projection note](https://github.com/jutaipal/self-abstracting-networks/blob/38862f1892ae13bd8088bf4d415f58c1aee10e39/adversarial_self_abstractor/proofs/finite_projection/OPTIMAL_OR_SOLVED.md) already separates short descriptions from agreement about future observations.

The [main index](https://github.com/jutaipal/self-abstracting-networks/blob/626656029c898c45c210efccc41344838d0be233/README.md) describes an earlier API snapshot. I inspected the [unified branch at 65ebd3ce](https://github.com/jutaipal/self-abstracting-networks/tree/65ebd3ce548a2f71b6820e1cf6ae8c5597413342).

| Capability already present | Boundary relevant to this experiment |
|---|---|
| [H-ASA math projection](../../san/hasa/math_graph_projector.py#L430) | The basis includes norms, square roots and trigonometric functions. Recovering one can reflect the supplied vocabulary. |
| [Finite ambiguity resolver](../../san/hasa/finitist_graph_mdl.py) | Chooses a minimax probe from given alternatives and probes. It cannot challenge a missing model by itself. |
| [SemanticComposer](../../san/visionary/semantic_composer.py#L1294) | Its language path explicitly returns a heuristic blueprint. Numeric composition delegates to a residual injector. Orthogonality alone cannot certify a proposed physical meaning. |
| [Experimental direction head](../../san/hasa/experimental_direction.py#L815) and [orchestrator](../../san/hasa/orchestrator.py#L1124) | The head ranks supplied data types and has a trust update. The inspected run method exports a future plan. A subsequent independent observation and demonstrated transfer still need to be tested. |

The [decimal experiment](README.md) supplied the hypothesis classes and the generator of potential probes externally. It shows why generating rivals, checking their observational implications and revising the available measurements are distinct operations. The code already performs parts of each. An additional general-purpose API is optional.

## Evidence against declaring victory

**Prior integration has measurable benefits.** The [three-seed lentiMPRA results](https://github.com/jutaipal/self-abstracting-networks/blob/646824921f298161c613b24a3df92fa55cf53e2e/benchmarks/biophys_bolton/results/human_lentimpra_3seed_cagi5_rigor_gpu_game.json) compare ensembles with the same seeds. The [larger follow-up](https://github.com/jutaipal/self-abstracting-networks/blob/1031cdf9bb946cd482eb8a6ebb439e865571fab5/benchmarks/biophys_bolton/results/human_statmech_foundation_c176_173tf_gpu_game.json) changed capacity, priors and training together. Its numbers illustrate a trade-off and cannot isolate which change caused it.

| Three-seed ensemble | K562 R² | K562 minus HepG2 R² | Pooled CAGI5 Pearson r |
|---|---:|---:|---:|
| Pure LegNet | 0.6440 | 0.4369 | 0.4367 |
| StatMech 160 TF | 0.6479 | 0.4564 | 0.4631 |
| StatMech 173 TF, wider trunk | 0.6315 | 0.4699 | 0.4351 |

The [human ITSA comparison](https://github.com/jutaipal/self-abstracting-networks/blob/e1d3d0d12f6be0ea04dd4d3a95dda67dd1198934/inference_self_abstraction/runs/flagship_human_consolidation/flagship_human_consolidation_results.json) shows a separate trade-off. Relative to its dilated CNN, PureCrystal increased K562 variant correlation from 0.2167 to 0.2789 and reduced normalized flank clutter from 0.1671 to 0.1347. K562 sequence R² decreased from 0.4515 to 0.4253 and the rate of errors above 1 increased from 1.25% to 1.50%. These experiments have different designs. Their absolute scores should stay separate.

**Variant-level precision and locus-level transfer answer different questions.** In the first comparison the [bootstrap code](https://github.com/jutaipal/self-abstracting-networks/blob/646824921f298161c613b24a3df92fa55cf53e2e/benchmarks/biophys_bolton/human_lentimpra_3seed_cagi5_rigor_gpu_game.py#L103-L123) resamples individual rows and converts a bootstrap standard deviation to a normal-tail probability. The small reported pooled p-value does not quantify transfer to new loci. Correlation also leaves calibration slope and systematic bias unresolved.

I took the eight [primary elements specified by the code](https://github.com/jutaipal/self-abstracting-networks/blob/646824921f298161c613b24a3df92fa55cf53e2e/benchmarks/biophys_bolton/human_lentimpra_3seed_cagi5_rigor_gpu_game.py#L76) to avoid counting repeated measurements as independent loci. The comment above the set still says seven, whereas the set and output contain eight. This audit leaves the source unchanged.

| Locus | Change in Pearson r, 160 TF minus pure |
|---|---:|
| BCL11A | −0.0192 |
| F9 | +0.0309 |
| GP1BA | +0.0171 |
| HBB | −0.0001 |
| HBG1 | +0.0164 |
| LDLR | +0.0879 |
| PKLR-48h | +0.0067 |
| SORT1 | +0.0048 |

The equal-locus mean difference was +0.01806 with 6/8 positive at published precision. Omitting LDLR reduced it to +0.00809. Under independent within-locus model-label exchangeability, 28 of 256 sign assignments were at least as extreme in absolute mean (two-sided 0.1094). Four-place input rounding gives a conservative range of 0.0938–0.1094 for the tail fraction. This exploratory calculation uses a different estimand from the pooled bootstrap. Shared assays or related loci can weaken exchangeability. Eight loci give limited power. This result leaves the direction promising and the transfer magnitude uncertain.

[Input correlations](correlations.json) · [Script](locus_audit.py) · [All omissions](locus_audit.json). The original JSON had Git blob `f13b779cfe913fb2ebdd1a680a36dba80197be58`. Supplying its path as the script's first argument verifies every input value. No sequence, assay or label was generated or altered.

## The next discriminating test

1. **Freeze two tasks and an evaluator.** Choose independent archived datasets, split by locus, sequence family and assay origin, and hold out a second context for transfer. Withhold entire groups during model development. Preserve directional variant effects, effect calibration, rare-mechanism sensitivity and specificity, catastrophic-error thresholds and learning curves. Keep a separate synthetic track with known rare mechanisms.
2. **Make proposed explanations predict.** Require every semantic proposal to specify what observation would distinguish it from the incumbent. Include a challenger that reproduces all current evidence within error. Let the director propose additional observable quantities when its supplied choices cannot separate the rivals. Rank by expected improvement in the target decision per cost.
3. **Reveal and revise.** Use a blinded evaluator to reveal only requested observations from an acquisition pool. Charge for observations, prior access and search. Compare with random and fixed acquisition, the current fixed-menu director, strong tuned predictors and matched methods with the same priors. Test matched decoys and group-preserving permutations. Reserve untouched data for the final decision.
4. **Measure learning across problems.** Freeze the resulting lesson and compare it with a memory reset and a shuffled lesson on the new task. Record matched-budget errors and examples, cycles, time and memory to reach prespecified targets. A win requires a reproducible benefit on new groups with acceptable calibration, rare-case and catastrophic-error performance.

**Open problem.** The goal is autonomous choice of new measurements. This pilot stopped at hand-specified families of rivals and a deterministic direction generator. The change in optimal probe after expanding the family is a clue. A useful next capability would translate any surviving pair of predictive programs into affordable observable disagreements. The smallest test is to hide the nonquadratic family and oblique probe list from the director, then ask whether it can generate a separating measurement under the same budget. A null result would localize the gap before expensive biological work.
