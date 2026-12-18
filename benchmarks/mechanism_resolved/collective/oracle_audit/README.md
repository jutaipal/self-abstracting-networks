# Where does rare-effect recovery fail in MR004?

Exploratory review on 18 December 2026.

## Reproduce

Run python audit.py followed by python summarise.py from this directory in a fresh copy. Dependencies and baseline provenance are in the parent README. The NumPy baseline is shared with the follow-up. The original audit loaded equivalent functions from the pinned retest.py and used the same exhaustive lookup. The initial 42006 run reproduces the published pooled and oracle results to rounding. In seed 42008 a reverse-complement collision required relaxing the original expectation of exactly four distinct canonical words. The rerun includes all five seeds.

## What was measured

Each simulation contains 96 synthetic motif families with 84 active in one or both contexts. Interaction effects are disabled. Discovery uses 4,500 training observations. All models fit a context-specific ridge readout on 6,000 observations and select its penalty on 1,500. Excess MSE compares predictions with noiseless truth on 2,000 independent samples per seed. Lower is better. Mean null MSE is for changes following insertions of inactive motifs, including incidental effects on other motifs.

The recovery criterion follows the repository. The predicted mean effect of a matched insertion must be between half and 1.5 times the true mean effect in the given context. The 32 matched changes per motif are divided between contexts. Rare means ranks 73 through 96 by nominal insertion frequency. Skill is one minus intervention MSE divided by true mean squared change. Counts pool motif-context effects, which share data within seed. The independent simulation unit is the seed. This is a descriptive comparison with five seeds. The same 96 identities and their context effects are evaluated across methods within each seed.

## Models

- discovered uses the repository's selective grouping from observed training data. Only this model discovers families without privileged information.
- known_consensus gets the highest-probability word from every true PWM.
- known_variants_separate gets every major variant of every PWM as a separate indicator, with more fitted coefficients. This is a comparison of sharing and parameter count together.
- known_families_if_hit keeps only true families for which the discovered dictionary contains at least one major variant, completes each perfectly, and discards unrelated words. This changes the channel count and removes false discoveries. It is a diagnostic of coverage, not a precise causal decomposition.
- known_families gets a single binary presence indicator per ground-truth family. Major variants are the canonical words whose true single-window affinity exceeds 0.5. In this generator two variable positions give four major variants, occasionally three after reverse-complement collapse.
- known_pwm gets the generator's actual continuous affinity for each motif. None of the models receives response coefficients or gates.

The binary threshold works especially well for the steep, nearly discrete affinity function used here. The results do not show that binary presence suffices on real expression data. A hit in coverage.tsv means that the final learned dictionary contains that word somewhere, irrespective of its grouping or fitted coefficient. Missing a family at this step does not exclude an indirect predictive proxy or an earlier rejected proposal.
