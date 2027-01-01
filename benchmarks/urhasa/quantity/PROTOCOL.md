# Quantity versus operation • 1 January 2027

> OK, can you use urH-ASA to derive the separation of quantity and operation from the data itself? Test against a standard transformer on unseen counts and reversed instructions, and commit to SAN.

OpenAI Codex (GPT-6, reasoning setting unavailable). Branch urHASA-quantity-operation
off urHASA at a967c68cb57e6477624ccd043f3e7403d3379f17. Follow-up to
[the frozen Pythia assay](https://github.com/jutaipal/reasoning_helper/tree/f916a34791f4a63e34fc4b22fa6e44b5e4b5725c/experiments/contrast_readouts).
This controlled pilot is registered before fitting. No natural-language
semantics, pretraining, external labels or count supervision.

## Task and withheld evidence

Randomly recode nine input symbols and three answer IDs for each of six
paired seeds 86401–86406. Give the solvers only raw token strings and a
categorical answer. Lists have two counted symbols and an irrelevant
third symbol in random order. No count, partition, boundary, sign,
matching identifier or dictionary is exposed. The answer identifies the
more or less frequent of the two symbols, with a separate tie class.
Each list is paired with the list exchanging the counted identities.
The scorer alone knows their names. The experiment supplies a deliberately
crossed training design, a strong structural prior.

In the generator's private notation A and C ask for more, B and D for
less. E and F reverse an instruction. Train on A, B, C, D, EA and FD.
Test EB and FC for the first time after model selection. E and F have
each been grounded on one inner instruction, so the question is whether
their effect transfers to the other. Also test repeated reversals EEA and
FFD separately. A truly unobserved arbitrary token has no identifiable
meaning. Include a withheld-grounding control and a counterworld that
agrees on training labels and changes the held-out rule.

Train at lengths 16, 20 and 24 with counts 1–6. Reserve disjoint unordered
count pairs for validation and a familiar-range test. New counts are 7–10
at length 20 (within training lengths), 7–10 at length 36 and 11–17 at
length 36. The far panel includes a new gap of six. Check exact sequence,
symbol-swap orbit and count-profile separation across partitions. Give
both methods identical discovery rows. Use validation only for checkpoint
selection. Seal all fits before evaluating the test panels.

## Models

1. Search for a complete crossing of two token subsequences by enumerating
   alphabet splits and both orientations. Derive latent classes by equality
   of observed answer profiles. Search small integer token weights and
   reductions including sum and order-sensitive alternatives, without
   supplying the correct weights. Infer local action tables from paired
   outputs. Discover a common language between instruction actions and
   empirical edits of the list using the existing UrHASA.discover.
   Translate unseen compounds with that writer. Abstain on incompatible
   or ambiguous explanations. Document the prior, alternatives and costs.
2. Standard bidirectional transformer classifier from scratch, 2 blocks,
   4 heads, width 32, feed-forward 64, CLS pooling, sinusoidal positions,
   AdamW and cross-entropy. Also run the same model with positions removed.
   Fixed 20 epochs, batches 96, warm-up and cosine schedule, validation
   negative log-likelihood selects the epoch. No task-specific features.
3. Include a direct symbolic table-composition baseline without the
   common-language bridge, an instruction lookup without composition,
   a token-additive baseline, and exact counting with the supplied grammar
   as a task check. Test held-out order changes and label randomisation
   preserving entire instruction bundles and paired swaps. Use the same
   procedures for null discovery. A paired null cannot be taken to make
   within-list answers independent.
4. Check whether a different rule such as first occurrence can be
   recovered instead of the count solution on an alternate training world.
   Record any nonidentifiability and any shortcut that scores well.

## Endpoints

Primary is joint correct response to both directions for each non-tied
list on **new counts at familiar length with withheld combinations**,
averaged over the two reversal pairs, compared with the standard
transformer. Use a two-sided exact paired seed sign randomisation. All
other contrasts exploratory. Six seeds share a task and are not six
independent problems. Report raw accuracy, reversals regardless of truth,
tie and gap-one performance, abstentions, calibration, worst errors, drift,
confident failures, model size and cost. Re-evaluate discovered reasoning
on held-out panels, retain per-row results and check a deterministic replay.
Do not infer human or biological mechanisms from this task.

### Exploratory additions before opening the test panels

Keep the independent table solver free of any writer checks. On the same
standard checkpoint, replay each learned prefix permutation on its
inner singleton's probabilities. This hybrid intervenes on instruction
execution while retaining the transformer's base decision. Count a
wrong prediction with confidence at least 0.9 as catastrophic. Compare
one randomly retained member per training swap pair with both members
of half the pairs. The same sample size tests reliance on exact edits.
Keep the specified whole-bundle null. Since the generator orders the
twins by count, also test the symbolic solver with independent random
orientations of each shuffled bundle. These controls are exploratory.
