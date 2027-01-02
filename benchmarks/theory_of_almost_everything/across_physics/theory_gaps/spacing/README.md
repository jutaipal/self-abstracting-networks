# Can a graph be identified from spacings?

2 January 2027 · [Plan](PLAN.md) · [Frozen rule](Lock.md) · [Further tests](Followup.md) · [Lean](Rectangle.lean) · [Gemini corrections](gemini.patch) · [User prompts](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-spacing.md)

**An observer can recover some relations between measurements. Spacing statistics alone cannot determine their origin.** The test separated an additive endpoint rule from shuffled assignments of the same numbers. A continuous surface with the same responses survived every test. This limits what the evidence says about the physical universe.

## What the search found

Suppose two starting states and two end states give four transitions. Represent them by a,b,c,d in row order. Give the observer the categorical endpoints but hide d. Using a development grid of 625 assignments and all 24 permutations, [urH-ASA](design.py) searched signed sums using each edge at most once. The vocabulary, order of edges, distinction between shared and exchangeable inputs and two-by-two layout were supplied. The coefficients were selected without looking at spectra. This is search over a specified family. It did not discover the existence of atomic states or invent spectroscopy.

The [range-based search](ranges.json) separated the finite development tables using just two readings. This uses the scale bounds. We retained that negative finding and asked for a signed identity that vanishes on every assignment. The writer rejected every shorter word and returned [1, −2, −3, 4](design.json), meaning a − b − c + d = 0. Hence

**Predicted fourth measurement = second + third − first.**

[Seven Lean 4 results](proof.log) include a counterexample with identical multisets, the unique linear identity up to scale for endpoint differences, a four-error bound and an exact ambiguity. The table arises from differences of integer vertex values if and only if it can be sampled at the four corners of an affine function with integer coefficients. Extending that same affine formula to real coordinates gives a continuous rival. One can likewise move any hidden label between models that share the same readout without enabling a perfect decoder. These proofs concern this class of observations. Other graphs can fail the test. The test cannot tell us where fluctuations originate.

## Matched synthetic tests

[Simulation](evaluate.py) used seeds 731021 and 731063, each with 128 panels of 32 independent rectangles per condition. Vertex coordinates were random integers from 0 to 1,000. Noise was added to the edges before rounding. The exchangeable control independently reassigns each quartet without changing any measured number, gap, histogram, or spacing statistic. The continuous additive alternative is evaluated at the same four corners, with exactly the same noise. All equalities are checked in code.

For each rectangle the inferred pairing has to give strictly smaller fourth-value error than both alternatives. Ties fail. If assignments within a quartet are uniformly exchangeable, at most one of three pairings can win. Use the one-sided binomial upper tail at 1% across independent rectangles. This is a test of the specified exchangeability assumption. [Raw panels](out) and [summary](out/summary.json) retain the failures.

| Noise SD, grid units | Endpoint differences | Continuous affine rival | Reassigned, identical spacings | Half reassigned |
|---|---:|---:|---:|---:|
| 5 | 256/256 | 256/256 | 1/256 | 229/256 |
| 100 | 250/256 | 250/256 | 2/256 | 108/256 |
| 500 | 12/256 | 12/256 | 1/256 | 5/256 |

Independent lognormal numbers passed on 1/256 panels. More importantly, squaring the edge values passed on **256/256** panels. Ranking can detect ordering much more broadly than the proposed law. In a separate noiseless accuracy check both the original and squared values gave 4,086/4,096 rank wins. The exact equality held in 4,096 versus only 72 cases. This prompted the [additional accuracy test](Followup.md) before fetching six further spectra.

## Observed transition data

We used [NIST ASD](https://physics.nist.gov/PhysRefData/ASD/Html/lineshelp.html) vacuum **observed** wavelengths in nm. We converted each to reciprocal centimetres by dividing 10,000,000 by the wavelength, then rounded to a grid of 0.000001 inverse centimetres. No Ritz wavelengths or numeric level energies enter the prediction. Within each neutral species, categorical configuration, term and J identify candidate vertices. [The extractor](followup.py) excludes incomplete labels, self-edges and all duplicated categorical pairs. It uses lexicographic order on labels to select vertex-disjoint rectangles without inspecting the values. The fourth measurement is used only for evaluation. [Per-edge data](extra) include the anonymized endpoints, measured wavelengths, uncertainties where available and references.

| Spectrum | Rank wins / rectangles | Median absolute prediction error, inverse cm | Compatible at one tabulated uncertainty per input |
|---|---:|---:|---:|
| H | 2/3 | 0.000073 | 3/3 |
| Fe | 121/123 | 0.006754 | 113/123 |
| Mg | 10/10 | 0.011119 | unavailable |
| Ca | 3/3 | 0.130718 | unavailable |
| Ti | 77/77 | 0.009297 | 75/77 |
| Cr | 64/64 | 0.125280 | 58/59 |
| Co | 5/5 | 0.055777 | unavailable |
| Ni | 5/5 | 0.059066 | unavailable |

**First two species.** Hydrogen alone was underpowered. The iron result persisted in 90/90 panels without duplicate wavelength strings. Two of 1,024 independent within-quartet reassignments of iron passed the predeclared 0.005 cutoff. Yet 122/123 iron panels were linked by shared source references. A common rotation of assignments within each reference component gave a tail probability of 1/3 for both species. Treating all 123 rectangles as independent experiments would be misleading.

**Six subsequent species.** The fixed sign rule won in 164/164 rectangles, with all six species favoring the same pairing. Only one of 729 possible common rotations within species matched this score. That fraction assumes independent, exchangeable orientations by species. The same database practices may span species. This is conditional evidence for a relation in the catalogued assignments. The endpoint classifications may themselves have been informed by the measured lines. No independent experimental confirmation of their origin follows.

**Absolute errors and the stronger control.** For each available wavelength uncertainty, transform both interval endpoints, then check if the four signed intervals admit zero. This measures compatibility at reported precision. It does not assume a joint confidence level. Among the six follow-up spectra only Ti and Cr provided all four uncertainties on usable panels. Of those 136 rectangles, 133 were compatible. Sort by predicted fourth value, exchange adjacent withheld measurements with their uncertainties and preserve all measured values. The original assignment beat the swap on total absolute error for 80/80 disjoint pairs across the six species. On the 134 paired rectangles with uncertainties available for both assignments, compatibility fell from 131 to zero. [All controls and alternative partitions](extra/summary.json).

## What was corrected and rerun

The reviewed detector and astronomy programs live on [a separate Gemini revision](https://github.com/jutaipal/self-abstracting-networks/commit/eed160f73c2454f7bbf5bfb8f85bf1d212c4536a). This branch stores a [patch](gemini.patch) against that revision and an automatic isolated replay. Neither main nor the upstream shared API was changed.

* **Spacing tests.** The old shape score remains available as pattern_candidate. The candidate now requires coherence in at least four independently populated lattice cells, or a repeated two-level clustering pattern. The first lattice-only draft failed Gemini's tree positive. The second check restored that case. Tied ranks use midranks, so a constant series cannot become a ramp. A scalar flag describes morphology. The method explicitly abstains on graph origin. The incidence test above is separate and requires the additional endpoint labels.
* **Fresh stress tests.** At 106 and 846 input values (105 and 800 gaps retained), the old gate flagged 82/88 lognormal and 88/88 more skewed continuous samples across the two fresh seeds. The revised gate flagged 0/176, and recovered all 88 lattice and 88 nested-cluster controls. Neither gate called the fresh normal or uniform-gap controls. On the development seed the new gate lost one of 44 cluster cases. These are results for the spacing channel only. Other channels can still detect order or quantization. The cutoffs are empirical and the diagnostic z scores are not universal significance levels. [Development](replay/controls_729137.tsv) · [Fresh A](replay/controls_731021.tsv) · [Fresh B](replay/controls_731063.tsv).
* **Synthetic physics.** The normalized projection now stays between zero and one before additive instrument noise. Disjoint bytes let all five channels run on the simulated bit records. Byte-imposed quantization cannot vote for a physical lattice. The classical and controlled-phase gates are supplied. The resulting CHSH values, 0.022 and 2.748, and the entropy transform describe seeded simulation only. No certification of fresh physical randomness. The [synthetic suite](replay/synthetic_qm_gravity_check.json) retained the planted π example. It recovered π at 95/100 overlapping offsets in the [original 4,000-bit test](replay/review_shifts.json) and 100/100 in each of two [3,600-bit blocks](replay/digit_shifts.json). No claim about observed radioactive decay follows.
* **Real scalar scans.** Nuclear residuals and atomic sequences still showed order. Neither hydrogen nor iron, before or after shuffling, passed the revised spacing gate. The original gravity decimation aliased parts of the passband. With antialiasing, both the post-event and off-event windows trigger order or frequency channels. A generic spectral flag cannot be called a merger effect. With the merger excluded from both time-slide windows the peak at 70.07 ms had an empirical tail of 0.398 over 200 slides. The live bit service has no independently measured physical source in this test and is excluded from this pinned physical comparison. [Scalar replay](replay/multiscale_cross_rep_scan.json) · [Echo null](replay/echo_null.tsv).

### Astronomy holdouts

The earlier SAN call supplied the evaluation labels for screening and confirmation. The new call partitions development data internally and reserves the outer observations. It splits events by GPS time and planets at 2022, removing hosts shared with later observations from development. Mass estimates labelled as radius-derived are excluded. The comparison keeps projection selection internal, calls the graph's actual batch evaluator, uses the same adviser and seed for SAN controls, and exchanges blocks of targets of equal group size within the development splits. Permuting only outer test labels left the three saved prediction vectors unchanged in a [separate leakage test](replay/leakage.tsv).

| Outer test | n | SAN R² | Math-graph R² | SAN after development shuffling |
|---|---:|---:|---:|---:|
| Radiated fraction | 134 | −0.002 | 0.604 | −0.002 |
| Effective spin | 134 | −0.019 | −0.007 | −0.019 |
| Orbital period | 987 | 0.992 | 0.992 | −0.003 |
| Planet mass | 885 | 0.804 | 0.803 | 0.407 |

The earlier 0.725 radiated-fraction SAN score did not survive. Fewer fitting examples and a different selection set also matter. The positive shuffled planet mass score is a warning. The shuffle preserves group size and structure and can retain predictive information. Inputs and outputs are catalogue estimates with possible shared derivations. These scores do not by themselves show discovery of a law. [Predictions and complete logs](replay/astro_blackbox_discovery_results.json).

## Reproduce

Use Lean 4.16.0, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and h5py 3.16.0. Run `nohup sh verify.sh > local.log 2>&1` in this directory. [The script](verify.sh) reads the pinned Git object or a supplied absolute GEMINI_SOURCE tree, applies the patch to a temporary export, and checks the proof, design, panels, holdouts, all 12 unit tests and result files. The initial replay matched all numerical files but found seven randomly generated advice IDs. The check now masks only those UUID suffixes and requires the count to remain seven. See the [full verification log](verification.log). It accepts an absolute DATA_DIR cache or downloads [initial](sources.json) and [follow-up](extras.json) inputs, requiring exact digests. Live catalogues change. A new release needs its own manifest. Raw observations used in the rectangle tests, prediction tables, seeds and negative controls are committed. The original full archives are external. The proof draft needed direct unfolding of the finite equality predicate for the example. The corrected proof uses no placeholders. [Prompt and commit record](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-spacing.md).

**Goal** — identify the mechanism producing the relation. **Where I stopped** — the smooth additive rival and the graph agree at every sampled corner. **Clues toward a solution** — endpoint identity supplies information that spacing lacks. **Likely unlock** — an independently manipulated control on which the mechanisms predict different responses, with a calibrated readout. **Smallest discriminating experiment** — choose one additional intervention where two specified rivals differ by more than their combined uncertainty. Such an intervention is impossible when both rivals implement the same observable law on all accessible inputs.
