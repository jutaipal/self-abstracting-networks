# Can H-ASA revise the language in which it searches?

1 January 2027 · [Original contradiction experiment](../README.md) · [Protocol](PROTOCOL.md) · [Opt-in API](../../../../../../san/hasa/revision.py) · [Primary results](out/summary.tsv) · [Resolution study](out/adaptive_summary.tsv) · [Last challenge](out/counterexample_summary.tsv)

**H-ASA rejected all 20 previous false accepts on its first follow-up.** At the original error radius it identified 2 replacements uniquely. In 18 cases two different programs were closer than that radius everywhere. When offered finer instruments, it separated all 18 and passed an independent challenge for each. All 20 replacements predicted 256 withheld continuous settings apiece to better than 1e-9.

**The simpler fixed language also solved all 20 at the original precision.** The extra ambiguity came from allowing composition. Its benefit appeared on a separate nested test. With the original tolerance, H-ASA's learned language recovered 78/96 nested targets, matching full enumeration at 37% fewer candidate evaluations. A fixed one-step language recovered zero. This is a targeted synthetic mechanism test. Nothing here establishes a physical law, a new interaction between quantum mechanics and gravity, or performance on the repository's separate PWM500 track.

## What the program learned

H-ASA starts with [binary actuator data](../out/endpoints.tsv.gz), a separate confirmation panel that breaks a proxy correlation and the continuous experimental bounds. The existing projector supplies a fitted response graph and rival ways to insert a switch. Let t be a control, product or minimum from those rivals. The switch can act before f, giving f(xt), or after f, giving t f(x). The simulator uses f(x) = sin²(x/2) or x². The software receives numbers and bounds, with the generating code kept outside the search module.

The previous [stress test](../out/stress.tsv) replaced t by t + t(1−t)/2. On the first reading, 20/96 continuations produced a unique wrong answer under the old model and 76 produced no answer. The 20 had maximum errors of 0.120–0.426 on the new test draws. Their identities and this distortion were known when designing the extension. They are a debugging target, not a blind discovery test.

1. **Supplied language.** Generate endpoint-preserving edits t + (k/8)[h(t) − (1−t)h(0) − t h(1)] for four supplied primitives t², t³, |t−1/2|/2 and sin(2πt)/(2π). Use signed nonzero integers from −8 to 8, omitting k < −4 for the cube to preserve monotonicity. The identity is also available. Every edit fits the old binary endpoints exactly. This restriction makes interventions informative.
2. **Self-abstraction.** Using solved one-step programs, factor repeated edit syntax across different values of k into a production with a parameter slot. Try each such dictionary and the empty dictionary. Keep the shortest prefix message including its header. The winning symbol changes the next set of legal searches by permitting a tied second application. Freezing produces an immutable, expandable dictionary. A new fit can drop the production. This is one learned production within a hand-specified grammar. The primitive family, parameter grid, depth cap and coding scheme are supplied.
3. **Calibration.** Seeds 74501–74508 give 16 separate runs. All 16 passed a singleton challenge with 1e-9 precision after the coarse first reading. Fourteen use the quadratic edit, two use the fold. Coefficients have magnitude 1/4 or 3/4. This curated skew favours learning the quadratic operation and omits the old magnitude 1/2. Only the checked programs enter compression. The [dictionary](out/dictionary.json) was committed before evaluation. The header costs one bit without a macro and three with one. Each plain edit costs eight bits. A macro call costs six and a non-macro edit ten in the new code. Thus 1 + 16 × 8 = 129 bits becomes 3 + 14 × 6 + 2 × 10 = 107 bits. These are conditional syntax costs given the shared decoder and trace count. They exclude response graphs, measurements and the code for learning.
4. **Sequential falsification.** Replace the gate in every rival, discard only candidates outside the observation interval and keep the initial library for review. At each follow-up sample 512 bounded designs. Prefer many sorted adjacent gaps exceeding 2r and r with smooth gap terms, where r is the measurement radius. A surviving singleton must pass a different setting sensitive to local gate perturbations ±t(1−t)/4. A challenge can invalidate the entire pool. There is no guarantee of globally optimal design.

## Primary comparison

Replay the original first setting and noiseless reading with r = 0.025000001. Allow up to six additional experiments with the same radius, using noiseless responses unless marked. Confirm only a singleton passing its separate challenge. Score it against 256 new points after the decision. A recovery requires maximum absolute error ≤ 1e-9. In the table each triple gives **correct / wrong / no decision**. No decision includes incompatible, provisional and ambiguous cases.

| Method | Gates per rival | Original 20 | All curved 96 | New nested 96 |
|---|---:|---:|---:|---:|
| Original language with challenge | 1 | 0 / 1 / 19 | 0 / 1 / 95 | 0 / 0 / 96 |
| Fixed one-step language | 61 | 20 / 0 / 0 | 96 / 0 / 0 | 0 / 20 / 76 |
| Learned language | 77 | 2 / 0 / 18 | 24 / 0 / 72 | 78 / 0 / 18 |
| All tied depth-two edits | 121 | 2 / 0 / 18 | 24 / 0 / 72 | 78 / 0 / 18 |
| Learned, random setting | 77 | 0 / 0 / 20 | 0 / 0 / 96 | 37 / 0 / 59 |
| Learned, bounded uniform noise | 77 | 13 / 0 / 7 | 76 / 0 / 20 | 86 / 0 / 10 |
| Learned, 1e-9 follow-up radius | 77 | 20 / 0 / 0 | 96 / 0 / 0 | 96 / 0 / 0 |

The transfer test applies the same learned edit twice with a shared coefficient of ±3/8 or ±5/8, absent from calibration. The full and learned languages used 1,700,249 and 1,073,647 candidate-setting predictions respectively, counting proposal scoring and filtering, excluding endpoint fitting and evaluation. The learned design used 2.91 measurements on average, random 4.96 with much less computation. Random and directed methods have the same measurement cap. The learned language matched the per-seed recovery counts of the full grammar. The test favours the chosen type of reuse. It gives no reason to expect equal coverage on arbitrary nested expressions.

The unchanged-world check also revealed a cost. With a known finite library the old stage recovered 96/96. The learned library admitted only 48 at coarse precision. Under the adaptive policy below it admitted 72. In the other 24 square-input cases the expressions (xt)² and x² times the edited gate t² coincide identically. A unique syntactic winner is impossible even with perfect measurements. This is a limitation of the single-program stopping rule.

## Why the 18 ties persist at coarse precision

The [exploratory continuation](FOLLOWUP.md) starts after inspecting the primary outcomes. All 18 ambiguous pools contained exactly the true gate t + u/2 and two applications of t + u/4, where u = t(1−t) is recomputed on each call. Expanding the second program and subtracting the first gives

$$
d(t)=\frac{u}{16}\left(1-2t-\frac{u}{4}\right).
$$

Since |u′| ≤ 1 and u ≤ 1/4, the derivative of d has absolute value at most (1 + 1/2 + 1/8)/16 = 13/128. The [exact rational certificate](followup.py) evaluates |d| at i/1024 for i = 0,…,1024, adding (13/128)/2048 for the most distant point between samples. In the phase family the response is at most 7.4/2 = 3.7 times as sensitive to the gate, and after the square it is at most 1.6² = 2.56 times as sensitive. The resulting discrepancy is at most 0.024120, strictly below r. The two square-before cases lie outside this certificate and were uniquely solved.

With the simulator returning the true center and the solver retaining all programs within r, no number of such readings can eliminate the other candidate. This is specific to interval compatibility. Independent noise sometimes moves a reading far enough from a rival to exclude it. The bounded-noise test uses one reproducible draw per follow-up and offers no worst-case guarantee.

## Let the learner request precision

The experimenter offers six radii r/2ʲ for j = 0,…,5. The learner searches for the coarsest radius for which a sampled setting gives a sorted adjacent gap strictly larger than twice that radius. No reading can then retain both sides of this gap. It optimizes the previous score over eligible settings. If none exists, it uses the finest level without a guarantee. The final challenge always uses the finest instrument by policy. Finer readings are an additional resource. The code does not claim to minimize monetary cost.

- **Resume.** After the six previous readings, 10 cases needed a split at r/4, eight at r/8. All 18 passed a further challenge at r/32. For example, in 74301_phase_1 the proposed x = 3.018028 and control 6 = 0.763555 gave 0.850569 at r/8. The next setting x = 2.986748 and control 6 = 0.372589 gave 0.455265. All nine coordinates, readings and original record IDs are preserved in [the log](out/adaptive_trials.tsv.gz) and [score file](out/adaptive.tsv).
- **Restart.** From the original first observation the 20 all recovered in 3.85 follow-ups on average, at most four. The largest held-out error was 8.33 × 10⁻¹⁶. All 96 curved cases also recovered with independent uniform errors bounded by the requested radii. This is one simulated noise trajectory per case. The 96 nested cases all recovered with noiseless responses.
- **Broken measurement link.** Swap active actuator wiring with inactive columns consistently across follow-ups within each seed, leaving original calibration and the first reading fixed. All 96 corrupted curved trials ended incompatible. This is a grouped negative control, not a significance test.

## Try to break the remaining wrong explanations

The original adversarial simulator chooses an anchor a equal to the first queried control and uses t + t(1−t)(t−a)/2. It agrees with the unedited gate at both endpoints and at the first query. It is missing from the learned grammar. The primary coarse policy confirmed 51 wrong answers out of 96. The adaptive policy reduced that to 5, assigning the same periodic form to all five. A separate exponential control produced 2/96 wrong confirmations at coarse precision and zero with the adaptive policy.

The [last challenge](COUNTEREXAMPLE.md) takes a confirmed gate output v and its history vᵢ. It constructs the pair

$$
v_\pm = v \pm \frac{v(1-v)}4 \prod_i\frac{v-v_i}{\max(v_i,1-v_i)}.
$$

Both shadow programs remain within [0,1] and exactly match the survivor at every earlier intervention. They can leave the fitted grammar. They serve only to choose a new setting maximizing their predicted output gap among 512 samples. Measure at r/32 and test the confirmed law itself. The [paired comparison](out/counterexample.tsv) uses a single independent random setting at the same radius as a control.

| Test | Wrong programs reaching final probe | Rejected by random probe | Rejected by constructed probe |
|---|---:|---:|---:|
| Earlier adversarial cases, used for diagnosis | 5 | 5 | 5 |
| Fresh adversarial cases, seeds 74701–74708 | 10 | 5 | 10 |

The constructed probe retained all 360 correct programs challenged across both cohorts. The omitted adversarial law still has no representation in the fitted library. These probes converted mistaken confident answers to abstentions. A different function can always be made to agree on any finite sequence of settings. The extra test offers falsification, never universal certification.

## Reproducibility and limits

The independent unit is a seed, with shared settings across families, policies and possible continuations. Each 96-case cohort has eight seeds and 32 panels. Calibration 74501–74508, original 74301–74308, nested 74601–74608 and last challenge 74701–74708 are separate. Transfer uses related simulators. New test points measure interpolation on the stated domains. No 96-independent-trial interpretation is warranted. All secondary experiments were motivated by primary outcomes. The replay comparisons reuse the same test draws, so only the new cohorts contribute fresh seed groups.

The [terrain](terrain.py) is separate from [calibration](measure.py), [evaluation](evaluate.py), [adaptive design](followup.py), [counterexamples](counterexample.py) and the [independent audit](audit.py). The audit imports neither solver nor simulator, uses the cosine identity for the phase response, reconstructs the original queries, and checks responses and held-out errors. [Raw scores](out/scores.tsv) link by ID to [all primary follow-ups](out/trials.tsv.gz). The [final study histories](out/counterexample_trials.tsv.gz) have their own IDs. Test inputs are reproducible from the stored seed plus 2000000. Each policy sees only its own readings.

From this directory, run

~~~bash
nohup bash replay.sh > replay.log 2>&1 &
wait $!
tail -n 15 replay.log
~~~

Python 3.12.16, NumPy 2.3.5, one BLAS thread. A clean CPU replay took 41.7 s with peak child RSS 65,236 KiB here, including 8 original and 10 revision unit tests and the audit. [Input manifest](INPUTS.sha256) and [output manifest](OUTPUTS.sha256) are checked before byte comparison. Numerical library or gzip version differences can affect byte checks. [Audit results](out/audit.txt) agreed within 2 × 10⁻¹².

## Open question

**Goal** — separate predictive equivalence from identification of a mechanism.

**Where I stopped** — the API keeps all compatible syntactic programs. It abstains even on exactly equivalent implementations and cannot invent arbitrary primitives.

**Clues toward a solution** — the 24 square identities are exact. The 18 curved aliases are only approximate and separate at higher resolution. A coarse numerical merge would lose this distinction.

**Likely unlock** — use proof-checked algebraic equivalence for pooling predictions, preserve individual implementations, and request a different kind of measurement if internal placement matters.

**Smallest discriminating experiment** — compare the two square placements with a measurement of the argument entering the square at x = 1 and t = 1/2. They predict 1/2 and 1 internally despite identical final output. Test that the same pooling rule leaves the 18 reversible near-ties intact.
