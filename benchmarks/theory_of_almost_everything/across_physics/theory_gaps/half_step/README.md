# How much hidden memory can imitate a reversible half-step?

2 January 2027 · [Plan](PLAN.md) · [Additional compression test](Followup.md) · [User messages](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-half-step.md) · [Lean audit](proof.log)

**Gemini's half-step is a useful test of the number of states an explanation needs.** A single visible bit cannot implement the same deterministic operation twice and flip itself. Four hidden states suffice for that. A measurement that changes the hidden state can also reproduce the proposed intermediate-measurement effect. With one additional reversible phase operation we obtain a stronger result.

**Exactly eight states between readings** are necessary and sufficient for a deterministic reversible hidden system in the gate family below, with a fixed binary readout, a phase operation preserving that bit, and no additional input during a gate sequence. The detector may exchange information at reads. The number eight excludes detector history, preparation resources and the setting controller outside a block. Counting their costs matters. These results do not require the universe to implement either of the models.

## What was checked

The GitHub author is Antigravity-Agent. I replayed the files indexed by [main](https://github.com/jutaipal/self-abstracting-networks/commit/43d470c9ae1b88d583677921b2c7e7941accf37c) at [0417199e](https://github.com/jutaipal/self-abstracting-networks/commit/0417199e1c01caa12c500c3db7b05aaaf9f55ef1), then the [09895c45 update](https://github.com/jutaipal/self-abstracting-networks/commit/09895c4560dd6ed95f4b707e79d8f57f4756c019) posted during the audit. All three Lean files passed with warnings fatal, as did the revised closure file. Both [original](out/gemini.json) and [updated](out/gemini2.json) calculator outputs were reproduced. The sources are unchanged. Some original headers claim zero dependence on Classical.choice. The printed dependency lists include it, including for the pigeonhole and dimension theorems. Lean accepted the proofs with standard foundations. No physical field equations are verified by the compiler.

| Source | What follows from its statements | What needs more assumptions |
|---|---|---|
| [Stepwise evolution](https://github.com/jutaipal/self-abstracting-networks/commit/a19c26d860f41100eba2f10d45983def8a748b4b) | Persistence followed by change precludes a time-independent next-state law on the current reading alone. No Boolean square root of NOT exists. The integer matrix obstruction, Gaussian integer square root and four-cycle check pass. | A failure of one-bit prediction does not establish intrinsic randomness. The matrix theorem quantifies over integers. The determinant follows from a supplied pure state, gate and subsystem split. The two-edge product is a path weight, with no barrier dynamics inferred. |
| [Information conservation](https://github.com/jutaipal/self-abstracting-networks/commit/da67aa8c61bfaac7b8a4ad17a1ba320b85aabc57) | Distinct deterministic outputs from a fixed macrostate require distinct hidden inputs. An injective reset of distinct records from a fixed bath requires distinct final bath states. A finite closed permutation recurs. | These cardinalities count alternatives. They do not identify the carrier, a source of decay, a heat law, a rate of entropy production or an expanding universe. |
| [Compositional closure](https://github.com/jutaipal/self-abstracting-networks/commit/0417199e1c01caa12c500c3db7b05aaaf9f55ef1) | The intersection of the specified dimension tests is 3. Two supplied sign gates give different determinants on one product input. A square of an additive integer signal has zero third difference. | Stability is defined as 1 ≤ D < 4, the component formula is supplied and wave propagation is represented by predicates. No derivation of dimension from composition follows. The two gates demonstrate freedom within that example. They establish neither which interaction nature uses nor the uniqueness of a particular experiment. |
| [Cross-representation update](https://github.com/jutaipal/self-abstracting-networks/commit/09895c4560dd6ed95f4b707e79d8f57f4756c019) | The bit-budget arithmetic and six length-five substrings for the 5/13 rotation check out. The supplied π prefix recovered the planted offset 13,729. | A real decoder, a null distribution and the complete selection and residual costs are needed. The 5/13 rotation is periodic. The floating-point irrational rotation and the CMB-stride suggestion are separate examples. |

## Two operationally equivalent accounts

[Simulation.lean](Simulation.lean) imports the actual Gaussian-integer half-step U. Its square equals four times NOT, with the common scale cancelling at readout. V acts on (a,b) by (a,ib). Prepare the positive visible value. A read returns the sign with weights proportional to the squared component magnitudes, followed by preparation of that sign's basis state. These are the amplitude hypothesis and measurement law supplied for comparison. They were not derived from composition.

The competing machine stores three signs (x,y,z). It reads z. U sends them to (x,−z,y), V to (−y,x,z). A preparation fixes one sign and uniformly fills the other two. All six such preparation classes are carried exactly into one another by these permutations. Counting the four allowed vertices gives the same readout weights as the corresponding amplitude pair. At readout, swap the two unobserved signs with two independent fair auxiliary signs. This swap is reversible if the displaced signs are retained.

Lean checks the matrix action on six nonzero rays, the hidden bijections, support transport under arbitrary pulse words, exact sign counts, the reset swap and equality of the integer weights of **every finite adaptive history**. An omitted intermediate result can be summed over. Without V the x sign can be dropped, leaving exactly the four-cycle in Gemini's proof. With a passive detector this cycle flips after two U steps even when read in between. With refresh it produces the same half-and-half result as the amplitude calculation.

There is no free supply of randomness in this construction. For d consecutive independent, unbiased readouts, all 2^d histories have positive weight. A deterministic explanation needs at least d bits of combined retained state and incoming information to support all histories. [Memory.lean](Memory.lean) applies the earlier [receiver bound](../carriers/Information.lean). The simulator uses two auxiliary signs at a refresh, which is sufficient and need not be minimal. A finite preloaded tape works for a finite horizon. An eight-state closed permutation by itself cannot supply an unbounded independent stream.

## What the observer can test

The [urH-ASA search](design.py) used the [unchanged experimental writer](../../../../../san/hasa/urhasa/experiment.py) with supplied competing mechanisms, commands and a final binary read. M is an intermediate measurement with its result discarded. Entries are probabilities of returning to the prepared positive sign. Each row ends with the same terminal measurement.

| Pulse word | Passive cycle | Refreshed four-cycle | Amplitude law | Eight-state simulator |
|---|---:|---:|---:|---:|
| UU | 0 | 0 | 0 | 0 |
| UMU | 0 | 1/2 | 1/2 | 1/2 |
| UVVU | 0 | 0 | 1 | 1 |
| U followed by six V and U | 0 | 0 | 1 | 1 |

The four-cycle alternatives include all four permutations of V that preserve the binary reading. The shortest single probe rejecting the passive models uses three operations. Against all refreshed four-state models it takes four. The engine selected UMU and UVVU together for the three distinguishable groups. A search without V found no separation between the refreshed model and the amplitude model. The proof extends that negative result to arbitrary lengths in this family. [Frozen choices](design.json)

### Why six phase pulses can certify eight states

Suppose the hidden state has fewer than eight possible values. V is one fixed permutation and cannot change the visible bit. At least one of the two readout sectors contains at most three states. Every cycle in that sector has length 1, 2 or 3, so six applications restore every state there. The final U cannot change its answer relative to the baseline on that sector.

For the same population of N preparations, let P count positive readings after U, B count returns after UU and E count returns after U V⁶ U. The exact bound is

\[
E-B \leq \max(P,N-P).
\]

The model under test gives P = N/2, B = 0 and E = N. Its two-fold excess over the allowed gain rules out all such systems of size below eight. The constructive converse in [Simulation.lean](Simulation.lean) attains the bound on required memory. [Memory.lean](Memory.lean) proves the count inequality using Gemini's finite pigeonhole result. [Checks.lean](Checks.lean) shows that errors of at most r on each of three measured counts add 3r to the right side when using the recorded P, E and B. Exact rejection survives all adverse count corners in our ideal example when N > 12r. [Resolution checks](out/precision.tsv). This is a deterministic common-population bound. Independent finite samples from experimental arms require sampling uncertainty as well.

The six-pulse search varied k in U V^k U with a known baseline and balanced intermediate sectors. It received possible short-cycle periods as nuisance rows. The conclusion about minimal repeats concerns a **single echo of this form**. It does not optimize over unspecified controls or combinations of several different echoes.

* [Independent implementation](terrain.py) checked [1,092 words](out/words.tsv) of lengths one through six. All 96 seeded six-read adaptive policies agreed on the complete distribution of records for the applicable equivalent models.
* [Exhaustive calibration](audit.py) enumerated every permutation U, every sector-preserving permutation V and every equally weighted pair of distinct positive starts on balanced four- and six-state sets. Require a balanced first read and a certain flip after UU. There were 16 and 10,368 qualifying assignments, respectively. **576 six-state assignments** matched the two-pulse return, and none matched the six-pulse return. A seven-state example attains precisely half the return. A four-state implementation using a separate clock to flip a hidden sign on alternate pulses can mimic both echoes. The clock adds a bit, or the update law has ceased to be fixed. [Witnesses and counts](out/results.json)
* [Simulated sampled test](out/sample.tsv) used 128 matched blocks, fresh counts of 128 per word, and an acceptance radius of 24 counts. All 512 reported the right group, including 256 deliberate unresolved pairs of origins. The maximum among 999 within-block [permutations](out/null.txt) was 227/512, upper-tail p = 0.001. Seeds 270105–270107. This checks the synthetic assay. There is no laboratory observation here.

## Finite checks on the calculator

* A simple local-phase sign shift can preserve every single-branch intensity. In the assumed inverse-distance phase model the joint combination is φ₀₀ − φ₀₁ − φ₁₀ + φ₁₁. [Checks.lean](Checks.lean) proves that separate row and column shifts cancel. For four collinear branch distances (220,240,200,220) µm, this gives 1/66 of the script's single-distance phase, about 0.012 instead of 0.791 radians. With the same minimum distance and different displacements the factor changes. The script's Bell value is conditional on its chosen pure state. It is not a prediction calibrated to an actual apparatus.
* The script's K₃ = 1.5 uses a separate π/3 rotation. In the half-step calculation the adjacent correlations are zero and the two-step correlation is −1, giving K₃ = 1. These are different settings.
* A positive square-law response 3+(1+n)² has exactly zero third difference. Flooring each reading after division by three makes that difference −1 with all counts still positive. A joint-only detector contribution also imitates a three-way source term. The script's tiny floating residue becomes exactly zero on scaling its decimal inputs by ten and using integers.
* Under the calculator's assumed exponential model the unbounded, discretized entropy agrees with its approximation at printed precision. A one-half-life window with a no-event symbol gives **34.63** rather than **69.26** bits per prepared trial. If survival per bin is q and binary entropy is h, sum the conditional contributions h(q) times the survival probability before each bin. With K bins this gives h(q)(1−q^K)/(1−q). A timestamp's entropy therefore depends on the observation protocol. The heat and cosmic-capacity values are assumptions and extrapolations external to the cardinality proof. [Arithmetic and sensitivity](out/sensitivity.json)

## Does the shifted-digit idea predict radiation records?

This follow-up was frozen after the new Gemini commit. It uses [the existing detector files and pinned hashes](../decay/sources.json) from [PhyPiDAQ](https://github.com/PhyPiDAQ/EducatorsGuide/tree/53b9c2879882c1a3691a3489171602e946b04733/experiments/data). Take disjoint triples of timestamps. A bit says whether the first gap is longer than the second. Drop ties. Use the first 256 bits to choose a generator, offset, stride and polarity. Leave a 32-bit gap. Predict the next 512 without refitting. These detectors have been studied before. This is a retrospective forecast check on detector intervals, not a single-nucleus history.

[Code and decoder](streams.py) test 262,248 parameter combinations from fractional π and √2 and a finite rotation. Each candidate packet charges 19 selection bits plus a 10-bit error count and the rounded-up log₂ of the number of error placements. Both sides share the exact decoder, generator menu, record length and extraction schedule. This is conditional MDL. The code does not presume a universal 64-bit cost for π. All packets decode exactly.

| Record | Events | Correct / 512 | Majority correct | Packet bits | Gain over raw |
|---|---:|---:|---:|---:|---:|
| Pitchblende | 10,228 | 244 | 261 | 536 | −24 |
| Radon | 2,497 | 281 | 255 | 533 | −21 |

Both records cost 518 bits in the alternative count-only code. The radon first-choice accuracy had a nominal one-sided p = 0.015 among 999 [block shuffles](out/shuffle.tsv), and p = 0.035 for shortness. These unadjusted diagnostics assume exchangeable 32-bit blocks. There are two targets, two diagnostics and previous analyses. Three candidates tied on each training prefix. On radon the other two got 264 and 262 right. The first choice scored 129/256 and 152/256 across the two halves, then **16/32** on the remaining bits in a post-hoc check. No fitted code compressed either forecast window. See [packets](out/streams.json) and [all ties](out/sensitivity.json).

All 36 planted clean-prefix cases predicted the injected error count. The 24 with zero or 64 errors saved at least 50 bits. The 12 with 160 errors saved 28 bits. None of 32 fair controls reached 50. Seeds 270108–270109. [Controls](out/stream_controls.tsv). Temporal structure could come from electronics, selection or source mixtures. We have no aligned spatial detector pair for the proposed motion test.

[Rarity.lean](Rarity.lean) adds the missing coding premise. If m distinct N-bit strings can each be decoded from a packet of at most N−B bits under one padded prefix code, then m·2^B ≤ 2^N. The probability bound 2^−B follows under a uniform N-bit null. It cannot by itself exclude stochastic laws or establish a geometric origin. A biased or correlated source need not assign equal probabilities to strings.

## Reproduce

Lean 4.16.0 with Std, Python 3.12 and NumPy 2.3.5. Fetch the unified-self-abstractor-api history so both pinned source commits are available. From this directory run `nohup sh verify.sh > replay.log 2>&1` then `cmp replay.log proof.log`. Alternatively set ORIGINALS and UPDATE to absolute directories containing the respective three Lean files and calculator, and RADIATION to the two CSVs. The checker validates hashes, uses temporary build outputs, recompiles with warnings fatal and checks each output byte for byte. The new proof drafts needed explicit equality symmetry, case splits and matching simplifications on both sides of an induction. All checks were repeated. There are 26 new audited theorems. The upstream branches and historical sources were left unchanged.

[Study plan](https://github.com/jutaipal/self-abstracting-networks/commit/758b848a4494d297898a86556ebe1761cc64ee46) · [Frozen pulse designs](https://github.com/jutaipal/self-abstracting-networks/commit/86f52fec5e3bbaa837aaacbb173f97438f65c724) · [Echo outcomes and frozen stream test](https://github.com/jutaipal/self-abstracting-networks/commit/445a34ff9a7dc95cb1b4464ac9523d90f0cce779)

* **Goal** — decide whether an internal observer can attribute an apparently random readout to a particular component.
* **Where I stopped** — the amplitude law and the refreshed eight-state simulation are exactly equivalent on the specified controls. The experiment constrains memory under assumptions about isolation and stationarity.
* **Clues toward a solution** — an unmetered clock or refresh can change a dimension bound. Measuring in the middle can alter the tested state.
* **Likely unlock** — independently constrain information exchange during pulses or enlarge the control family and rederive the least hidden capacity.
* **Smallest discriminating experiment** — with such a bound in place, compare UU, a separate one-U calibration, and U V⁶ U. Do not insert a read inside the latter two-pulse sequence with the phase block.
