# A two-reading test without phase calibration

1 January 2027 · [Graph-first parent](../README.md) · [Protocol](PROTOCOL.md) · [Model coding plan](META.md) · [What can an observer see from inside?](observer/README.md)

**Yes in the extended simulator, conditional on a mechanical reference.** The original scalar readout alone cannot distinguish the four explanations at any fixed geometry. A new optional [urHASA experiment search](../../../../../../../san/hasa/urhasa/experiment.py) composed two interventions from permitted operations. It recovered the correct explanation for all 1,024 paired synthetic cases without a reading of phase, displacement, force or mechanical gain. Reversing the assumed relative direction of two impulses made all 1,024 answers wrong.

**What was divided?** We searched over ways to encode an explanation. The shortest division at the original token prices changed vocabulary *inside* expressions according to their parent operator. It had no boundary between small and large objects. Changing prices changed the winner. All the representations of a given model expand to identical formulas. A separate [observer-only experiment](observer/README.md) shows when a microscopic change can leave memory in visible predictions and when it is invisible.

## The apparatus and the impossibility result

[Preparation](prepare.py) extracts only the four primary (scale s, harmonic h) pairs common to all eight previous scalar fits. They are (−1,1), (−½,2), (½,2), (1,1). For any prescribed path contrast Φ each predicts cos(hsΦ) = cos Φ. Given the same noisy history even an adaptive policy must choose the same distribution of next settings. Induction gives identical transcript laws. Infinite precision and more static geometries cannot settle this.

[Instrument](instrument.py) supplies a new physical premise. A short source pulse k changes the radial velocity by −ks at radius 1, using the derivative of s/r. The independent mechanical push u has known relative units and direction. Coast for d with unknown response g, fixed within a batch with either sign and magnitude in [0.5,1.5]. Only the final real interference value is measured, with absolute error at most 0.01.

$$
R=1+g d (u-ks),\qquad y=\cos\!\left(hs\,t(1/R-1/b)\right).
$$

Here t is exposure and b is the reference distance. Require R ≥ 0.35 for every allowed gain and hypothesis. These are normalized synthetic pulses. The experiment writer received these operations and bounds. It generated the sequences, readout settings and batch. It did not invent the apparatus, the common scale, the derivative link, or a theory of gravity.

One reading cannot guarantee identification. Pick the two s values of the same sign opposite u (either sign if u = 0). The two absolute velocities have ratio at most two whenever nonzero, so gains within the allowed factor of three can match their displacements exactly. Zero motion is also ambiguous. Without any push an entire sequence can be mimicked by preserving gs. Without any source pulse motion is independent of s.

[Search](select_batch.py) enumerates words up to three commands and 24 meter settings, then deduplicates response enclosures. Each model's gain domain is covered by 16 closed intervals. Bound cosine over each interval including interior extrema. For each of 1,536 pairs of cells with different labels, take the largest interval separation across the batch. Maximize the smallest of these values, first minimizing reading count. Binary search with bit sets solves the one- or two-reading cover exactly for those enclosures. A gap above twice the error radius suffices. The enclosures relax correlations within cells and use floating point with 10⁻¹² padding, without a formal rounding proof.

| Search | Signatures | Chosen (k, u, d, t, b) | Worst gap |
|---|---:|---|---:|
| Static / no push / no source pulse | 14 / 158 / 350 | No separating pair | — |
| Up to two commands | 494 | (0.2, 0, 1, 4, 1.5) and (0, −0.15, 0.5, 10, 2) | 0.064726 |
| Up to three | 1,694 | (0.2, −0.1, 1, 4, 1.5) and (0.3, 0.2, 0.5, 4, 1.5) | 0.143047 |

[Design frozen before simulation](out/design.json) at 005d76a. The [forward simulator](simulate.py) uses a centered finite difference and multiplies complex amplitudes. The inverse sees only settings and readings. A surviving label must match both readings in at least one common gain cell.

## Results and failure modes

| Two readings | Correct unique | Wrong unique | Ambiguous | Incompatible |
|---|---:|---:|---:|---:|
| Designed | 1,024 | 0 | 0 | 0 |
| Short | 1,024 | 0 | 0 | 0 |
| Random feasible pair | 627 | 0 | 397 | 0 |
| Static | 0 | 0 | 1,024 | 0 |
| No push | 0 | 0 | 1,024 | 0 |
| Gain redrawn between readings | 370 | 41 | 0 | 613 |
| Opposite relative impulse | 0 | 1,024 | 0 | 0 |
| Outside family, (0.75, 1) | 0 | 0 | 0 | 256 |

Seeds 75201–75208, 32 independent gain draws each with uniform magnitude and equiprobable sign. Both bounded errors, gains and random pairs were matched across four counterfactual worlds. There are 256 preparations per policy, not 1,024 independent replicates. A five-bit meter gave 1,024 correct designed and 381 random. Reassigning the four labels by whole seed blocks with seed 75300 gave at most 608/1,024 in 999 draws. This checks label association in a finite simulator. Reversing relative actuation exactly imitates −s. Rejecting one unmodelled case gives no general assurance against such aliases.

[Raw data](out/observations.tsv.gz) · [Counts](out/summary.tsv) · [Permutations](out/null.tsv) · [Certificates](out/certificates.tsv)

## Which description is shortest?

[Compile](meta.py) after recovering each world from an anonymous [record](out/blind.json). Reuse the translation and masks for graph seed 75101. The earlier eight tasks are cos(hx), signed radial magnitude s/r², sqrt(z), cos(hx sqrt(z)), and indexed path contrasts for 2, 4, 6 and 8 edges. The two clock laws remain extra hypotheses. Add the response D with radius r and motion r + gd(u − ks/r²). D predicts as a function of gd. Only the inverse hides g. In D the public ports r0 to r3 carry u, k, gd and b. Path tasks use them as distances.

[Task partitions](out/scores.tsv) cover every unlabelled grouping, 4,140 for eight outputs and 21,147 for nine, including all 255 two-way assignments for nine. Each block may have a prefix formula, explicit computational graph, selected shared subtrees or [up to two learned definitions](vocabulary.py) from repeated fragments with at most two holes. Search all permitted definitions and minimize call costs recursively. Share the indexed path rule once per block. Pay for the price and suite, group count, partition rank, two-bit representation per block, bodies, 29 translation bits and 20 signs. The original formula/graph/mixed results for eight tasks become 179/222/180 from 182/225/183 because the new task header saves three bits.

| Nine outputs, s = h = 1 | Original prices, bits | Alternate prices, bits |
|---|---:|---:|
| One formula vocabulary | 269 | 260 |
| One explicit graph | 346 | 346 |
| Mixed, one group | 267 | 251 |
| Learned, one group | 265 | 249 |
| Best two groups of tasks | 277 | 258 |
| Forced graph and math | 286 | 277 |
| Separate roles, share paths only | 295 | 286 |
| One context vocabulary | 285 | 285 |
| Two context vocabularies | 261 | 261 |

These are conditional program lengths for the same outputs, before one common bit to choose task or context format. The original token costs are five bits. Alternative terminals, operators and references cost six, four and two plus index where applicable. The independent context code has its own fixed prices. The learned one-group rule reuses the inverse square in both force and D, a relation supplied in the dynamics. One group won the task search in every world at both prices. A fixed decoder supporting both formats gives a best **262 bits** with original prices and **250** if both schedules are available. These costs are conditional on a supplied interpreter and interface, not minimum lengths over arbitrary scientific theories.

## Can the split cut across formulas?

The exploratory [context search](dialects.py) permits a different vocabulary at every node, selected by the root or parent operator. Search all 21,147 partitions of these nine contexts, paying for group count, partition rank and each subset of 24 symbols by cardinality and combinatorial rank. Child tokens have fixed width within their vocabulary. No routing flags are needed because the parent is already decoded. Under the first two-group optimum for s = h = 1, children of multiplication, reciprocal or indexed sum share a vocabulary, and the root and other positions share another. The sets of allowed tokens overlap. The 65-bit token saving pays for 41 extra header bits. This is syntactic regularity within the given language.

| (s, h) | Best context count | Best context bits | Best task code at original / alternate prices |
|---|---:|---:|---:|
| (−1, 1) | 2 | 286 | 285 / 269 |
| (−½, 2) | 2 | 323 | 319 / 297 |
| (½, 2) | 3 | 292 | 299 / 277 |
| (1, 1) | 2 | 261 | 265 / 249 |

[Shuffle control](out/context_null.tsv) repeats the entire two-way search on 999 within-arity token shuffles per world, preserving shapes and frequencies. Gains over one vocabulary were 39, 52, 37 and 24 bits in table order. Each exceeded its own shuffle maximum, empirical p = 0.001 each, 0.004 after four-way Bonferroni correction. Shuffles can destroy repetition and meaning. These are exploratory tests of syntax only. [Holding out groups of expressions](out/context_transfer.tsv) and fitting the split anew, fixed half-count smoothing improved total forecast log loss by 4.20 bits for the unit world. The learned boundaries changed. This check uses the three held-out groups Q/G/C, force/D, and the indexed path. It does not count the four path sizes as independent examples.

## Costs and verification

[Recorded bit strings](out/checked.tsv) decode with [one joint reader](read_model.py). A trusted label would need 2 bits given the four candidates. To audit how the label was obtained, the full transcript adds 51 bits or the shorter design adds 45. Pay one count bit, two width bits, two length bits per word, four per action, five per meter and B per reply. The least sufficient B in 4–7 with gap > 2(0.01 + 2⁻ᴮ) is five or six respectively. [All 2,048 transcripts](certify.py) recovered the intended model. Acquisition is optional for prediction. The joint source decoder adds 74,460 bits once, given Python, NumPy and public task conventions. Auditing the evidence adds 78,992 bits with urHASA supplied, or 1,583,693 including its replay imports. These are raw source bytes with gamma lengths per file. A dedicated smaller decoder could change the ranking.

[Audit](out/audit.txt) decoded all 332 programs. They gave exactly the same expanded trees, translations and masks within each world and suite. Across 920,624 numerical checks including repeated predictions the largest absolute error was 1.48 × 10⁻¹⁴. Checks used new geometry and independent complex amplitude and derivative calculations, plus the old real-valued test and far targets only for the original unit model. No old calibration file is present in the replay sandbox until after all program choices are frozen. The synthetic generator shares physical assumptions with the predictors.

From here, Python 3.12.16 and NumPy 2.3.5, one CPU thread. The [script](replay.sh) checks input hashes and all output bytes in an isolated temporary tree. The [observer study](observer/README.md) has its own replay.

```bash
nohup bash replay.sh > unanchored.log 2>&1 && tail -n 4 unanchored.log
```

## Open question

- **Goal** — distinguish physical coupling from an equally predictive visible law.
- **Where I stopped** — coupling direction, calibration between impulses, clock substitution and observation maps were supplied. These simulations cannot identify the number of physical axiom systems.
- **Clues toward a solution** — the reversed actuator gives perfect false identification. History reveals relative motion while a common phase cancels.
- **Likely unlock** — independently constrain the actuator and require each theory to specify how an observer-accessible intervention transforms its state.
- **Smallest discriminating experiment** — compare a phase reversal and a sham after matched visible histories. Freeze both accounts' predictions first. If both transform identically, record equivalence under that intervention.
