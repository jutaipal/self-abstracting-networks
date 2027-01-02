# Where does the refresh come from?

2 January 2027 · [Finite model](../half_step/README.md) · [Plan](PLAN.md) · [Questions](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-refresh.md) · [Lean checks](proof.log) · [Fresh results](validation/summary.json)

**An internal observer can sometimes identify which inputs control the refresh. Even then, the location supplying a private random bit can remain undecidable from every accessible experiment.** The distinction matters because combining two existing bits can produce a fair-looking bit without consuming a third one.

Here G denotes a *candidate* gravity input, O a memory input local to the observer, and I an independently addressable input at the interface. GO is a rule combining G and O. A private fair bit independent of these three commands is another possibility. The names have physical meaning only if the intervention routes are established separately. No gravitational dynamics, quantum law or apparatus implementing those commands is assumed or derived. All trials here are simulations.

## What the internal observer can learn

The eight-state machine has three signs x, y and z. At a read it reports z, swaps in fresh x and y, and retains z. Between reads U sends (x,y,z) to (x,¬z,y) and V sends it to (¬y,x,z). In this audit a setting is a triple of requested signs followed by a word and a binary read. Each sign arrives correctly on three of four tickets, independently of the others. The observer never sees which signs arrived. Independent preparations replace exact replay of individual hidden states.

1. **Original controls.** Every U,V word reads a single signed coordinate. With equal total counts, the laws of every finite adaptive history match if and only if the two refresh marginals agree for each command and previous visible bit. This statement allows either initial bit and assumes fresh conditional draws. For example, the tables (5,3,3,5) and (3,5,5,3) have identical marginals even though the parity rates are 6/16 and 10/16. Every cell is positive.
2. **One additional reversible gate.** Replacing y by x XOR y, then applying U, reads parity. Knowing the two marginal counts X,Y and parity count P gives twice the count of (1,1) as X + Y − P. The other cells follow from totals. This operation is an added experimental capability. It does not follow from U,V.
3. **Full crossed experiment.** For an arbitrary conditional table and a fixed visible bit, take all eight command settings on each of the three projections. If the true responses at one input are f(b), the measured ticket sums are h(b) = 3f(b) + f(¬b). Then 3h(b) − h(¬b) = 8f(b). Apply this inverse along each axis. Exact expected counts identify the entire conditional table. With noisy proportions the inverse can amplify error, especially in interactions. An uncontrolled fair input can erase a genuine dependence by averaging.
4. **Criterion.** A proposed origin label is identifiable exactly when any two worlds with the same conditional table have the same label. Flipping a command changes the full scan exactly when that input changes the true table. Dependence on G and O with invariance to I excludes descriptions using G alone or O alone. A nonzero mixed difference additionally excludes additive means. An additive mixture can depend on both. All these are properties of observable response laws.
5. **Hidden supply.** Give each location an independent fair private bit. For any rule using one such bit and the controlled inputs, reading the private bit from any one of the three locations gives exactly the same counts, even under direct setting of the controlled inputs. A deterministic implementation producing two different results at a fixed measured triple must distinguish at least two internal alternatives. The records need not say where those alternatives reside or when they were generated. A 'null' response therefore cannot establish an absence of refresh.

[Readout.lean](Readout.lean) imports the earlier reset, gates and simulator. [Crossed.lean](Crossed.lean) checks the finite inversion and the additive test. [Origin.lean](Origin.lean) connects these to the earlier attribution criterion. [Design.lean](Design.lean) certifies the selected comparisons. [Innovation.lean](Innovation.lean) proves the hidden supply equivalence and the selector counterexample. The 33 new theorems use standard Lean foundations. No limiting probabilities or perfect control assumptions enter the counting proofs.

## What urH-ASA chose

[The writer](design.py) received candidate response rules, the three command axes, two gates and all 24 reversible two-bit permutations. It saw no realized data. It searched words of length at most two and pairs of commands. Each possible mechanism affects one unknown projection, x, y or parity. A fresh independent pad hides it in the other two. A single-input response has unknown fixed polarity and visibility from 1/2 to 1. GO is XOR with unknown polarity. Include a completely unresponsive law. These restrictions allow a much smaller experiment than arbitrary table recovery.

The writer retained 115 distinct predicted probes and chose V then U for x, U for y and permutation 0132 then U for parity. Permutation 0132 exchanges binary 10 and 11. The last step exposes information invisible to the previous audit. For each readout compare two pairs of settings in G,O,I order. A global sign reversal of a row is allowed.

| Input to the chosen projection | −−− minus +−+ | −−+ minus −+− | Additional −−− minus ++− |
|---|---|---|---|
| G | Changes | Unchanged | Changes |
| O | Unchanged | Changes | Changes |
| I | Changes | Opposite direction | Unchanged |
| GO | Changes | Same direction | Unchanged |
| Fair selector of G or O | Changes | Same direction | Changes |
| No detectable response | Unchanged | Unchanged | Unchanged |

**The first two comparisons were frozen before sampling.** With a count scale of 64 their minimum separation between different labels was 16 over 288 competing row pairs. Per-setting bounded error 3 costs 6 per contrast. At error 4 a weak signal and a null can agree simultaneously at every setting. Lean verifies the two-comparison certificate for a single projection, including unknown polarity. A single comparison always loses at least one of G, O and GO against the null. The unmodified Engine.design solves each projection separately. Every candidate touches at most one projection, so the lower bounds add. Three settings allow only three distinct nonconstant binary patterns up to reversal. Four per projection are necessary for the four responses at their common weakest gain. Thus the first design uses 6 comparisons, 12 settings and 20 gate applications per single replication of the settings. This minimum is for fixed paired contrasts with the same word, independent offset cancellation and this finite menu.

Disabling I merges an I response with the null. The [two-control design](design.json) still separates G, O, GO and that unresolved group. Disabling either G or O loses the corresponding single and GO. Tying G and O loses their distinction. With only U,V there are ten unresolved label pairs at parity. These losses occur before sampling.

## A wrong explanation and a smaller falsification

The pilot [protocol](Protocol.md) specified a challenge outside the designer's original menu. A random switch chooses G or O with equal probability. Its expected counts differ from XOR by a constant on the four original settings. Differencing removes that constant. This equivalence is for the contrast means. Calibrated absolute levels or additional statistics could distinguish the systems. All 384 selectors at 1,024 trials per setting were misclassified as GO. The analyst's four held-out settings per projection rejected all 384.

Then [add the rival to the model family](Rival.md) and let [urH-ASA](rival.py) design the extension. No pairing of the old settings separates the rival. Reuse −−− and add **++−**. XOR is unchanged and the selector changes by 32 per 64. One new setting per projection suffices, giving 15 settings, 9 contrasts and 25 gate applications per replication. This is minimal given the frozen first design. A different rival family could require more. The designer optimized within supplied models and controls. It did not invent the rival, the physical labels or the apparatus.

## Tests and failures

| Test | Correct | Rejected | Wrong label |
|---|---:|---:|---:|
| Initial 12 positive classes, 128 trials per setting | 826 | 702 | 8 |
| Initial null, 128 trials per setting | 63 | 59 | 6 |
| Initial 12 positive classes, 1,024 trials per setting | 1,534 | 2 | 0 |
| Initial null, 1,024 trials per setting | 128 | 0 | 0 |
| Fresh original positives, expanded design | 1,536 | 0 | 0 |
| Fresh selectors, original design | 0 | 0 | 384 |
| Fresh selectors, expanded design | 384 | 0 | 0 |
| Fresh null, expanded design | 128 | 0 | 0 |

The small-sample result is a warning. The deterministic tolerance is **not** a confidence interval. At 128 trials the original rule made 102 positive calls on 2,048 shuffled controls. Adding the analyst challenge suppressed these calls but retained only 470 of 1,536 true positives. At 1,024 trials the two initial rejects were one xO and one yI. In fresh confirmation all 2,048 shuffled panels returned null. No empirical zero establishes a universal error rate.

**The stronger counterfeit survived.** An observer seeing a copy of G's command and drawing its own biased bit gave identical records to the field in all 384 coupled fresh tests. Every one was called field. The coupling compares implementations on the same random draws. It is a negative control, excluded from the 2,048 in-family panels. Even independent draws would give the same distribution. No choice among these settings can cure that confounding.

## Reproduction and scope

Use Lean 4.16.0, Python 3.12.16 and NumPy 2.3.5. In this directory run `nohup sh verify.sh > local.log 2>&1` with a full git history, or set ORIGINALS to the directory containing the pinned StepwiseTimeEvolutionTheory.lean. LEAN can specify the executable. The script verifies source digests, compiles dependencies with warnings fatal, checks axiom output, regenerates both designs and reruns both sets of trials. Two full reruns matched byte for byte. Initial draft failures involved a rewrite, simplification of zeros, core Lean notation and finite decision cases. The corrected files passed without placeholders.

* [First design](design.json) and [pilot results](out/summary.json) use PCG64 seeds 710231 and 710299 at both sizes. [Exact tables](out/tickets.tsv) cover 61 in-family cases and 6 selector cases. There were 3,904 corner checks. The independent [simulator](terrain.py) supplies only counts to [the evaluator](audit.py).
* [Revised design](rival.json) and [confirmation](confirm.py) use untouched seeds 710317 and 710333 at 1,024 trials per setting, 64 replicates per label per seed. The two designs are paired on the first 12 settings. The extra three settings reuse existing baseline observations. Shuffles condition on the number of ones within replicate, projection and panel, retaining balanced setting sizes.
* [Pilot files](out) and [confirmation files](validation) contain arm totals, sufficient statistics for these binary trials, and predictions. Rows share no random stream across independent panels. File suffixes index pairs of target classes. Pilot counts follow the design's arm order then reverse G and O together. Fresh counts follow the ordered settings in [the summary](validation/summary.json).

**Goal** — locate a physical source of the refresh. **Where I stopped** — selective field, memory and interface interventions and a parity readout have no demonstrated physical realization here. **Clues toward a solution** — changing a response table and tracing a random bit are separate tasks. **Likely unlock** — independent restrictions on message paths, stored randomness and access to timing. **Smallest discriminating experiment** — hold the candidate field fixed while varying the command visible to the detector, then invert those roles, using an independently audited channel. If that separation is unavailable the two implementations remain tied.
