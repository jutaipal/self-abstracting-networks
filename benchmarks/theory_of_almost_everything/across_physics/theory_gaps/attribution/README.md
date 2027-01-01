# Can an internal observer locate the source of variation?

[Follow-up on learning the boundary](discovery/README.md) removes control identities and known replay rates. It tests recovery of the last separate groups under imperfect capture.

1 January 2027 · [First principles](../README.md) · [Preregistered simulation plan](PLAN.md) · [Design frozen before testing](https://github.com/jutaipal/self-abstracting-networks/commit/4425e4dff6d748ff60726f2f062fc97da0d1ca67) · [Proof audit](proof.log) · [Prompts](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-observer-attribution.md)

**An observer can locate a source only relative to an independently established boundary.** Imagine running the same two component outputs through a composition again. If the result changes, those two outputs alone did not determine the answer. If the observer merely repeats the inputs to the components, a component could generate fresh variation after that point. Every observable outcome could then be identical to variation added by the composer.

This is a first-principles result with a simulated test. It assumes neither a physical theory nor a specific origin for randomness. “Fresh” means varying across these repeats. An inaccessible deterministic state can play that role.

## The exact condition

[Attribution.lean](Attribution.lean) starts with arbitrary worlds, labels and records.

* A perfect decoder exists exactly when every possible shared record has the same label in every world that permits it. This includes observations acquired by a specified adaptive policy.
* When the available information is the **exact probability law**, each pair of differently labelled worlds must differ in law on at least one permitted experiment. This includes nuisance parameters. A probability law and a single sample from it are different records.
* With independent interval allowances on a common grid the necessary and sufficient batch condition is a gap **strictly greater than twice the error radius** on some selected coordinate for each cross-label pair. At equality a common answer is possible. For correlated constraints use the record criterion directly.

[Boundary.lean](Boundary.lean) gives a universal counterexample. For arbitrary f(a,b,c), the seed c can be joined to a, joined to b or supplied at the combination. When c arrives after the last accessible component checkpoint, these realizations agree pointwise for every a,b,c. Even seeing the full input-to-output function cannot identify the location. No choice of downstream readout repairs that ambiguity.

Within this three-placement family, suppose both nominal inputs can be repeated and the **completed output** of either component can separately be copied into a second execution. Each copy reuses any draw already inside its component. Other draws are fresh. The theorem `location_iff` proves that the two tests identify location exactly when some accessible a,b admit two draws c,d with different outputs. This criterion concerns the support of possible answers. To observe it by sampling, the witnesses must actually occur with positive probability.

## What to measure

Store an opaque value for reuse. The observer reads only whether two final answers disagree. Each setting starts a new independent preparation. A repeated coordinate must include its whole relevant state. Refresh all other coordinates independently. The fourth setting sends one already completed composition through the readout twice.

| Operational explanation | Repeat A | Repeat B | Repeat both | Read one completed result twice |
|---|---|---|---|---|
| Constant | Same | Same | Same | Same |
| A alone sufficient, nonconstant | Same | Varies | Same | Same |
| B alone sufficient, nonconstant | Varies | Same | Same | Same |
| Deterministic joint dependence | Varies | Varies | Same | Same |
| Fresh variation given both | Varies | Varies | Varies | Same |
| Independent fair detector | Varies | Varies | Varies | Varies |

“Varies” means disagreement is possible. The table is idealized before small read errors. It allows fresh variation to coexist with dependence on either input. Joint dependence does not require a nonlinear interaction. In the unrestricted case fresh residuals can include an unobserved environment, a drifting apparatus or an omitted part of a component.

### Why four distinct settings?

[Minimal.lean](Minimal.lean) enumerates the full two-bit measurement distributions for six examples on 64 equally weighted assignments per setting. The candidates are a constant, A, B, A XOR B, a fresh bit, and a fresh detector bit. Besides the four controls the menu contains passive independent pairs. Removing a setting gives two indistinguishable complete laws on every remaining test.

| Omitted setting | Indistinguishable pair |
|---|---|
| Repeat A | A and XOR |
| Repeat B | B and XOR |
| Repeat both | XOR and fresh |
| Read the completed result twice | Fresh and detector |

The same four settings separate all six. This proves minimality as a **menu of available paired tests**. It makes no claim about other apparatus, joint measurements, or the optimal expected number of settings under adaptive stopping. Every finite list admits an all-zero sample with positive probability under every example. No finite sample guarantees success.

## Experiment design and independent tests

[Design](design.py) presented the existing [urH-ASA writer](../../../../../san/hasa/urhasa/experiment.py) with pin, turn and tap operations, one disagreement sensor, the candidate response bounds and the distinctions to preserve. It enumerated operation sequences up to length three, merged identical forecasts and optimized count, then worst separation. [BatchUrHASA](../../../../../san/hasa/urhasa/batch.py) retains the existing one/two-reading search and adds bounded enumeration for larger subsets. The operator meanings, control access, response classes and error model were supplied. The writer selected the settings. It did not invent the apparatus or infer the physical boundary from passive records.

The [frozen plans](plans.json) covered all 256 binary truth tables on three inputs plus one detector model. The planner saw no test observations. Two probes sufficed for A, B and fresh. Adding joint dependence and constants required three. The detector alternative required four. Removing any operation, limiting depth to two, restricting the full menu to three settings, or letting error intervals touch yielded no certificate. An independent exhaustive search agreed on minimum counts and margins. [Checks](check.py) additionally compared 128 random interval problems with exhaustive search and tested the tie and search limits.

The [simulator](simulate.py) draws independent uniform four-level inputs A, B and C. Control responses are binomial counts of mismatches, with the conditional probabilities computed from the full map, independently of the planner's support enumeration. A second implementation checked the probabilities against all 4,096 ordered pairs for each trial. Restricting a binary output to a group of m equally likely refreshed settings, a nonconstant group has disagreement at least 2(m−1)/m². Even one varying group among 16 groups of four therefore contributes 3/128 overall. The analogous minima with fewer coordinates fixed are larger. Independent read flips of probability p ≤ 1/512 raise a zero disagreement to at most 1/256. They move a positive disagreement toward 1/2. Thus the certified gap is 5/256 and the rate radius used was 1/128. These are conditional sensor bounds. The chosen sample count does not make the rate bound deterministic.

### What happened

[Counts and test maps](trials.csv) · [Class breakdown](summary.json) · [Placement counts](placement.csv) · [Placement summary](placement.json)

Eight seeded blocks with 12 trials per class per block produced 576 records and 163 distinct binary tables on four-level inputs. Repeated functions have new measurements. This is a transfer across alphabet size and nuisance draws inside the specified model, with only six qualitative patterns. It is not 576 independent mechanisms. Rows below reuse the same paired records where applicable.

| Procedure | Correct unique | Wrong unique | Ambiguous | No match |
|---|---:|---:|---:|---:|
| Selected four, 65,536 pairs each | 576 | 0 | 0 | 0 |
| Random four of five | 403 | 0 | 173 | 0 |
| Passive only | 96 | 0 | 480 | 0 |
| Without repeat readout | 384 | 0 | 192 | 0 |
| First 32 pairs, same tolerances | 300 | 40 | 0 | 236 |
| Within-block permutation | 109 | 467 | 0 | 0 |
| Replay silently disabled | 288 | 288 | 0 | 0 |

Maximum absolute error of any selected rate was 0.006487 rounded up, below 1/128. The 32-pair condition used the original narrow tolerance as a stress test. A rejection means no candidate matched that tolerance. The permutation moves all responses for one system together. The six balanced classes give 96 correct in expectation under random reassignment. No p-value is inferred from one shuffle.

**The most consequential failure was a convincing false assignment.** Without replay every A-only, B-only and joint case looked fresh. Likewise, placing a fresh draw inside A after its checkpoint preserves all the answers of 32 pure fresh records. Relabelling them does not create independent evidence. A valid test would need to check the entire replay path against independent controls.

[Follow-up](boundary.py) after observing this limitation reused the 96 fresh maps and placed the variable at each of three sites. Nominal copies yielded no design. With a component-output copy action, the original two-reading urH-ASA planner selected copy A and copy B. At 65,536 fresh pairs per setting all 288 placements were identified. The detector model here is limited to calibrated small read errors. This is a paired check of the extra intervention, separate from the frozen six-way test.

## Scope and reproduction

**Goal** — distinguish the physical source when replays are imperfect. **Where the argument stops** — arbitrary unobserved changes after the last checkpoint are exactly relocatable. **Clue** — a second readout alone cannot locate a change upstream of it. **Likely requirement** — an independently validated bound on variation between the checkpoint and the actual interface. **Smallest discriminating experiment** — copy each completed component output separately on identical nominal preparations, and include a duplicate final read to measure detector variation. With no such controls, report the unresolved class.

Run from this directory with Lean 4.16.0, Python 3.12 and NumPy 2.3.5. The audit includes 19 theorems, warnings fatal, no placeholders and only standard Lean foundations. Numerical search and sampling are verified separately from Lean.

```sh
export PYTHONPATH="$(cd ../../../../.. && pwd)"
nohup sh verify.sh > proof-replay.log 2>&1
cmp proof.log proof-replay.log
nohup python design.py > design.log 2>&1
nohup python simulate.py > simulation.log 2>&1
nohup python boundary.py > boundary.log 2>&1
nohup python check.py > checks.log 2>&1
sha256sum -c SHA256SUMS
```

Seeds 28001–28008 for the simulation, 28119 for independent planner checks and 29001 for the extra placement test. Trial bit strings use NumPy packbits in row-major A,B,C order. All arrays of rates and counts use the probe order in [the summary](summary.json). Only the four selected coordinates enter the main decision.
