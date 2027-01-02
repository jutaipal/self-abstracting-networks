# What a shared-address experiment can tell an internal observer

2 January 2027 · [Question](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-sharing.md) · [Plan](PLAN.md) · [Fixed tests](Lock.md) · [Exploratory scale check](Scale.md) · [Verification](verification.log)

**Partner identity matters in the measured device. A universal cost of maintaining identities remains unestablished.** In a four-qubit experiment, changing one partner changed the measured error with the same number of qubits active. A separate experiment on this computer showed how an ordinary workload can produce a large apparent interaction between identity count and parallel execution. On identical schedules even its sign sometimes reversed. The two experiments measure different systems and quantities.

## The distinction an experiment can make

Take A = few or many addresses, P = serial or parallel requests, R = folded reference route or full route. Let y be a reported cost, with time, error and energy treated as separate measurements. At each route compute the additional effect of parallelism for many addresses compared with few. Subtract the reference route's answer from the full route's answer.

$$
D = y_{111}-y_{110}-y_{101}+y_{100}-y_{011}+y_{010}+y_{001}-y_{000}.
$$

This tests for a change in a specific response to the three choices. A rival can set an arbitrary intercept, all three main effects and all three pair effects. [Interface.lean](Interface.lean) proves the following for finite integer readings.

* D isolates the remaining coefficient. Conversely any table with the specified D has an exact decomposition in this family. Omitting even one setting allows **any** coefficient to complete the remaining observations, even with perfect measurements. Thus this test needs eight distinct settings including the reference. This is a minimum for the specified nuisance family. It gives no universal number of trials.
* If each measurement can be off by any integer in ±r and the remaining apparatus contribution to D by ±d, a proposal h is compatible precisely when |D − h| ≤ 8r + d. The null and h are guaranteed distinguishable exactly when |h| > 16r + 2d. Equality allows a common table. The assumptions are closed bounds and unrestricted integer nuisance effects. A fit error or a sample standard deviation does not establish such a bound.
* An unrestricted apparatus contribution to D can reproduce the entire signature. If routing independently reverses that term while preserving the target, adding the two readings cancels the reversing term. An artifact preserved under the swap survives. A route swap by itself cannot establish the sign assumption.

[urH-ASA search](design.py) used the unmodified ExperimentalUrHASA writer and designer. We specified the factor menu, allowable nuisance terms and signed readings. It enumerated the signed subsets without a supplied contrast and found costs of 2, 4 and 8 for one, two and three factors. An independent integer inverse of the Boolean monomial matrix gives a collision witness for every possible missing cell. At r = 1 and d = 3 the procedure rejected the boundary h = 22 as ambiguous and separated ±30 with margin 8. The full calculation needs up to 111,537 calls including candidate expansions. The pilot hit the writer's 100,000 default. The rerun sets its existing budget to the exhaustive bound and leaves the search space unchanged.

[Simulations](results/design.json) covered 256 replicates per row per seed. All 1,536 in-model calls were correct for 0 and ±30, including 512 nulls. Supplying a hidden +30 apparatus interaction instead of the signal caused **512/512 false attributions** by the restricted decoder. The designer abstained when explicitly given the unrestricted apparatus term. Full readings are in [852013](results/sim_852013.csv) and [852041](results/sim_852041.csv). The simulations check a specified model. No measured device is assumed to satisfy those error limits.

## Real spin-qubit data

W. I. L. Lawrie, [Spin Qubits in Silicon and Germanium](https://doi.org/10.4233/uuid:97c4ea24-9672-4e0b-b7a5-e3a48258c871), TU Delft, 2022. [Table 10.5, printed page 182](https://pure.tudelft.nl/ws/portalfiles/portal/121753588/Spin_Qubits_in_Silicon_and_Germanium.pdf#page=203) reports fitted infidelities and fit errors at a common 96 ns setting. Chapter 10 describes the same Clifford sequence delivered to the selected qubits. This is a reanalysis of published estimates. [Source check](source.py) verifies the PDF hash and all 18 value/error pairs including the two duplicated combined outcomes. [Input](table105.csv) stores 16 distinct entries in parts per million. We excluded combined readouts and four-copy measurements from individual-target comparisons. The complete comparable set consists of two target-by-partner rectangles on different readout systems.

| Target | First partner, error (%) | Second partner, error (%) | Second minus first (percentage points) | 2× error half-width |
|---|---|---|---:|---:|
| Q1 | Q3, 0.0301 | Q4, 0.2676 | +0.2375 | 0.1227 |
| Q2 | Q3, 0.3445 | Q4, 0.7324 | +0.3879 | 0.1365 |
| Q3 | Q1, 0.0249 | Q2, 0.3791 | +0.3542 | 0.0645 |
| Q4 | Q1, 0.3087 | Q2, 0.4692 | +0.1605 | 0.3337 |

We propagated rectangular envelopes of one, two and four times each quoted fitting error, plus half a last printed unit per input. Three of four fixed-target differences exclude zero at 2×, two at 4×. The two additive rectangle contrasts are +0.1504 and −0.1937 percentage points with 2× half-widths 0.2592 and 0.3982. Both allow a simple target term plus a partner term at that resolution. Their four leave-one-out predictions each share the same absolute discrepancy within a rectangle, so these are two contrasts in total. [All sensitivity calculations](results/spin.json).

An exploratory alternative gives each target a baseline times a partner multiplier. Exact diagonal product intervals exclude this model for both rectangles at 2× and allow it at 4×. [Product check](results/scale.json). This comparison depends on the chosen scale. The bounds are sensitivity checks on fitting errors, without raw-trial covariances, randomized reassignment or a claim of simultaneous statistical coverage.

The number of concurrently driven qubits is two in every comparison. A partner substitution can change frequency, geometry, channel, drive tuning and coupling. The observed change is enough to question an identity-blind count-only model for this readout. It cannot isolate the informational cost of maintaining a name, the number of distinct addresses across time or a fundamental mechanism. The serial and folded controls are absent.

## Ordinary apparatus as a falsification test

The [C benchmark](timing.c) measures wall time on the available host using OpenMP and an aggregate monotonic timer. Each run performs 4,194,304 lookups. A random permutation of 2²⁰ labels is traversed four times. Retain either six or twenty label bits. Two workers share the work or a single designated worker does it while the other waits. The full route indexes the whole table and the folded route uses only six bits. Payloads depend only on those six bits. Lookups, returned payloads and the representation width are matched. The separate label checksum intentionally changes with A and is invariant to P and R. The permutation stream and table are initialized before measurement. All modes include the same team setup.

We also reversed which allocation served each route, and added a sham in which both fold. These manipulations control for particular allocation and execution effects. They do not force apparatus artifacts to reverse. Each randomized block has 32 conditions. Within each block, average D over both assignments then subtract its sham counterpart. A negative result means that parallelism saved more absolute time when more physical addresses were accessed. No energy meter was available. Every count and payload checksum agreed. Timing is a measurement of this program in a shared execution environment.

| Schedule | First run, median adjusted D (ms) | Negative blocks / 20 | First run, median adjusted log contrast | Same schedule again, D (ms) |
|---|---:|---:|---:|---:|
| 852013 | −5.969 | 20 | +0.140 | −2.994 |
| 852041 | −5.097 | 19 | −0.173 | +7.195 |
| 852103 | −6.466 | 20 | +0.064 | −5.147 |
| 852149 | +8.539 | 9 | +0.364 | −7.166 |

[Initial runs](results/timing.json) · [Fresh schedules](results/new_timing.json) · [Identical requests replayed](results/repeat/summary.json) · [Raw first runs](observed) · [Raw repeats](replayed)

The first two exact sign references under independent fair signs would be 0.00000191 and 0.0000401. Blocks share the host, so these are conditional reference values only. The five-block medians in the last initial execution were +11.55, +10.46, −5.38 and −6.51 ms. In the repeated measurements the sign changed for two whole schedules. The data do not identify the source of timing variation. No slow rows were removed.

## A scale trap and predictive check

[Scale.lean](Scale.lean) proves that an affine scheduling rule with a constant multiplier g on every workload produces D equal to (g−1) times the baseline address-by-route contrast. An explicit four-workload example with identical twofold speedup produces D = −6 while the two diagonal products balance exactly. No sign of a new channel is needed. The product check avoids division by zero. Logarithms are used only for measured positive times.

We froze the median change and ratio of parallel to serial times on the initial two schedules, excluding every wide physical access. Using [these constants](results/frozen.json) and each **new** wide serial measurement, predict its parallel partner. No fitting on either fresh schedule.

| Held-out schedule | Additive MAE (ms) | Proportional MAE (ms) | Half-time MAE (ms) | Within 1 ms out of 40, same order |
|---|---:|---:|---:|---|
| 852103 | 7.09 | 1.90 | 1.83 | 0, 17, 17 |
| 852149 | 9.39 | 10.87 | 11.15 | 0, 6, 11 |

The calibrated ratio beat the additive prediction on 19/20 and 8/20 paired blocks. It beat half-time on 5/20 and 13/20. All three predictors are fragile. The scale counterexample is exact, but a stable proportional rule alone does not predict these observations reliably. [All held-out estimates](results/scale.json).

## What to measure next

**Goal** — separate a cost of updating shared labels from ordinary workload-dependent delays.

**Where I stopped** — real qubit measurements lack the address-by-schedule crossing. The computer control demonstrates a confound and also shows time variation.

**Clues toward a solution** — address substitutions alter some measured errors even at the same simultaneous count. Common speedup can generate a large interaction in milliseconds. Do not attribute a difference between workloads without matched calibration.

**Likely unlock** — keep the physical operations fixed and change only whether a receiver must learn a new correspondence. Equip it with two independent control paths and two reference loads. The Lean calibration result uses those anchors to eliminate common affine changes without division. The anchors must differ, and the scheduling law must apply to the references as well as the test.

**Smallest discriminating experiment under the additive assumptions** — run the eight settings above. For a proposed physical test, preload a dictionary or deliver a fresh random permutation, then use both to produce exactly the same target pulse train. Balance packet lengths with dummy bits, vary serial versus simultaneous scheduling, and include a route that is already given the decoded commands. Alternate which physical controller implements each route. Charge setup and execution separately and together. A stored mapping is side information, even if its transfer is outside the pulse window. Measure time against independent references, deadline misses and receiver errors. Compare with the same operations on a dummy load and calibrate at two bracketing workloads. Replication per setting depends on variability. The eight-setting proof does not cover this larger calibration campaign.

If only controller timing follows the mapping, that locates an implementation cost. If verified identical physical drives still yield different receiver records, investigate unobserved control paths and common causes first. Under a complete physical input and an identical receiver state, a mere change of names has no causal route to the receiver. A graph and a continuous model that implement the same accessible responses remain indistinguishable.

## Replay

Use Lean 4.16.0, GCC 14 with OpenMP, Python 3.12 and NumPy 2.3.5. From this directory run `nohup sh verify.sh > /tmp/sharing.log 2>&1` for the deterministic audit. Supply an absolute LEAN executable if needed. Add `--live` to remeasure and compare the 2,560 assignments and checksums. To retain new samples set REPLAY_OUT to an unused absolute directory. The archived repeat remains separate. To verify the input PDF use `nohup python3 source.py /absolute/path/to/thesis.pdf` with pdftotext or omit the path for the original download. The table check ignores the adjacent plot's axis label.

Two clean audits matched [the verification log](verification.log). [Interface proof audit](proof.log) · [Scale proof audit](scale.log). Draft fixes included an explicit equality type, expanding the signed errors before arithmetic, and proving the common offset cancellation directly. Lean covers the mathematical statements. Simulations, the search program and the data are tested outside the proof kernel.
