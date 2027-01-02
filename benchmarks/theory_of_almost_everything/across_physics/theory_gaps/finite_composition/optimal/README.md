# What can the shortest composition force?

2 January 2027 · [Plan](PLAN.md) · [Questions](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-optimal-composition.md) · [Earlier interface proof](../README.md) · [Verification log](proof.log)

**No one of the four phenomena is universally necessary.** A responsive, finite controller with none of the four signatures is an optimal composition for every allowed error at budget 8 or more. For its own partial data it is even the **unique optimal response table** below eight errors in the NAND code. This rules out a universal implication from optimality. The stronger positive finding is conditional. On another record a particular code forces all four signatures at once, with an exact boundary in budget and error. Changing the language reverses the conclusion.

These are theorems about selection among descriptions and counterexamples to a universal claim. Turning that selection rule into a law generating physical dynamics would require specifying what is being described, the allowed programs, their prices and which constraints the world must satisfy. The simulations contain no physical measurements.

## The general criterion

Fix a task, decoder, compute budget B and error e. Retain programs with work ≤ B and loss ≤ e. Allow all ties. A property P is necessary exactly when **some feasible program is strictly shorter than every feasible program lacking P**. This includes the case in which observation and budget have already eliminated all the counterexamples. An empty feasible class gives no conclusion. With counterexamples present, the lead must exceed d bits for the conclusion to survive every per-program padding tax between zero and d. A feasible opposite explanation at equal price destroys necessity.

[Criterion.lean](Criterion.lean) proves attainment, the equivalence, the exact padding bound, conjunction and a substitution theorem. If every model claiming a cause can be replaced by one without that cause at no higher loss, work or price, no B or e forces that cause. A change in primitive vocabulary or execution cost can go beyond the padding hypothesis. Neither a universal coding convention nor a probability distribution over physical worlds is assumed.

## A finite pair of indistinguishable worlds

Four instruments each call a two-input Boolean controller. The output selects a cut at 2 or 14 on a 16-ticket scale. Comparing discrete ticket indices to the cut yields the counts. The four controllers are independent choices, with a storage discount for reuse. Observe settings 00, 01 and 10 for each and withhold 11. In the example below the first three cuts are all 14. The two candidate rules disagree **only** at 11. Both are deterministic. A single rule is reused in all four instruments in each of these examples.

| Instrument | Three observed counts | Last count if cut stays at 14 | Last count if cut falls to 2 | Test |
|---|---|---:|---:|---|
| S, two shutters | 14, 15, 15 | 16 | 4 | Closed + both differs from left + right |
| T, two levels of a lock control | 2, 2, 2 | 2 | 14 | More transmission on launch than sham at either level |
| R, two public inputs and two hidden preparations | 14, 14, 14 | 14 | 2 | Next bit at threshold 8 depends on the hidden input |
| E, agreements of two binary outputs | 14, 14, 14 | 14 | 2 | A common local response list fails an agreement inequality |

S has two extra disjoint tickets, one per shutter. T measures the complement of retention. For R the diagnostic can vary a preparation which the coarse observer cannot read. For E each joint table has balanced margins and four strictly positive entries. A common list of local responses can satisfy at most three of any four preferred agreement signs with odd parity. The varying rule has 56 preferred results against the local limit 48, with 16 trials per setting. An even table admits local signs matching all four preferences. A shared simultaneous flip balances the margins and flipping one side on two of 16 trials supplies the opposite events. [Readout.lean](Readout.lean) checks the local bound, the even case, and that odd parity implies a shutter cross term **when the exact same controller is reused**. This implication disappears when the two controllers can differ.

These tests distinguish four **operational signatures**. Shutter nonadditivity can arise in a detector. Launch-dependent losses can bypass a lock. A hidden input can make deterministic updates look unpredictable. Communication of a setting implements the joint counts here. The last signature excludes the specified common local ensemble under its assumptions. No quantum state or entanglement is inferred. The [product correction](../README.md) still applies. A superposition principle, a tunnelling probability law and a stochastic collapse law are absent from the premises.

### Holding observations and resources fixed

At B = 32 and e = 0, **every** one of the 16 completions of these observations is affordable in every tested code. All 16 combinations of signatures are therefore feasible. The differences below arise only in compression.

| Code | Shortest bits | Signatures in all shortest descriptions |
|---|---:|---|
| NAND trees | 13 | All present |
| NOR trees | 25 | All absent |
| Literal tables | 12 | All present or all absent, tied |
| Best of the three, paid selector | 12 | Same tie |
| Best of the three, no sharing or reference tags | 18 | All 16 combinations tie |

Under NAND the one-gate rule drops at 11 and the constant needs two gates. Under NOR the corresponding minima are six and five. **Sharing alone can select a dependence between effects even while leaving each one unresolved.** Here literal coding with reuse excludes all 14 mixed outcomes from the optimum. The observations exclude none. An interpreter that treats the four channels as having different native codes can change the answer again.

[Optimal.lean](Optimal.lean) and [Boundary.lean](Boundary.lean) prove that, for this record under shared NAND, all four signatures are forced **if and only if B ≥ 12 and e < 4**. At B = 12, e = 0 only one completion fits the execution budget. At B = 32 the same prediction comes solely from price. At e = 4 the negated first input ties the one-gate rule and has no signature. The shared NOR reversal holds for B ≥ 28 at e = 0. The shared literal tie holds for B ≥ 12 at e = 0. [Budget and tolerance sweep](out/boundary.tsv) includes all 1,625 combinations of five conventions, budgets 8 through 32 and errors 0 through 12.

For the counterexample record, set all controllers to return the first input. The cut changes between the public control levels, each shutter has a path, the lock has no excess, the next bit is a function of the public input and the joint signs have a local explanation. The 10-bit composition attains the lower bound and still spends eight interface operations. Choosing a responsive shortest rule is possible even if no data must be fitted. None of these constructions requires an empty apparatus or an infinite barrier.

## What was searched and paid for

* [urH-ASA](../../../../../../san/hasa/urhasa/writer.py) synthesized all 16 complete two-input functions from NAND, then NOR, using 95 candidate applications per forward search, cap 5,000, at most 12 gates. Each leaf costs two bits and an internal binary gate one bit. A tree with g gates costs 2 + 3g bits. [Gates.lean](Gates.lean) proves the lower bounds inductively for arbitrary tree sizes. [Generated witnesses](Witness.lean) certify every attained bound. No gate sharing inside trees. The literal alternative uses four bits and a single lookup.
* A two-bit language ID and three two-bit reference-or-fresh tags cost eight bits with sharing. Each distinct body is then paid once. Without sharing, there is only the two-bit ID plus all four bodies. The pooled model chooses one language for the entire packet. The interface, interpreter suite and known measurement schedule are common side information. This is constrained lossy MDL. There is no lossless residual stream. e is total mismatches among twelve observed cells, each worth 12 absolute count errors at unit scale. B is execution work for one query at each of the four instruments, each paying two interface steps plus gates or lookup. References do not save execution. Search effort is separate. Neither proxy is a physical energy measurement.
* [Solver](solver.py) collapses translations of the same response table after the work cutoff, keeping the minimum cost. [Packet replay](check_code.py) verified all 393,216 packets. A mathematically zero gate cost means a direct wire. A zero loss means exact matches. A zero contrast can be cancellation of positive counts. All populations are finite. Replicating entire counts by 2, 5, 17 and 31 preserved the decisions. In the odd case at scale s, k adverse count changes per setting leave a strict violation exactly for k < 2s. Equality is inconclusive. Granularity, the cut levels and the independent hidden bits are design choices.
* [Training split and finite evaluator](terrain.py) use integer tickets and enumerate all local responses separately from the solver's parity formula. The [scorer](audit.py) checks identical training records across each group of 16 completions. The solver sees a universe of candidate tables, never which hidden answer was realized. No parameters are tuned on test answers. This is an exhaustive audit of a supplied model family. Repeated scales are checks of invariance, not independent observations.

## Predictions against the withheld settings

There are 4,096 distinct records and 65,536 completed worlds. The main audit fixes B = 32, e = 0. For each record a property is resolved if every remaining world agrees on it. There are 262,144 property decisions counting every world once.

| Rule | Decisions made | Decided by length alone | Wrong decisions |
|---|---:|---:|---:|
| Feasibility only | 90,112 | 0 | 0 |
| NAND or NOR separately | 262,144 each | 172,032 each | 86,016 each |
| Literal tables | 90,112 | 0 | 0 |
| Pooled | 107,616 | 17,504 | 8,752 |
| Pooled without sharing | 113,088 | 22,976 | 11,488 |
| urH-ASA after extra measurements | 262,144 | 0 | 0 |

NAND and NOR each predicted the entire combination correctly on 12,480/65,536 worlds. They disagreed on S, T, R and E in 1,024, 512, 1,024 and 1,536 records respectively. For each genuinely ambiguous property, changing the withheld bit flips the label while preserving the data. Any one prediction therefore gets exactly **half** right under equal enumeration. This is a property of the sampling frame. A physical distribution that favors particular laws need not weight the pair equally. The seeded check drew one completion per record. NAND got 5,346/10,752 ambiguous decisions right. Among 999 within-record shifts of whole answer vectors, mean 5,374.85, upper-tail p = 0.713. [Raw null](out/null.txt)

At tight budgets, infeasibility is common. For example at B = 12 and e = 0 NAND has no model for 3,119 of the 4,096 records. Of the 2,369 true worlds affordable in that language it still makes 1,206 individual property errors. Allowing one observed error at B = 32 leaves pooled coding with 30,800 incorrect decisions. An optimum can sacrifice a known reading. [All scores](out/scores.tsv) · [Per-test errors](out/effects.tsv) · [Summary](out/results.json)

### Extra measurements

The [unchanged experiment engine](../../../../../../san/hasa/urhasa/experiment.py) composed probe words choosing an instrument and two settings. At B = 32 and e = 0 it used the entire feasible set, including longer explanations. It proposed 11 for S, T, R and E on 3,072, 1,536, 2,048 and 4,096 records respectively. Between one and four readings were needed, mean **2.625**. Every joint prediction was correct after those measurements, including with adverse errors of ±5 counts on each new reading. At ±6 the closed intervals touch. All 65,536 judgments concern signatures only.

[Missing.lean](Missing.lean) proves the exact list of ambiguous prefixes, the paired result, and necessity and sufficiency of querying each sensitive coordinate. Omitting any one lets its hidden response flip without changing the transcript. This also bounds adaptive decisions with the same single-coordinate probes. An instrument capable of reporting a joint function of multiple missing cells has a different lower bound. The engine selected measurements given the controller family and readouts. It did not invent the four target concepts or infer a physical language.

## Reproduce and inspect

Use Lean 4.16.0 with Std, Python 3.12.16 and NumPy 2.3.5. From this directory run `nohup sh verify.sh > replay.log 2>&1`, then `cmp replay.log proof.log`. The script checks pinned dependencies, compiles with warnings fatal, prints all 42 theorem dependencies, regenerates the urH-ASA catalogue and compares every numeric output. The audit was rerun after simplifying the empty-list case, qualifying the task type and specifying the flipped index's inequality explicitly. There are no admitted proof steps or added axioms. Lean certifies the stated mathematics. The numerical audit and Python decoder are reproducible tests.

Run `nohup python3 read_results.py 4095 > record.log 2>&1` for the example above. [Reader](read_results.py) decompresses the ordered raw arrays. Record key bits 3j through 3j+2 denote controller j's observed 00,01,10 bits, least significant first in S,T,R,E order. Labels are bit masks with weights 1,2,4,8. Record columns in scoreboard order hold number feasible, number optimal, minimum length (−1 if empty) and the two sets of joint labels as bitsets. Plans use 4j+3 or −1 for unused. Summary counts of empty, multiple and complete cases are per record. Other decision counts include all completions unless restricted to affordable or shared truth.

[Plan commit](https://github.com/jutaipal/self-abstracting-networks/commit/45c273402d61c58881a3d3e3154ef88ad9ce9f4d) · [Frozen search](https://github.com/jutaipal/self-abstracting-networks/commit/4c1cefbefcba84ac5d9b6c70df60391e028e462e)

## Remaining physical question

* **Goal** — predict an unmeasured signature from independently established restrictions on dynamics.
* **Where I stopped** — data at the three settings leave opposite finite completions. Their relative physical prevalence is unknown.
* **Clues toward a solution** — shared coding favors linked effects, even when it cannot choose their sign.
* **Likely unlock** — externally validated costs, preparation access, locality and constraints on the detector could remove competing completions before scoring.
* **Smallest discriminating experiment** — on the all-high record measure one 11 response to separate the two uniform rules. Use all four if independent controllers remain admissible. Separating their physical causes further requires independent controls on detector nonlinearity, lock leakage, hidden preparation and communication.
