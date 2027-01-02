# Can an observer locate the cost of making a shared map?

2 January 2027 · [Review of Gemini's simulated universe](Gemini.md) · [Nested abstraction and exact order controls](Nesting.md) · [Earlier matched operations](../matched/README.md) · [World design](PLAN.md) · [Locked test](TEST.md) · [Audit plan](AuditPlan.md)

**A remote effect can distinguish two specified worlds if independent controls bound the apparatus. With an unrestricted hidden controller no adaptive protocol can locate the charge.** The existing physics records lack the required intervention. No estimate of a cost in nature follows.

## Finite observer and minimum experiment

An observer counts completed requests against a local clock. The ordinary world transmits a change by at most one edge per tick toward this observer. In the simulation the shortest ordinary path is nine edges and the early count ends after six ticks. A second world adds a shared capacity pool. A five-bit correspondence costs 30 tokens when requested late in symbolic form. These numbers and the rival mechanisms are specified. The search receives nuisance columns, error bounds and response hypotheses, and selects signed experiments before seeing any trial outcomes.

[World.lean](World.lean) proves that identical histories outside the source and a common local update imply identical early records, including arbitrary summaries and stopping decisions. The finite history statement requires a valid pairing, e.g. from independent assignment. Conditioning on both settings and readouts can destroy this argument. Common rescaling of clock and work gives no relative slowdown for positive clock rates. With capacity K and background consumption A, a witness requesting W receives min(W, max(K−A,0)). An extra debit h reduces its count exactly when h>0, A<K, W>0 and W+A+h>K. The early shared debit is an extra law. It does not follow from finite storage, the five-bit lower bound on the map or a choice of description language.

[Minimum.lean](Minimum.lean) and the [urH-ASA search](design.py) give the following answers for complete scalar measurements. F denotes fresh versus prepaid and R denotes mapped versus direct. Hold downstream calls fixed. Include arbitrary challenges after recording the early count. Count distinct settings, with calibration and replication additional. Let e bound each measurement error, d the possible unmatched effect per hypothesis and h the positive hypothesized cost.

| Allowed background | Minimum | Separation required |
| --- | ---: | --- |
| Known zero baseline | 1 active setting | h > 2d + 2e |
| Unknown common baseline only | 2 settings | h > 2d + 4e |
| Unknown baseline and arbitrary separate effects of F and R | 4 settings | h > 2d + 8e |
| Arbitrary joint effect of F and R, or unrestricted local-only measurement | None | The rival can copy the entire response |

The four-setting estimator is y₁₁ − y₁₀ − y₀₁ + y₀₀. Any missing arm permits any interaction under the separate-effect model. The intervals touch at equality. The proofs cover integer two- and four-setting models, the one-setting case follows directly from the intervals. The [enumeration](design.json) checks all 15 nonempty menus, including boundary cases. These minima do not count adaptive one-bit deadline queries in the earlier study.

[Paired tests](simulation.json) used seeds 872013 and 872041 with 64 configurations each. The four-setting rule found 128/128 busy shared pools. It also gave the same answer for **128/128 hidden relays** with identical data. The 512 cases with ordinary propagation, common dilation, idle demand or a protected reservation gave no early contention signal. The two-setting rule works with isolated baseline. Applying it outside its assumptions to the busy pool with single-flag offsets gave 43 correct, 12 incorrect and 73 undecided. These exact successes are expected by construction. The simulations test the implementation and expose aliases.

## Why the proposed apparatus test is insufficient

Gemini's matched 2×2×2 cancellation is correct if the interacting apparatus term is identical across the two arms. [Controller.lean](Controller.lean) gives a counterexample to inferring that match from the [proposed verdict](https://github.com/jutaipal/self-abstracting-networks/blob/3cc2a306a9182c69523a5eb11efb5e6e822738cd/benchmarks/oblique_discovery/run_decisive_experimental_blueprints.py#L96-L107). A shared controller takes a costly instruction path only for many addresses under high load in the real arm. Its latency and energy increase together. The controller stays in place during instrument swaps and separation changes. The folded sham disables this path. Both additive differences and positive cross-product defects are nonzero at any distance. The sham vanishes exactly. Reassigning the debit from a law to that controller preserves every adaptive transcript.

[Noisy stress test](controls.json) with 100 blocks per setting, shared readout noise, two positions and two swap states. With seed 872041 all active two-sided t probabilities were below 7 × 10⁻³⁰ and every sham probability exceeded 0.57, despite zero universal cost. With seed 872013 every active test also passed but the smallest sham probability was 0.0969, just short of the proposed 0.10 requirement. The two observables are dependent. A significance criterion alone cannot impose a bound on an unmeasured mechanism.

## Archived physical records

The [predefined fallback](TEST.md) compares a local detection rate between the two remote settings, at fixed local setting in both directions. All non-detections count. Use two-sided Fisher tests conditional on margins and Holm correction over 16 contrasts. [Raw contrasts](marginal.json) include each denominator and rate. These diagnostics assume exchangeability within the relevant groups. They are distinct from a Bell inequality test.

| Run | Eligible trials or triggers | Smallest unadjusted p |
| --- | ---: | ---: |
| Delft 2015 | 245 | 0.4811 |
| Vienna 6 | 3,843,698,536 | 0.0611 |
| Vienna 7 | 3,502,784,150 | 0.1506 |
| Vienna 8 | 9,994,696,192 | 0.2257 |

The minimum adjusted p was 0.9772. In Delft the four block randomizations gave unadjusted p ≥ 0.45075. The synthetic balanced and perfect-signal controls behave as expected. There was no fresh versus prepaid map, matched routing challenge, independent work counter or calibrated bound on joint leakage in these data. The null result does not constrain a price per bit. Timing and assignment guarantees rely on the experiments' published designs. We did not independently certify the laboratories.

* [Hensen et al.](https://doi.org/10.1038/nature15759) and [open data mirror](https://github.com/berkay-yueksel-sayim/generic-chsh-fibonacci-braiding-landscape/blob/025347c0d9a6f438ea0a18385fa42aaef90119cc/hensen_data/bell_open_data.txt). Of 4,746 raw rows, 361 pass the opposing-channel time windows and 245 also pass the validity and excitation rules. [marginal.py](marginal.py) checks the source digest, temporal order, 196 CHSH wins and [published counts](https://doi.org/10.3390/appliedmath3020023). [Trial data](delft.csv) retain only settings and detections. The 19,999 randomizations per contrast preserve counts in consecutive 20-trial blocks within local setting, via hypergeometric draws, seed 872101.
* [Giustina et al.](https://arxiv.org/abs/1511.03189), all three runs from [Table X](https://arxiv.org/pdf/1808.06863#page=13) in [vienna.csv](vienna.csv). Rows follow the published setting order, dd, d0, 0d, 00. Totals are asserted. No chronology in those tables. Fisher probabilities use a normalized hypergeometric recurrence to avoid overflow. See the audit plan for exclusions.

**Goal** — identify a physical cost of learning a correspondence.
**Where I stopped** — neither the archived records nor the generated worlds uniquely locate it.
**Clues** — a cross-lab response before the fastest allowed signal would violate the stated local null under valid isolation and randomization.
**Likely unlock** — physically separate controllers and clocks, bound the unmatched response independently, and derive an effect size and sign from a specified microscopic law.
**Smallest discriminating experiment** — under additive offsets use all four settings, randomized after isolation, with a saturated remote witness and an independent reference. Keep missed deadlines, verify map demand and count all earlier prepayment. Without those guarantees no finite minimum is justified.

## Reproduction

From this directory run `nohup sh verify.sh > /tmp/substrate.log 2>&1`. It uses temporary output and reads the archived observations. The [verification record](verification.log) includes the optional AME path described in [Sources](Sources.md). Two runs before the nesting extension agreed byte for byte. The final replay checked all 23 new declarations, including four in Controller and five in Nesting. The [prior study](../matched/verify.sh) also replayed its 27 checks and saved one-bit results. See [Sources](Sources.md) for the four domain fits, source hashes and replay limitations.
