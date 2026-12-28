# What can be learned without a supplied operation library?

[Mathematical argument](DERIVATION.md) · [Mission](../MISSION.md) · [Original design](DESIGN.md) · [Noise plan](NOISE_PLAN.md) · [Repair plan](REPAIR_PLAN.md) · [Retention plan](CLOSURE_PLAN.md)

28 December 2026 • Codex • branch particular-algorithm-objective • exploratory CPU pilots, x86_64, GCC 14.2, Python 3.12. These are synthetic response queries. No existing solver was modified.

**Decision.** Add a proposed contraction only after testing whether substitution preserves responses in other contexts. Preserve independently reproduced exceptions encountered during this process. Budget separate exploration for exceptions unreachable from the current example. The computationally cheap next step is to check whether real or surrogate responses support such substitutions at all.

## What is different from existing work

[Gemini/Antigravity Track V](https://github.com/jutaipal/self-abstracting-networks/commit/a2292b54f297f16ad8890ab9c5a3f10c2f24bce2) recursively learns features with supplied domain-specific lifting and pooling. Its [implementation](https://github.com/jutaipal/self-abstracting-networks/blob/a2292b54f297f16ad8890ab9c5a3f10c2f24bce2/scale_hierarchy/recursive_autoseed.py#L163-L224) scores modes selected on the same real cloud, with a fallback retaining up to four by enrichment if fewer than three pass. This does not show fallback was used in a given run. The [scaling script](https://github.com/jutaipal/self-abstracting-networks/blob/a2292b54f297f16ad8890ab9c5a3f10c2f24bce2/scale_hierarchy/run_track_v_recursive_fgmask_generalisation.py#L267-L284) uses 120 cats and 120 dogs for recursive discovery, 240 cats for flat discovery. Match those pools before attributing the gain to recursion.

[The existing self-abstractor](../META_THEORY_AND_HARD_MISSIONS.md) explicitly leaves large-scale operation synthesis open. This experiment recovers binary operations as finite tables and orders their composition from final outputs. It assumes a tree grammar, finite observable state and arbitrary input queries. It does not invent an unrestricted algorithm, identify unique causal machinery or establish superior performance on Track V. There is no head-to-head neural comparison.

## 1. The computation can be easier to recover than the graph

[Solver](recover.hpp) · [Driver](pilot.cpp) · [World generator](world.hpp) · [Results](raw.csv)

64 paired worlds (284001–284064), 12 inputs, each with six levels, randomly permuted at each input except baseline. The general solver receives no hidden tables. For each input it learns a change of coordinates from single responses. The final output on two altered inputs supplies one binary operation table. Third inputs are requested when competing placements predict different responses. Full proof and a counterexample outside the class are in the derivation.

| Table family and solver | Median triple calls beyond 1711 | Planted clusters recovered /64 | All 256 test outputs right /64 |
|---|---:|---:|---:|
| Distinct random tables, doubles only | 0 | 64 | 64 |
| Shared symmetric, doubles only | 0 | 0 | 0 |
| Shared, random settings at balanced pivots | 64 | 0 | 0 |
| Shared, resolve all triples adaptively | 367 | 64 | 64 |
| Shared, local contractions on demand | 115 | 64 | 64 |
| Shared, balanced insertion with targeted settings | 34 | 64 | 64 |
| Associative addition, local | 0 | 0 | 64 |

The shared operation changes one diagonal cell of addition modulo six. Many arbitrary triples miss this change. The random comparator samples nonbaseline levels on the same pivot strategy and guesses remaining attachments after 64 calls. Mean test accuracies for doubles-only and random were 64.97% and 65.04%. The faster method exploits equal symmetric tables. It cannot be applied blindly to unrelated operations. Table reuse was unnecessary in the mixed arm. The experiment deliberately favours active measurements. Probes cost one label each. No claim about wall-clock superiority.

The associative case demonstrates correct prediction with different wiring. A hidden four-way override fools all sparse probes, giving 51.98% mean test accuracy before the independent confirmation panel vetoed 64/64. Shuffling nonbaseline pair responses within supports while retaining single sweeps yielded no constructed program in 64 trials. The control stops before requesting any triples. Independent 1% wrong-symbol noise also gave 0/64 programs. Five readings per query with plurality recovered all 64 at roughly fivefold cost. Exhaustive input checks include four binary leaves, 200 five-leaf three-state trees and a six-leaf associative control.

## 2. Fail cheaply when the prior is wrong

[Follow-up](noisy.cpp) · [Counts](noisy.csv) · [Measurement model](meter.hpp)

Seeds 285001–285064. Staged search tries a single table first. If nonsymmetric, inconsistent or vetoed, retry the general solver with fresh data. Repeating until two answers agree assumes independent stochastic errors. Veto panels use 64 new dense examples with rechecks. Counts include failures, validation and retries. Test labels are clean. The two-agreement policy on shared trees obtained 64/64 correct programs at 309.8 mean readings, versus 58/64 at 3754.4 for general-only. With mixed operators both got 58/64. Staging cost 3689.8 vs 3516.0, a penalty for a wrong prior.

**Critical failure.** In the rare override arm, the staged policy accepted 57/64, with 99.26% accuracy conditional on acceptance and **zero** accuracy on the exceptional region. The first stage passed 43. A new attempt on a fresh panel could pass despite a previous contradiction. Never treat independent retries as a substitute for retaining veto evidence. This experimental baseline is not suitable for deployment.

## 3. Repair from one reproduced error

[Repair](repair.cpp) · [Results](repairs.csv) · [Multi-region extension](closure.cpp) · [Results](closure.csv)

The follow-ups deliberately target a failure already seen. With independent 1% label corruption, the learner is given a product-set repair grammar. It receives no coordinates, sets, shifts or region count. In each world a random four-coordinate exception has nominal probability 1/144. The search checks up to 192 backgrounds. A new discrepancy must reproduce. A sweep changes each coordinate through its alternatives, then challenges the rule on new inputs. In the first study (286001–286128), 126 base programs were constructed. In the single-exception arm 89 trials produced a witness, 87 yielded the exact correction. The no-exception arm accepted none. The first method could drop a second contradictory shift encountered during the sweep.

Fresh paired trials (287001–287128), same first witness in both arms. Count a missing base fit as zero accuracy, and a vetoed correction as the uncorrected predictor. Clean stress cases sample each underlying region equally. Costs include the base, search, confirmation and extra challenges. The extension receives more validation data if it identifies additional regions.

| Hidden regions | Witness /128 | Exact full correction, first → retain | Stress accuracy, first → retain | Mean calls, first → retain |
|---|---:|---:|---:|---:|
| One | 98 | 98 → 98 | 76.56% → 76.56% | 634 → 634 |
| Two differing on one required coordinate | 117 | 0 → 117 | 17.58% → 91.41% | 624 → 885 |
| Two differing on two required coordinates | 116 | 0 → 0 | 18.75% → 19.92% | 614 → 550 |

The no-exception control accepted no corrections in 128 trials. Two adjacent regions have distinct shifts and identical allowed sets on every other coordinate. A sweep from either reaches the other. In the separated case the extension accepted 51 incomplete corrections. The first method cannot represent two shifts. This is an explicit capacity ablation. Equivalence is measured by exact recovered masks and shifts. It does not follow from average accuracy. The extension retains encountered shifts during a repair, but it has no global memory across future training rounds.

## Handoff

**Goal.** Recover consequential unseen mechanisms at a lower cost than direct residual modelling.

**Where this stops.** Real outputs may be scalar, noisy, noninvertible or contain shared subgraphs. A teacher can erase whole mechanisms. Equal assay cost, flexible membership queries and exact product sets are temporary conveniences. Independent trials are synthetic worlds, not individual correlated probes. PWM500 and real assays are untested.

**Clue.** Try a small matrix of substitutions versus external contexts on a trained predictor. Estimate whether the rows admit a stable low-dimensional representation on unseen contexts. Reject or split a proposed state when the same substitution fails elsewhere. Charge teacher queries separately and confirm against independent measurements. Retain the measurement that broke a state.

**Likely unlock.** A budgeted method for locating disconnected residuals with no supplied support. Compare with random restarts and ordinary residual regression at matched cost. Require a benefit on disconnected regions before expanding the grammar. Measure the loss separately at the teacher, representation, search and validation stages.

## Reproduce

Run `nohup bash reproduce.sh > verification.log 2>&1` here. The script rebuilds all four C++17 pilots into a temporary directory, compares each CSV byte for byte and produces summaries. The seed plus driver fixes all inputs under the recorded standard library. Other implementations of std::shuffle may differ. There are no model downloads. Read the plan files for which decisions predated each run.
