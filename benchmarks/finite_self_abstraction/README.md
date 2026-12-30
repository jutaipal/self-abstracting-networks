# Finite self-abstraction | Independent checks, 30 December 2026

I reviewed jutaipal/self-abstracting-networks, branch h-asa-recursive-director, pinned at [3b16b4f](https://github.com/jutaipal/self-abstracting-networks/tree/3b16b4f3c7b09c93dc23501dc93983f0d991ddaf). This package contains independent probes, a standalone Lean file, numerical outputs, and logs. The original code stays in its repository. No source checkout needs modification. No external LLM or paid service is needed.

## Further independent checks

- [Direction selection](direction_selection/SAN_direction_selection.md) compares geometric corrections, equal-budget exploration with and without the visionary cue, and weak-source recovery. [Replay and raw results](direction_selection/README.md).
- [Mixer and feature injection](mixer_review/README.md) distinguishes editing an input from editing an attribution array. Includes a [Lean counterexample](mixer_review/MixerCheck.lean) and a [positional shortcut](mixer_review/measurements.txt) in the planted interaction test.
- [GenerativeASA conditional sampling](conditional_sampling/README.md) checks natural sequence likelihoods and compares exact conditioning with forcing a rare feature, including an interacting counterexample.

## Findings and limits

[Four-page review](Finite_self_abstraction.pdf) · [Finite theorems](FiniteAbstraction.lean) · [Paired cases](recorded/matched.json) · [Permutation controls](recorded/bridges.json)

A state can stand for several observed histories if they share a continuation within their budgets, error tolerance and risk limits. This is relative to the allowed plans and information. Count the coding and compute costs of both selecting and executing the plan. The formal equivalence concerns state count. It does not guarantee that learning the selector is cheap.

| Question | Observation | Scope |
| --- | --- | --- |
| Does the published synthetic result reproduce? | All non-clock summaries agree. | The hint comes from a script. A human suggesting a new tool remains untested. |
| Do more critic rounds help? | 119 MAE ties and one loss for three rounds versus one. | 120 additional seeds of the same six families. |
| Can individually silent inputs be discarded? | 0/20 versus 20/20 above test R² 0.9 after providing pair products. Neither arm improved on shuffled labels. | Supplying the interaction library costs extra. |
| Is the action set sufficient to specify a solution? | Delaying consolidation reduced MAE from 1.018 to 0.424 and the large-error rate from 14.31% to 2.15%. | 40 paired mixed tasks, 34 wins and six ties. Both prescribed policies cost 2.7, above the original cap of 2.1. |

**Disproved on these examples** — Pairwise overlap guarantees a common continuation for an entire group. The three-case Lean example refutes that implication. The empirical examples separately refute the sufficiency of marginal screens and order-insensitive evaluation.

**Deferred** — Estimating unseen possibilities from finite data, jointly optimising selector cost and risk, and transfer to independent real tasks. Tail severity, interval calibration, rare-group coverage and full compute costs require richer traces. The plots use the narrow diagnostic metrics available here. The real-data review uses saved summaries only.

## Reproduce

Use a local clone that contains the pinned commit. I used Linux, Python 3.12.16 and NumPy 2.3.5 with one BLAS thread. From the directory containing this README run

    nohup bash replay.sh /absolute/path/to/self-abstracting-networks > replay.log 2>&1 &
    tail -f replay.log

The script extracts the pinned source to a new temporary directory and prints its path. It leaves all new files there. It may take a few minutes. The script checks all saved synthetic fields except the two clock fields for exact equality. Use the environment above when investigating any numerical discrepancy. Check outputs are in recorded/ for comparison. The individual experiments and original synthetic script were run separately in scratch. The convenience wrapper was syntax checked. No full repository test suite was run.

## Interpret the output

* run.log and hasa_2x2_synthetic_falsification.json reproduce the ten-arm synthetic experiment on the original seeds. compare.py compares against the pinned results. The published table stores summaries. It does not expose every underlying case.
* review.py refits the published director, compares one fit with three rounds, changes all episode-source tags to explore, and adds a hand-written probe-first policy. fresh.json rows give family, data seed, policy, test MAE, action cost, utility, large-error rate and actions. Test seeds start at 152026 with offsets 1000 per family and 0 through 19 within family. The hand-written rule was developed with knowledge of the task design. conclusions.py computes paired exploratory intervals and an in-sample minimum menu on this finished utility table. The cover assumes a free selector with hindsight. It does not measure the performance of a learned selector.
* catalogue.py moves the known informative source first or last on 20 original hidden-sign cases. The flat policy sees no hint. Mode None means original order. The experiment isolates a sensitivity to ordering.
* bridges.py tests an interaction that is invisible to marginal screening on seeds 810001 to 810020. null1 shuffles outcomes inside each split. expand1 supplies all ten products. Generation and screening of the extra columns are outside the fixed action-cost accounting. The second pilot uses 810101 to 810120 to explore mixed tasks and two budgets. Rows give the policy seed (data seed plus 200000), MAE, initial MAE, action cost, utility, test R squared, selected model and action list.
* ordering.py explores three prescribed action sequences on seeds 810201 to 810240. Row layout follows bridges.py, except the first field is the data seed and there is a final large-error rate. The default runner varies the local session seed with step number. Use verify_order.py and matched.json for the controlled comparison on those same data seeds. The latter fixes the session seed in memory to data seed plus 200004 in both routes. The two routes use 2.7 units each. No result here implies that delaying consolidation always helps. Intervals use 10000 paired resamples of the 40 task seeds, with RNG seed 4810.
* audit_cost.py just reads the pinned aggregate protein JSON. The local parquet file for refitting was unavailable. Aggregate uncertainty would need per-cluster data and intact cluster resampling. No independent claim about protein performance is made.
* These are targeted exploratory checks. The trials were chosen after reading the benchmark. Hold out new mechanisms for confirmation. Twenty shuffled trials do not establish a zero false positive rate.

## Lean

I used Lean 4.37.1. The new file requires only Lean. Run these commands in the temporary replay directory with this version available on PATH.

    nohup lean FiniteAbstraction.lean > finite.log 2>&1
    src=adversarial_self_abstractor/proofs/HASADirectingTheory.lean
    nohup lean "$src" > lean.log 2>&1

The repository file names 4.16.0. On my version the original failed at line 290 because dsimp made no progress. The following creates a separate compatibility copy, leaving the source unchanged.

    sed '290s/by dsimp; rw/by rw/' "$src" > LeanCompat.lean
    nohup lean LeanCompat.lean > leancompat.log 2>&1

The original failure and both successful axiom listings are included. The seven independent proofs assume a finite feasible-plan relation or valid supplied intervals. They do not prove that a trained director estimates these values correctly. Plans must have access only to retained information and observations explicitly acquired at their stated cost. Count the storage and execution of the selector, shared operators and replay records separately from the number of abstract states.

## Question to test next

How many useful paths does a fixed-budget policy close prematurely? Sample rejected paths with known inclusion probabilities, allow a matched short continuation, and compare against fresh exploration funded at the same cost. Count a recovery only when independently confirmed. Also measure held-out severe errors, cost including failed probes, and discoveries under dependence-preserving shuffles. Preserve the original policy and its frozen baseline throughout.
