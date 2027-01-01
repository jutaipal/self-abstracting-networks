# Finding weak features and knowing when to use them

[Four-page brief](Graph_transfer.pdf) · [Original mission](../../AGENTS.md) · [Numerical results](results) · [Proof audit](results/axioms.txt) · [User request and commit map](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-replicated-graph-injection.md)

The research goal is to learn general rules while retaining real, rare exceptions with fewer observations and less computation. A useful test separates **discovery**, **permission to change predictions**, and **transfer to a new context**. These stages can fail independently.

The main positive result concerns a nonlinear graph. When a sign is unknown, average the possible predictions. Averaging coefficients first can erase information. The main negative result concerns the sequence benchmark. A supplied prior helped prediction, but the proposed hybrid failed to improve on the prior alone. An overfit fallback and a recovery score with a large chance component explain why these results need to be read together.

## Evidence

Each row links to its design or technical scope and to the result. The original parent programs are preserved. The paired comparisons resample entire panels to preserve dependence among nodes and outputs.

| Question | Expected or proposed | Observed |
|---|---|---|
| [Where are weak features lost?](PROTOCOL.md) | The eight-task data may be insufficient. | [Both true features ranked first on 128/128 panels](VC_RESULTS.md). The native rule kept exactly those two six times. Ranked confirmation did so 126 times. Signed confirmation predicted better. |
| [Stricter confirmation](STRICT_PROTOCOL.md) | Refit amplitudes without changing the chosen support. | [102/128 exact at .001](STRICT_RESULTS.md), with 1/1,024 permuted and 0/1,024 pure-null activations. |
| [An internal edit on new graphs](GRAPH_PROTOCOL.md) | A sign-independent part survives a square. | [71.6% lower MSE than rollback](GRAPH_RESULTS.md). The gain over a flexible expanded readout was .00031. After-square control gave zero gain. |
| [Choosing an observation](ACTIVE_PROTOCOL.md) | A revealing node may resolve the new state. | [One chosen label beat a random graph of 24 nodes](ACTIVE_RESULTS.md) under a known three-state model. Simple disagreement matched expected gain. |
| [Robust estimation](REFLECTION_PROTOCOL.md) | An independent check can recover effects lost after robust screening. | [43/48 versus 13/48 on weak Gaussian data](REFLECTION_RESULTS.md). The parent did better on combined noise. Both failed 32/32 skewed, zero-mean examples. |
| [Hybrid on PWM500](PWM_PROTOCOL.md) | A supplied feature bank plus CNN may beat both components. | [Guarded prior 170.88, guarded hybrid 237.71, CNN 270.56 MSE](PWM_RESULTS.md). Rare CNN recovery was 12.0% with signal versus 12.3% after label shuffle. |
| [Label saving on PWM500](BATCH_PROTOCOL.md) | Choose 256 labels to replace 1,024 random ones. | [222.44 versus 220.29 MSE](BATCH_RESULTS.md), failing the primary test. It beat 256 random labels at 225.80. |

The studies test separate hypotheses. Bootstrap intervals are panel-paired, unadjusted and conditional on the experimental setup. The sequence inputs draw on real matrices. All target outcomes here are simulated. No claim of single-base variant calibration, homology-independent transfer, or real cell-based validation is supported.

## What to reuse

- [gate.py](gate.py) accepts complete changes in model predictions. Freeze signs and candidates on discovery. Use independent confirmation to decide whether to change predictions. [The bound](THEORY.md) concerns a fixed design under explicit noise assumptions. [The tail limit](TAIL_LIMIT.md) explains why arbitrary skew rules out a distribution-free claim about a mean effect.
- [graph_writer.py](graph_writer.py) builds reversible, typed v0.2 programs and compares three insertion sites. [batched_ir.py](batched_ir.py) is an opt-in value-only evaluator for its supported subset. [All 1,260 signed executions](BATCH_IR.md) agree with the interpreter within the tested tolerance. The reference still handles traces and budget accounting.
- [active.py](active.py) compares requests for a scalar response under active, inactive and reversed alternatives. [batch_design.py](batch_design.py) implements rank-one covariance updates for pool selection. Both have cheaper disagreement controls.
- [Independent loop audit](LOOP_AUDIT.md) reproduces a false contraction flag on a two-node example. [Independent spectral audit](SPECTRAL_RESULTS.md) shows why a squared eigenvector can still depend on node numbering. The exact-rational checker and the small dense eigenspace reference are opt-in. Neither modifies another branch.
- [Exploratory fallback replay](FALLBACK.md) isolates the cost of retaining the CNN on rejected panels. It reuses the original ten panels. Independent validation of the changed policy remains open.

## Reproduction

Run from the repository root on this branch. The launcher creates a new directory in the chosen cache and never replaces archived scores. CPU only, one numerical thread per worker. The exact comparison mode is deliberately strict about changes in the BLAS, numerical stack or CPU.

```bash
nohup bash benchmarks/replicated_injection/replay.sh quick >injection-quick.log 2>&1 &
nohup bash benchmarks/replicated_injection/replay.sh audit .cache/injection >injection-audit.log 2>&1 &
```

Run one command at a time. Quick runs 19 unit checks, compares a development panel file and checks four Lean files if Lean is in PATH. Audit additionally obtains hash-pinned dependencies, runs three boundary tests, compares all nonsequence score rows and checks a complete new execution of the first seed of each sequence study. Replace audit with full for every sequence seed. The preparation scripts use curl and SHA-256 verification, and can reuse a prefilled cache. The launcher prints the path to the replay directory at startup. To check the original 120 archived files in this directory, run `nohup sha256sum --quiet -c SHA256SUMS >integrity.log 2>&1`. Timing files are excluded from exact comparisons.

Tested with CPython 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, PyTorch 2.6.0+cpu, Lean 4.16.0 with Std, and ReportLab 4.4.10. Quick requires NumPy and SciPy. To regenerate the illustrated report from the committed summaries, run `nohup python brief.py >brief.log 2>&1` inside this directory. [Verification record](REPLAY.md) distinguishes full experiment execution from replication.

The [34 checked declarations](CheckAll.lean) cover finite deterministic identities, assumptions and implications with denominators cleared. They do not certify the statistical model, the Python implementation, or the correctness of the experiments. No admitted proof or Classical.choice occurs in the recorded theorem dependencies. The test and scoring paths use native calls only. GAME transport and container equivalence are deferred.

## Related work and branch map

Work branched from [RSGL v0.5](https://github.com/jutaipal/self-abstracting-networks/tree/ffd200b8cf674f1500171689e3ce7d5d23054433). The [v0.6 graph branch](https://github.com/jutaipal/self-abstracting-networks/tree/11f6662e2f6b3c3d738812fd0c50f3aa20db0404) motivated the eight-task retest. The [v5 language branch](https://github.com/jutaipal/self-abstracting-networks/tree/0b4b35cae82ac987da8702c09e2ae7618189c139) and [FHS synthesis](https://github.com/jutaipal/self-abstracting-networks/tree/c8cb37c4cbb6d3bb5f9810707295436e27e0ce82) were changing during the experiments. Exact imported snapshots are in prepare_loop.sh, prepare_pool.sh and prepare_spectral.sh. [PWM500](https://github.com/jutaipal/self-abstracting-networks/tree/0f199658c02a44c2a135f702a1a972b6b2ae68e2/benchmarks/pwm500) and [motifteach](https://github.com/jutaipal/motifteach/tree/d4dc9fd383b280e982201e0a812b8587a4ba0515) supply the pinned simulator and prior encodings.

Relevant precedents include [Wasserman and Roeder on screening and cleaning](https://doi.org/10.1214/08-AOS646), [Chaloner and Verdinelli on Bayesian experimental design](https://doi.org/10.1214/ss/1177009939), [Bahadur and Savage on mean testing](https://doi.org/10.1214/aoms/1177728077) and [JASPAR 2024](https://doi.org/10.1093/nar/gkad1059). These references motivate methods or document data. The empirical numbers are from this branch.

## Open problems

Independent confirmation, the unit of randomisation, hidden test outcomes and an honest charge for prior information are scientific constraints. The hand-written grammar, CPU network size and dense subspace solver are replaceable. Replace them when a stronger approach improves the same locked endpoints without additional leakage or hidden resources.

| Field | Transfer beyond the supplied grammar | Rare prediction with an informative prior |
|---|---|---|
| Goal | Learn an edit on a previously unseen graph family. | Beat the prior and the end-to-end model together while reducing weak-effect error. |
| Where I stopped | Parent computation and candidate grammar supplied. Dense spectral check limited to 512 vertices. | Synthetic outcomes, shared dictionary, small CPU CNN. No independent real-assay or variant test. |
| Clues toward a solution | Interior placement matters. Repeated modes need whole subspaces. One label can resolve a finite hidden state. | The fallback accounted for nearly all the observed hybrid loss. A high recovery count survived label shuffling. |
| Likely unlock | Generate typed proposals with an explicit uncertainty model over directions and admissible sites. | Shrink an incumbent separately, test incremental gain and evaluate against zero change at matched specificity. |
| Smallest discriminating experiment | Hold out one operator family and scramble graph numbering. Include a known-axis case where averaging is harmful. | Freeze one fallback, use new panels, charge its selection labels and compare the full procedure with the prior, stacking and a stronger CNN. |
