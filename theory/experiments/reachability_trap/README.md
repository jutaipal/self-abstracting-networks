# A minimal, exact reachability trap

See [the analytical proof](../../REACHABILITY_TRAP.md) and the earlier
strict-local-minimum certificate in [Shared computation trap](../../SHARED_COMPUTATION_TRAP.md).
All four observations are +1, with stronger diagonal weights.
No sampling noise, missing observations or hidden target information.
All comparisons use the same rank-one model and regularized objective.

Source committed before executing at 72aeee9; exact JavaScript experiment
function executed in the tool runtime. CLI wrapper not separately run.
A follow-up continuation control with equal gradient-step budget
(e81e373) was executed using the same seed and starts. Run
node equal_budget.js to reproduce. Per-start results and example
trajectories in the TSV and summary JSON files.

| Method | Global optimum | Wrong-sign predictions | Mean objective |
|---|---:|---:|---:|
| 100 perturbed trap starts, 2000 gradient steps | 0/100 | 100/100 | .8544921875 |
| Same starts, 4000 gradient steps | 0/100 | 100/100 | .8544921875 |
| Same starts, 2000 steps + one accepted paired sign flip + 2000 steps | 100/100 | 0/100 | .0919921875 |
| Uniform random starts in [-1,1]^4, 2000 steps | 81/100 | 19/100 | .2368671875 |
| Positive symmetric start, 2000 steps | 1/1 | 0/1 | .0919921875 |

Full gradient descent step .05, no data or objective change. Global
certificate agrees with numerical loss differences to 8.9e-16.
The rewrite evaluates one extra objective (plus negligible sign change);
the same-gradient-step comparison is not an exact wall-clock match.
It tests a deliberately adversarial basin, not representative neural
training. Uniform random initialization already succeeds in 81/100;
nonlocal conventional optimizers and restarts can also escape.

The exact global optimum has all entries 77/80 (ridge shrinkage);
the trapped prediction has diagonal +9/16 and cross entries -9/16.
A single paired flip lowers loss by 9/16 while leaving the strong
diagonal responses and norm unchanged. Either single-factor flip
increases loss by 27/32. An anchor-preserving rank-two expansion
and contraction is an alternative continuous path (ANCHOR_PATHS.md).

This establishes a reachable, better representation with the same
information and objective, and a strict local obstruction for a
specified local algorithm. It is not a proof of better statistical
generalization, lower noise memorization, lower training cost or
sample complexity; those four empirical objectives require separate
experiments. The sign flip is a supplied elementary proposal, not a
general algorithm for finding hidden coordinated rewrites.
