# PWM500 feedback on detector gradients

Research branch extending [PWM500 v2](../v2/README.md) with the experiment specified
in [FEEDBACK_HANDOFF.md](../v2/FEEDBACK_HANDOFF.md). The v2 runner is unchanged: panels,
sampler, probes, splits and the metric functions are imported from it, and nothing in
`benchmarks/pwm500/v2` or `benchmarks/pwm500` was edited. No result is claimed here.
Only the mechanism has been tested; the comparison itself has not been run.

    nohup bash launch.sh long independent > "$HOME/pwm500-feedback.log" 2>&1 &

Resume by repeating the command. Outputs are under `~/pwm500-feedback/MODE/STAGE`.

## Question

Can suppressing already explained learning directions in the detector gradients
recover rare strong mechanisms that dominant general patterns mask, without
increasing false discoveries? Three things are kept apart and never substituted for
one another: a detector's **plasticity** (how much its gradient may still move it),
the **historical memory** of what the representation has already explained, and its
**permission to predict**. Feedback touches plasticity only. It never edits weights,
the head or the effective effect matrix, so an established predictive contribution is
never suppressed — only redundant further learning is.

## The operator

Dimensions are fixed: `M = 628` detectors, `C = 8` outputs, `D = 4W = 64` parameters
per detector. The detector gradient is the matrix `G` of shape `(M, D)`, flattened from
`conv.weight.grad`. Feedback acts on the detector axis, which is the row axis:

    G' = (I_M - lambda S) G

The handoff writes `G' = G(I - lambda P)`; that is the same operator applied to `G^T`.

`S` is built in three steps, all matrix operations:

1. **Affinity.** `R = Corr * Peer`, the elementwise product of the activation
   correlation across detectors and the agreement of their effect vectors. Redundant
   means co-firing *and* acting in parallel, following `models.redundancy`. Both
   factors are Gram matrices of unit vectors, so `R` is positive semidefinite by the
   Schur product theorem, with unit diagonal.
2. **Normalisation.** `R` is divided by its largest absolute row sum, which bounds the
   spectral radius, so the spectrum of the normalised affinity lies in `[0, 1]`.
3. **Confirmed-redundant weighting.** `S = diag(q) R diag(q)` with
   `q_i = e_i (1 - r_i)` in `[0, 1]`, so `S` is positive semidefinite with spectrum in
   `[0, 1]`.

For `0 <= lambda < 1` the operator `I - lambda S` is symmetric positive definite with
eigenvalues in `(1 - lambda, 1]`. It is therefore **bounded** — its inverse is bounded
by `1/(1 - lambda)` — and **reversible** in three senses, each checked by a test:

- one application inverts exactly, `G = (I - lambda S)^-1 G'`;
- setting `enabled = False` restores plain gradients immediately, and `clear_memory`
  empties the history, so the edit is a switch rather than a change to the model;
- every removal is accumulated in a withheld-gradient ledger that `release` hands
  back, so a suppressed direction can be restored instead of lost.

Suppression scales as `q_i q_j`, so a detector pair is damped only when both ends are
confirmed redundant. A detector with `q_i = 0` keeps its gradient row exactly.

## Evidence, and what protects a rare mechanism

`e` and `r` are computed from **two fixed disjoint partitions of the training half**,
decided before fitting. Confirmation takes the weaker margin of the two, so repeated
epochs over the same rows cannot manufacture it.

- `e_i`, **confirmed predictive**: the marginal association of detector `i` with the
  outputs, as a t statistic against a within-partition permutation null at the 0.999
  family-wise quantile. The statistic is a maximum over `C` outputs for each of `M`
  detectors, so its null depends on `n`, `C` and `M` and no fixed cutoff would do.
- `r_i`, **independent residual predictive power**: the share of that marginal
  association which survives conditioning on every other detector, as a semi-partial
  correlation, protected when at least `RETAIN = 0.25` of it survives in both
  partitions. This is deliberately a question of size, not of significance: at large
  `n` an exactly duplicated detector still passes a significance test on its vanishing
  unique share, which would protect precisely the detectors that should be suppressed.

So a detector is suppressed only where its activity is confirmed predictive *and*
peers already account for it. A nested specialisation — a rare strong motif inside a
family whose general pattern is already learned — keeps a large `r` and is preserved.
The two references are not symmetric on purpose: a false confirmation costs some
unnecessary plasticity, while a missed protection costs a rare mechanism, which is the
primary endpoint.

## Arms

Six arms, 8 seeds, 4096 and 16384 training sequences, genuine and permuted labels:
192 fits. Arms differ in exactly two settings and share panels, splits, probes,
epochs, batch size and learning rate.

| arm | permission to predict | gradient feedback |
| --- | --- | --- |
| `base` | every detector | none |
| `hit` | two-hit confirmation | none |
| `mem` | historical confirmation memory | none |
| `dir` | two-hit confirmation | direct, `S_t` |
| `mmf` | two-hit confirmation | memory-mediated, `Mem_t` |
| `comb` | two-hit confirmation | convex mixture of both |

`Mem_t = rho Mem_{t-1} + (1 - rho) S_t` with `rho = 0.9`, a convex combination of
matrices that are positive semidefinite with spectrum in `[0, 1]`, so the memory
inherits both bounds. The combined arm mixes the two sources convexly rather than
applying them in series, so its total suppression budget matches the single-source
arms instead of doubling. `lambda = 0.5` throughout. Suppression begins halfway
through the fixed epoch budget, the late-intervention convention already used in
`fit.train`, because nothing is confirmed at the start.

Detectors are learned convolutions, method `A`, held fixed across arms so the arms are
the only difference; `--method` selects another from `models.Net`. Arms that use no
suppression form no affinity and leave no suppression artifact, so they pay no cost
for one. Wall time and peak memory are recorded per job and should be compared rather
than assumed equal.

## Endpoint and reporting

Primary endpoint: **rare strong mechanism recovery at matched specificity**. Each arm's
response threshold is set per job to the quantile of decoy peak response that fixes
decoy specificity at 0.99, and sensitivity is read there, so arms are compared at equal
specificity rather than at a shared absolute cutoff each one meets differently. The
fixed-threshold v2 metrics are reported alongside, unchanged, together with conditional
errors by frequency and effect group, retention across the midpoint, catastrophic
errors beyond three noise standard deviations, decoy specificity, false features and
aggregate test error. Five heads are recorded per arm per snapshot: the model's own
head, the arm's permission-gated ridge head, and v2's `pooled`, `joint` and `shuffle`
heads as references. Permuted labels are dependence-preserving and shuffled blockwise
exactly as in v2, so the two confirmation partitions stay disjoint under permutation.

## Checks run

`test_feedback.py` (see `correctness.log`) covers shape preservation and the baseline
identity at `lambda = 0`, positive semidefiniteness and the spectrum bound, the
conditioning bound, exact inversion for all three sources, memory bounds over 40
updates and reversal by switch and by clearing, two-hit behaviour (a genuine detector
confirmed at 1.000, one-sided evidence at 0.260, permuted labels at most 0.119 with
median 0.017, an active but unpredictive detector at 0.011), preservation of
independent residual power (a redundant detector keeps 0.799 of its gradient, a nested
specialisation 0.993, an inactive detector 1.000), the withheld-gradient ledger, the
arm table, and exact resumption of an interrupted fit.

`test_runner.py` (see `runner.log`) checks that the permission head reproduces v2's
`joint` and `pooled` exactly at its extremes, that matched specificity comes out at
its target, and runs the whole 12-job smoke stage on a synthetic motif panel followed
by the audit: 120 rows, paired panels, label blocks, matched specificity recomputed
from the saved effects, arm contrast and both archives.

## Negative finding: confirmation on fitting rows (first long run, discarded)

The first launch confirmed detectors on two halves of the rows the weights were fit
on. On permuted labels it confirmed 30-43 of 628 detectors at n = 4096 (genuine
labels: about 326), against about 1 expected from the permutation calibration, and
validation loss rose from a best of 1.03 to 1.65 as detectors memorised label noise.
`leak_check.py` reproduces the mechanism on a synthetic panel: confirmed detectors
under permuted labels climb from 0 to 48 over 12 epochs when confirming on fitting
rows and stay at 0 on held-out rows (`leak_check.log`). Confirmation now reads the
held-out head rows `x[cut:]`, which adds no labels, and `audit.py` fails any permuted
run at n >= 4096 with more than 2% of detectors confirmed. That first run, in
`~/pwm500-feedback`, is superseded and must not be analysed as evidence. A residual
dependence remains: head-row labels now shape plasticity through the gate, so head
rows are not strictly independent of the weights; the test rows remain so.

## Limitations

- **No result.** The mechanism is tested; the comparison is not run. Nothing here
  supports or contradicts a learned-detector advantage, and the provisional numbers in
  the handoff remain unverified.
- The sandbox that wrote this code could reach neither the pinned JASPAR release nor a
  GPU, so every check above ran on CPU and the runner check used a **synthetic motif
  panel** through the real `Panel` and `PowerPanel` code paths. Its numbers are
  meaningless; only shapes, schema and bookkeeping were verified. The first real
  numbers must come from the `pilot` stage on the GPU host, which fetches the motif
  release through `../linux.sh`.
- `RETAIN`, `lambda` and `rho` are prespecified, not tuned. They have not been varied,
  and the experiment reports one setting of each.
- The simulator's limitations carry over from v2 in full: insertion and effect
  exponents are stress tests rather than fitted to measured causal effects, and probe
  responses measure the model's response to inserted sites, not incidental matches.
- Two-hit evidence is independent across partitions but both partitions come from one
  training draw, so it confirms replication within a sample, not across experiments.

## Pending

The second track of the evaluation standard. The toy track is the correctness suite
above; the PWM500 track is specified and resumable but unrun. GAME adapters are
untouched here and native execution is the only mode exercised.
