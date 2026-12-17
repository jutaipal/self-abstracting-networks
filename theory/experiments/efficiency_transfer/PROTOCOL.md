# Predeclared protocol: source-learned subspace and actual shared execution

17 December 2026, before executing transfer experiment. This tests a deliberately
restricted linear problem, not an end-to-end neural or biological model.

- 32 whitened input coordinates, four unknown orthonormal source directions,
  48 source tasks, source coefficient observations corrupted by independent
  Gaussian noise SD .25 per coordinate. These are idealized source sufficient
  statistics; no claim about actual source sample counts. Source tasks have
  independent standard-normal coefficients in the true shared span.
- Independent target Gaussian design with raw noisy scalar responses, noise
  SD 1. Three target types: shared only, shared plus private squared energy
  .5, shared plus private squared energy 4. Private component is isotropically
  oriented in the true shared complement. Source/target seeds 25001–25048,
  reused across conditions; target prefix sizes 4,8,16,32,64,128,256.
- Identical recursive anchor discovery and target ridge for frozen-anchor and
  reconstructed banks, same rank four. Anchor selection greedily maximizes
  residual source covariance energy among residualized source columns.
  Reconstruct by leading eigenspace of source covariance: this is ordinary
  PCA/SVD, so the conventional joint low-rank control is IDENTICAL to the
  reconstructed method. Report it once with both labels; do not claim a gap.
- Controls: full target-only isotropic ridge (prior variance (4+q)/32, granted
  the true private energy q), oracle shared span, reconstructed span plus
  fixed isotropic private prior variance .025, and conventional full empirical
  source covariance ridge with source noise variance .25² subtracted from
  eigenvalues and a .025 minimum eigenvalue. All fixed hyperparameters;
  no target validation or test tuning. Also include hybrid with oracle q as a
  sensitivity control, not a deployable estimator. Shared coefficients prior
  variance 1 in both frozen and reconstructed banks. Gaussian noise SD 1
  known to all. Population excess error is squared distance to true target
  coefficients. Measure learned-subspace lost energy, average risk, and
  first tested n with mean risk <=.5 (otherwise not achieved). Threshold .5
  chosen before execution. OOD here means new task coefficients drawn from
  the same span or with private deviations, NOT unseen nonlinear compositions.
- Execution check: reconstruct the identical dense matrix B from U,A,
  execute both matrix-vector paths for all outputs and verify numerical
  agreement; count actual MAC loop iterations. Compare single-output dense
  cost and shared cost separately. Counts are arithmetic, not latency or
  training cost. No claimed sparse speedup or comparison with neural pruning
  or distillation; such a comparison needs an actual sparse architecture.

Primary predictions: for shared targets learned reconstruction reduces the
projection error and target sample requirement relative to the same frozen
anchor bank; a conventional PCA transfer baseline ties it by construction.
Fixed shared-only transfer develops a bias floor on private targets and can
lose to target-only/full-covariance ridge; hybrid helps only where its prior
is suitable. Factor execution has lower MAC count at exact same output for
many tasks but not one task. If these fail, report failures without changing
the target threshold or excluding seeds.
