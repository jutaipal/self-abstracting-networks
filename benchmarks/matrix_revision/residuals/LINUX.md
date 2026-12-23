# Frozen CPU test for matrix residuals

Base 855cfae. Run from a separate checkout of matrix-residuals-linux.
The repository pilot and its saved results are unchanged. The purpose is
to distinguish genuine benefit from the hierarchy from feature-wise
conditional shrinkage, arbitrary pooling and prior knowledge of candidates.

## Design

96 fresh paired seeds 11001–11096. Each seed has 24 settings and 11
methods (25,344 fits), plus four rows from the earlier learned-direction
test (384 readouts, two optimisation runs per seed). All numerical fitting
is float64, CPU only. Use one BLAS thread per worker. Hash the sources
and store the actual library versions. Do not pool training sizes as
independent experiments.

* Three supplied roots, coefficients 120, −15 and 4. The original
  21 continuous binary tree contrasts from pilot.py, noise SD .30.
  Deep contrasts with coefficient magnitudes 1 and .30 (120:1 and 400:1)
  at 128, 256, 512, 1024, 2048 and 4096 training rows. Samples nest by
  seed. Hold out 1024 independent rows plus private context replacements.
* At 256 and 1024 include shallow, mixed, clustered weak effects in one
  branch, correlated contexts, no detail, and permuted labels. The
  correlated case uses a shared latent and private components with
  covariance .8. Interventions replace only private latents. Permute
  complete training outcomes, leave test labels untouched.
* All nine original methods plus joint shrinkage of overlapping complete
  subtrees (tree), and the same pressure after randomly relabelling only
  the detail slots (shuffled). Identical single-feature pressure for
  dual_joint, tree and shuffled. Group evidence is the squared norm
  explained after refitting all rival columns. For a block of l details
  with normalised loss d and h blocks of that width use additional
  merge precision h × 17^(l/2) × exp(−8d/17). This is the inactive to
  active odds of the fixed Gaussian model. It tends to zero for a
  strong block. The joint penalty is an experimental combination of
  overlapping terms. It is not calibrated posterior inference.
* Test 20-step trainable split discovery on new seeds separately with
  true and shuffled labels. The other comparisons use supplied candidates.
  A high aggregate R² is not evidence of successful detail recovery.

## Decision rule

Primary test is tree against dual_joint and shuffled for the .30 deep
effects at 512 rows. Require lower clean MSE, higher net skill and more
true private effects recovered than both controls for a discovery claim.
Inspect decoy power, raw_gate and GCV ridge. The clustered condition
checks the prior where a real advantage is plausible. Retain all failures.
Report paired mean differences, standard errors and wins across seeds.
Use a separate sample efficiency criterion of at least two out of three
recovered, net ≥ .75 and clean MSE ≤ .003. Measure time per fit, total
fit time per successful draw and the fraction reaching this criterion.
This is time at the prescribed budgets, not time to first optimiser step.
No full-scale run has been performed during preparation.

## Run and recover

Use Linux with the current Python environment providing NumPy and PyTorch
(three small matrices per fit, no GPU required). From this directory
run `nohup bash linux.sh > "$HOME/matrix-11001.log" 2>&1 &`.
The default directory is $HOME/matrix-residuals-11001. A CPU worker
process handles one paired seed at a time. Run again after interruption
to skip completed seeds. Use `MATRIX_WORKERS=4` if needed. Only one
writer may hold the run lock. Files are committed by rename at the end
of each paired seed. ETA settles after the first batch of workers.

Run `nohup bash linux.sh --partial` for a read-only snapshot while the
pool is live. This writes matrix_partial.zip once a seed has finished.
The final matrix_results.zip contains raw.tsv, learn.tsv, means.tsv,
paired.tsv, summary.txt, completed.json, config.json and all sources.
Separate optional smoke test via `nohup bash linux.sh --smoke`.
Smoke seeds 10981 and 10982 are excluded from the main study. The early
two-seed engineering check put tree below dual_joint on the primary
case. No parameter changes were made in response. Reports are rebuilt
from stored rows. Source or environment changes require a different
MATRIX_OUT path. Do not edit checkpoints.
