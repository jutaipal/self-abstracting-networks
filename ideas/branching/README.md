# Parallel, recursive, branching and reversible matrix searches

Can a learner keep several plausible first features long enough to avoid a bad subtraction? The [fixed comparison](PLAN.md) tests four searches with equal proposal counts. A [separate width check](WIDTH.md) adds genuinely new directions, since rescaling existing columns often leaves the projection unchanged. The [previous experiment](../parallel/rtx3060/README.md) motivated both questions.

## Run on Linux

Start in a Python 3.10+ environment with NumPy and a CUDA-enabled PyTorch. The self-contained script generates its own data and uses a separate directory. It can be launched from anywhere.

```bash
mkdir -p "$HOME/branch3060-dec19" && cd "$HOME/branch3060-dec19" &&
curl -fL --retry 3 https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/190731af1b62ebb41ce534971221b6c010e53be0/ideas/branching/branch_run.py -o branch_run.py &&
echo '76fcea2e351336bc07a4f152cae7b064895831535a655d19301c3e81f89fcd5c  branch_run.py' | sha256sum -c - &&
python -u branch_run.py --device cuda --out run
```

The default suite does 18 smoke cells, then 100 seeds × 18 cells. The first smoke case runs twice to check reproducibility. The printed ETA uses the last 32 cells. Early estimates include startup. To pause, press Ctrl-C once and let the current cell finish. Resume with the same command in the same environment. Keep the entire run folder. An optional `--hours 2` or `--max-cells 40` limits new work per invocation. Each case is saved atomically. Changing script, device or versions requires a new folder.

Return **run/branch_results.zip** when the console shows 1,800/1,800 confirmation cells. The archive contains the runner, per-stage manifests, scores, timing and summary TSVs. Confirmation scores and decisions are withheld from partial archives. Local checkpoint files contain outcomes, so avoid inspecting them before completion. Rebuild the archive from intact checkpoints with `python branch_run.py --out run --report-only`.

## How to interpret the comparison

Each case uses a centred input matrix X, also applied to validation and scoring inputs by subtracting the training mean. A training response signal generates a direction by least squares. Eight iterations alternate rounding the normalised training projection to a candidate sum of signs and mapping that sum back through the least-squares inverse. The seven candidate counts are 2 through 8. Predictions are training averages within the resulting levels or pairs of levels. Unseen combinations fall back to the retained feature mean and then the overall training mean.

- **Round 0** uses four initial signals. They are disagreement with a sign estimated from the extreme eigenvectors of the response-weighted covariance, centred labels, squared centred labels, and responses above one standard deviation. Each of the 28 projections is scored alone and with the estimated sign. The unaugmented validation loss ranks the roots.
- **Round 1** uses deviations beyond two standard deviations, lower and upper tails separately, and absolute deviations. Parallel uses the original response. Recursive uses residuals from a single best root. Branching and reversible use one best root from each source, assigning each to its corresponding signal slot. This trades diversity of refinements per root for more roots.
- **Round 2** tries different signals including squared tail deviations, asymmetric thresholds and clipped deviations. Reversible retains the best child in each slot, fits the child alone, then searches for a replacement parent on the residual. The others keep their original roots. Every method may select a previous candidate if its validation error is lower.

Each method has 84 projection proposals and 112 possible readouts. Initial work is shared. The constant and one-round baselines have smaller budgets. This measures the four specific search policies. A difference may reflect how the budget was allocated across signal types. It does not establish a general advantage of branching, recurrence or a speedup over neural training.

## Scoring and controls

The independent and nested cases each have a base event that requires two positive signs, plus a rare four-sign exception. At 128 inputs both nuisance settings enter the primary analysis. A sign reversal, overlapping five-sign exception, Gaussian-magnitude inputs, and smooth context-dependent sign reversal are reported separately. The shuffle control permutes responses within parent-sign groups independently in training and validation. It retains the real test target. The pure noise control uses fresh random labels and a zero clean target. The rare subset in that control is arbitrary.

The 256-input checks share all original states, hypotheses and noisy labels with the high-nuisance primary cases. They add 128 independent Gaussian variables and apply another rotation. They are diagnostic paired observations. The same seeds occur across tasks and widths. All inference uses independent seed panels. Cross-split state reuse is excluded, although the sign configurations defining the rules recur by design. This tests interpolation under shared latent structure.

- `scores.tsv` gives held-out error, rare and common errors, intervention MSE, mean squared predicted and true changes, and noisy validation MSE. The final columns record the selected path. Candidate indices 0–27 are single projections, 28–55 add the sign, 56–83 are round 1 and 84–111 round 2. Slots start at zero. For a successful reversal the retained width is the child's width. A width here means the proposed number of signs. The table's input width column is the total number of coordinates.
- `primary.tsv` reports paired reference minus candidate differences. The four p values concern high-nuisance overall MSE. Passing also requires high-nuisance rare and low-nuisance overall risk checks. Intervals resample seeds. Inspect each rule individually even after a pooled pass.
- `dimensions.tsv` reports 256 minus 128 error for each method and reference minus candidate differences at width 256. These comparisons are descriptive.

## Verification

Run `python -m unittest -v test_branch` from this directory. Seven tests passed on CPU, including the direct readout comparison, repeated runs, held-out perturbations, intervention isolation, matched shuffles, actual child retention during reversal, checkpoint resumption and a fabricated complete panel for checking statistical logic. The GPU test requires CUDA. The [CPU smoke scores](smoke/scores.tsv) cover one independent seed and serve as implementation checks only. The large confirmation run is pending.
