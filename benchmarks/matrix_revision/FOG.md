# Can a learner recover weak effects behind strong predictions?

[Protocol](FOG_PROTOCOL.md) · [Model](fog_model.py) · [Generator](fog_cases.py) · [Linux runner](linux_fog.sh) · [Means](fog_means.tsv) · [Paired comparisons](fog_paired.tsv) · [Ratio contrasts](fog_masking.tsv) · [Pilot archive](fog_pilot.zip) · [Fresh-seed archive](fog_confirmation.zip)

**Partial recovery.** With rare activations and 1,024 fitting rows, staged
expansion plus learned inhibition improved prediction and overall weak
intervention skill in 30/30 paired trials against the unrestricted joint
fit. On the original primary condition, the latter already recovered most
effects and the staged model slightly worsened average prediction. Applying
the inhibition gate to all channels jointly worked better there. At the
hardest tested combination the staged fit recovered responses to hidden
features but assigned enough signal to inactive alternatives to fail the
overall intervention test on every seed.

## Run the larger Linux search

From this directory run `bash linux_fog.sh`. Only Python 3.10+ and NumPy
are needed. The wrapper runs five tests and uses eight independent CPU
workers with single-threaded BLAS. It does not use CUDA. Set
`FOG_WORKERS=4 bash linux_fog.sh` to use fewer workers. With the default
settings, 76 cases × 60 fresh seeds × 12 models give 54,720 fits.

The run checkpoints one JSON file per seed and case. Resume by running
the same command in the same checkout. Do not run two writers in the same
output folder. To inspect partial results from this directory use

```sh
python fog_report.py linux_fog_3001 --partial
```

The final file is `linux_fog_3001/fog_results.zip`. It includes parameters
and source hashes, per-seed metrics, condition means, paired comparisons,
and a paired estimate of how increasing the dominant signal changes error
and skill. `masking.tsv` reports the change from ratio 4 to 120 minus the
same change for all_joint. Check absolute performance too. A large relative
gain can coexist with negative skill. The sweep is exploratory. Cases
share seeds and should never be pooled as independent replications.

## Simulation and controls

The 54 candidate score directions comprise six independent families,
each containing one dominant input and eight exchangeable satellites.
One satellite per family has a real effect. The supplied nine features
include the six dominant inputs and a random three of the six active
satellites. The rest of the bank contains three hidden signals and 42
decoys. Each satellite shares a parent score and has independent private
variation. A rotation towards its parent can erase this distinction.
Every output profile is estimated on the fitting data. The simulator makes
the true weak and strong output profiles similar (cosine .96). The local
response is a smooth hinge. Thresholds 1 and 1.65 give about 16% and 5%
of normally distributed scores above the hinge, for all feature classes.
Ratio is a coefficient ratio, not a variance ratio.

- **Joint** (`all_joint`) updates all 54 angles by damped Gauss–Newton
  with linear readouts refitted on each step. **Joint gated** (`all_gate`)
  uses the old four gate coefficients unchanged. A block inverse estimates
  each channel's substitutability by the remaining channels. Input overlap
  now weights rival strengths. This extends the two-channel calculation.
- **Staged** (`soft_gate`) adjusts the nine prior directions for eight
  steps, then adds 45 fixed candidate responses. The residual for each
  candidate after adjusting for existing features drives a smooth ridge
  cost. The score is a heuristic, not a calibrated significance test.
  Compare with no gate (`soft`), no extra cost (`expand_gate`) and
  neither (`expand`). The matched variants see all 54 columns from step
  one while updating only the same nine directions. Staged fitting has
  privileged information about which directions to revise.
- Frozen bank, prior-only and oracle controls separate the value of
  movement, expansion and knowing true support. The oracle is an
  informed reference with finite-sample ridge fitting, not a mathematical
  upper bound. All arms select the readout ridge from four values on 512
  distinct validation rows. Test metrics use 1,024 further rows. CPU
  costs differ. The core fitting path is smooth. The external validation
  grid chooses a discrete ridge value.
- Test R² uses noisy outputs and a training-mean reference. Excess MSE
  measures error against the noiseless mean. For each satellite, replace
  only its private latent on test backgrounds, holding the dominant scores
  fixed. Skill is one minus summed squared effect error divided by summed
  squared true changes. One is perfect and zero means matching a predictor
  of no effect. Overall skill includes false responses to all 42 decoys.
  Hidden skill charges only the three omitted real components. The null
  case has no denominator, so report its false response directly.

## Evidence from this Linux workspace

The exploratory pilot used seeds 2001–2008. The fresh panel used 2101–2130,
after the cases were selected from the pilot. Code and weights remained
fixed. Values below are means over 30 independent seeds per condition.

| Case | Model | Noisy R² | Excess MSE | Hidden skill | Overall skill |
|---|---|---:|---:|---:|---:|
| Primary | Joint | .9998622 | .00436 | .990 | .932 |
| Primary | Joint gated | .9998672 | .00287 | .989 | .947 |
| Primary | Staged | .9998617 | .00469 | .978 | .938 |
| Rare | Joint | .9993183 | .00803 | .951 | .661 |
| Rare | Joint gated | .9993703 | .00443 | .947 | .724 |
| Rare | Staged, no gate | .9993778 | .00384 | .955 | .807 |
| Rare | Staged | .9993830 | .00349 | .955 | .819 |
| Hard, 4 to 1 | Joint | .89143 | .04209 | .399 | −3.984 |
| Hard, 4 to 1 | Staged | .93649 | .00764 | .594 | .584 |
| Hard, 120 to 1 | Joint | .97367 | 11.94643 | −176.738 | −1392.165 |
| Hard, 120 to 1 | Staged | .99974 | .07428 | .654 | −4.941 |
| Hard, 120 to 1 | Oracle | .99989 | .00728 | .538 | .600 |

Primary and rare use 48 to 1 effects, .90 score correlation and 1,024
fitting rows. Only the threshold changes. Hard conditions use the higher
threshold, .97 correlation and 256 rows. All models have the correct
form of the teacher available within the full model class. The draws
are new within the same families. This is not a test on unseen biology.

- In the primary comparison staged fitting increased excess MSE by
  .000329 (paired SE .000190). Joint gated reduced it by .001487
  (SE .000066), with better overall skill and prediction in 30/30.
- Rare staged versus joint reduced excess MSE by .004545 (SE .000257),
  about 57%, while noisy R² increased by .000065. The gain in overall
  skill was .157 (SE .010). Hidden skill changed only .004. A large
  part of the benefit is lower response to decoys. Against ungated
  staged fitting, both metrics improved together in 27/30 seeds.
- In the hard cases staged overall skill was positive in 30/30 at 4
  to 1 and 0/30 at 120 to 1. The latter median was −2.47. Positive
  hidden skill alone missed this failure. The oracle scored positively in
  28/30 at 120 to 1. With no expansion, known_gate had lower excess MSE
  than staged in both hard cases, but had zero hidden skill by design.
- On permuted labels staged R² was .00081 with negative overall skill.
  With no true satellite effects its average decoy response MSE was
  .0000735. A small residual response persists even without signal.

## Reproduce

Use distinct empty output locations. Configuration hashes cover the
numerical model, generator, runner and gate parameters. The archives
retain per-seed metrics, not the generated observations. Seeds and the
generator reconstruct the data. Timings will vary.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -q test_fog
python fog_run.py --out fog_pilot_replay --workers 4
python fog_report.py fog_pilot_replay
python fog_run.py --out fog_confirm_replay --workers 5 --first 2101 --seeds 30 \
  --case primary --case rare --case hard4 --case hard120 --case null --case permuted
python fog_report.py fog_confirm_replay
```

A one-seed integration pass exercised all 76 Linux cases. A second pilot
invocation reused all 96 completed checkpoints. The Linux search has
its own seed range. Correlated candidates are intentional. Tests verify
that changing test inputs or labels leaves all fitted states unchanged,
that private interventions preserve parent scores and that the fast
compensation matrix agrees with brute-force ridge refits.
