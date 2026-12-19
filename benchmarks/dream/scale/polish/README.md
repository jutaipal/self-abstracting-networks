# How tightly should a PWM be leashed?

19 December 2026. [Protocol](PROTOCOL.md) at 3b39db03 before scoring ·
[Method and equations](METHOD.md) · [Summary](summary.tsv) ·
[Per-run scores](scores.tsv) · [Paired changes](paired.tsv) ·
[Training traces](validation.tsv).

**Use a 20% total-variation leash as the next constrained baseline.**
With the larger shape step it improved over 10% in both training
orders and performed about as well as leaving shape unrestricted.
The information-based method beat 10% in the primary comparison,
but these results give little reason to pay for its extra complexity.

## Matched comparison

Start from the same 50-motif alpha-only checkpoint in the [parent
experiment](../README.md). Train on the original 300,000 rows and
select among epochs 0 through 8 using the original 20,000 validation
rows. Reserve 75,000 more rows from the HF validation shard, excluding
exact and reverse complements of 2,501,207 inputs reconstructed across
earlier DREAM experiments. No broader homology exclusion.

The table averages metrics across two minibatch orders. Only the
shape learning rate increases from .001 to .003 in this series.
All methods keep a trainable positive stringency per motif and the
same short-word background and readout. TV means the fraction of
probability mass moved within a column after adjusting stringency.

| Shape rule | MSE ↓ | Pearson squared ↑ | Rare MSE ↓ | Archived DREAM Pearson score ↑ |
|---|---:|---:|---:|---:|
| 10% TV | 3.33619 | .40891 | 3.62488 | .37332 |
| Adaptive KL budget | 3.32498 | .41088 | 3.60372 | .37509 |
| Adaptive KL, direction and spring | 3.32659 | .41057 | 3.59701 | .37577 |
| Also friction | 3.32822 | .41029 | 3.59993 | .37548 |
| 20% TV | 3.31859 | .41198 | 3.59269 | .37829 |
| Unrestricted shape | 3.31782 | .41211 | 3.59163 | .37815 |

The primary adaptive polishing comparison reduced MSE by 0.00960
against 10% (paired 95% interval 0.00657 to 0.01262). Its largest
column movement reached 30.94%. The 20% leash beat 10% by 0.01760
(0.01431 to 0.02088), about 0.53%. Against unrestricted shape,
20% cost 0.00077 (−0.00027 to 0.00182). The latter interval includes
zero. Unrestricted shape moved one column by up to 35.24%.

Among 2,971 rows with rare strong matches, the 20% leash improved
MSE over 10% by 0.03218 (0.01284 to 0.05153). The definition uses
the archived two-epoch leashed model, with 13 channels meeting the
training prevalence rule. This subset measures prediction on unusual
inputs. It does not establish discovery of rare mechanisms.

The gain is consistent with allowing more shape movement. The
adaptive cap alone did about as well as adding a preferred direction
and spring. The fixed 0.04-nat control scored 3.31674 on the first
seed alone versus 3.31441 unrestricted for that seed. No evidence
here that an adaptive KL budget is superior. Some methods still
improved at the final epoch. Further training could change the order.

## Spring and static friction

The initial series used the original .001 learning rate and one
training order. At that rate the 10% leash scored 3.35755, the spring
inside the same leash 3.37318, and spring with friction 3.37984.
The information-guided spring inside 10% scored 3.36247. The leash
first bound at epoch four. The originally published two epochs did
not directly test the 10% boundary.

A [post hoc ablation](static.tsv) compared static thresholds with the
same spring on the same evaluation set. Pure static friction leaves
small steps fixed and releases larger steps without sliding drag.

| Update | Proposals held | MSE | Change vs spring |
|---|---:|---:|---:|
| Spring alone | 0% | 3.373179 | 0 |
| Static only, low threshold | 1.39% | 3.373048 | −.000131 |
| Static only, higher threshold | 33.27% | 3.379237 | +.006058 |
| Static and sliding friction | 1.39% | 3.379835 | +.006656 |

The low-threshold change has a paired interval of −0.000264 to
+0.000002. Slowing every step hurt more than occasionally holding
one fixed. At the faster step with the wider KL budget, friction
also increased MSE by 0.00163. Almost no updates stuck in that arm.

## Scope and reproduction

Intervals are approximate paired normal intervals over held-out
rows after averaging loss differences over the available orders.
They condition on fitted models. This is one yeast assay and a common
starting checkpoint. Secondary comparisons are exploratory. Designed
scores use the parent scorer and were previously consulted. No
submission. This isolates the PWM layer before positional and spectral
corrections. It does not replace the strongest full predictor.

Use a scratch copy of this folder with data/ and evaluation.py as
in the [spectral study](../spectrum/README.md). Use Python 3.12,
NumPy, SciPy, pandas, pyarrow, g++ and OpenMP. Run
`bash run.sh replay` for the archived fits or `bash run.sh train` in
a separate scratch copy to refit. The runner writes local result files.
The main archive holds 21 validation-selected fits. Two additional
static-only checkpoints have separate names. The archived [pilot
statistics](evidence.tsv) use a training-only gradient pass.
[Tests](test_polish.py) check the scanner, differentiation on both
sides of the TV cap, KL bounds, proximal update and checkpoint.
Rounding differences can alter optimisation trajectories across builds.
No raw input, expression label or per-sequence prediction is included.

The exclusion script extends the cohort reconstruction on
[dream-spectrum-assay-scale](https://github.com/jutaipal/self-abstracting-networks/blob/306038a02cddb5af6b6079cf5cf116f654be7e34/benchmarks/dream/scale/spectrum_assay/cohorts.py).
The next useful comparison is a longer 20% versus unrestricted fit
with the stronger positional readout, watching whether drift helps
new data once validation loss has flattened.
