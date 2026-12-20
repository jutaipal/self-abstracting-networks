# When should a network add a feature instead of moving an existing one?

20 December 2026 · [Theory](THEORY.md) · [Protocol](PROTOCOL.md) · [Follow-up design](FOLLOWUP.md) · [Results](RESULTS.md) · [30-seed Linux replication](LARGER_801_830.md) · [Suggested main text](MAIN_TEXT.md)

## Can a feature earn its place by improving prediction?

[Predictive deletion and Linux runner](credit/README.md) · On 16 fresh synthetic seeds with rare activations at 48:1, conditional shrinkage lowered clean MSE by 69% compared with the previous staged model. At 120:1 the penalty sometimes silenced real weak effects. The value of repeated feedback remains open.

## Does better prediction reveal the hidden effects?

[60-seed Linux results, figure and raw data](linux_analysis/README.md) · In the rare 48:1 case, staged fitting with inhibition and shrinkage cut clean MSE by 55%. At 120:1 with high overlap and 256 examples, R² reached 0.99978 while decoy responses still outweighed the hidden signal. Joint fitting with inhibition performed better in the primary case.

[The larger masking benchmark](FOG.md) learns the output profiles and tests three hidden weak components among 42 decoys. [Linux search](linux_fog.sh) · [30-seed results](fog_means.tsv) · [Paired contrasts](fog_paired.tsv). The staged model helped rare responses. Overall intervention skill still failed at extreme masking despite high predictive R².

## Can a weak shoulder survive repeated updates?

[Learned inhibition](INHIBITION.md) uses a differentiable estimate of how easily another feature could compensate for a soft reduction of the current one. [Trajectories](inhibition.svg) · [Matrix code](inhibition.py) · [Results](inhibition_run.tsv). The new gate training and its tests use SciPy in addition to NumPy. The earlier experiments below still run on NumPy alone.

## Can a feature split, move or share a detector?

[Competitive matrix routing](ROUTING.md) uses recurrent matrix products and rectification to revise the connections to a local detector bank. [Figure](routes.svg) · [Code](routing.py) · [Test results](routing_run.tsv). The controlled tests use supplied output signatures and synthetic profiles. The original fixed-width and one-addition experiments follow below.

## Objectives

Autoseed supplies distinct motifs. Their responses can overlap, so an
orthogonality penalty could erase real structure. When a strong feature
is slightly wrong, fitting its residual can draw another detector away
from a weaker feature. Can we identify that competition and offer the
network a better way to spend its capacity?

1. **Preserve useful distinctions.** Measure overlap in the response
   matrix and track motion from each original direction. Check functional
   effects independently of whether a detector retains its name.
2. **Let the graph propose a change.** Use the co-activation of inputs
   with residual error to propose a new feature or a nearby variant.
   Refit all features together. Retain the old graph if held-out evidence
   for the edit is weak.
3. **Test generality.** Use identical operations for supplied and learned
   features. Compare against extra capacity from the outset. Eventually
   repeat on independently measured expression and a non-sequence task.

The present implementation handles one reversible addition. It works
on score matrices. It does not scan sequences, modify PWM columns or
infer a biological mechanism from an activation pattern.

## Run from a fresh checkout

Only Python and NumPy are required. Tested with Python 3.12.16 and
NumPy 2.3.5 on CPU. From this directory run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest -v
python confirm.py --out replay.tsv
python summary.py replay.tsv
```

On the same software stack, compare the replay with the saved run using
`cmp confirmation.tsv replay.tsv`. Small numerical differences between
linear algebra libraries can change the optimisation path. For a larger
independent run on Linux or the Mac use

```sh
python confirm.py --first 801 --seeds 30 --n 1536 --out larger.tsv
python summary.py larger.tsv
```

Outputs are created exclusively so previous results cannot be overwritten.
To reproduce the original pilot, run `python pilot.py` and compare
`run.tsv` with `results.tsv`. Run `followup.py` in a new empty working
directory using its absolute script path because it creates
`replication.tsv`. Run `python summary.py` here to summarise all three
committed datasets.

## Use your own matrices

Each row is one example. X contains d numeric score channels, including
the k original motif scores in the first k columns. Other columns may
contain additional learned feature scores. Y contains continuous
readouts for the same examples across contexts. All entries must be
finite. The same function accepts any d by k starting directions.

```python
import numpy as np
from discovery import discover

# Supply independent splits and the number k of trusted starting features.
anchors = np.eye(X_train.shape[1])[:, :k]
model = discover(X_train, Y_train, anchors, (X_select, Y_select),
                 mode="fixed", conditional=False)
prediction = model.predict(X_test)
print(model.added, model.gain)
```

For the predeclared confirmation comparison set `conditional=True`.
The simpler score above performed similarly. Use `mode="adaptive"`
when a nearest-anchor guarantee is essential and the anchors are distinct.
Only the adaptive cap guarantees separation for arbitrarily close anchors.
With the fixed cap inspect the initial gaps first.

Discover motifs and fit preprocessing on training data alone unless the
priors come from independent experiments. Group homologues, overlapping
regions, replicates and derived controls before splitting. Keep contexts
for each example together. The code assumes independent selection rows.
For correlated replicates use independent group means or adapt the
acceptance rule before use. Never select a new edit on the test set.

The dense local solver is intended for small experiments. Start with a
small number of channels. With only the original motif scores it can learn
new nonlinear combinations, but it cannot recover distinctions already
lost during scoring. A future PWM experiment should supply local score
changes from independent motif variants and explicitly check alignment,
strand and positional overlap.

## Code map

- [revision.py](revision.py) fits overlapping channels and screens additions.
- [discovery.py](discovery.py) constructs candidates from training residuals.
- [pilot.py](pilot.py) defines the generator and favourable candidate controls.
- [followup.py](followup.py) and [confirm.py](confirm.py) remove the supplied bank.
- [test_revision.py](test_revision.py) checks the algebra and repeated runs.
- [summary.py](summary.py) reports paired changes across seeds.
