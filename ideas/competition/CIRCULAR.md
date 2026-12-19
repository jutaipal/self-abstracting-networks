# Does a feedback loop suffice to cross a wormhole?

[Follow-up on damping and temporary release during replay](SLEEP.md)

**The answer depends on where the distinction disappeared.** A return signal can open gates that still receive different inputs. A backward connection alone cannot reconstruct a distinction erased at every input to the recurrent computation. This is a statement about frozen dynamics. Learning can change what enters the circuit.

## Two networks that look identical when we record firing

Use the common signal $g$ and rare centred contrast $d$ in the [original four-layer example](WORMHOLE.md). Let $g$ be 1 or 2 on active cases and 0 otherwise, with $|d|<g$ on active cases and $g^T d=0$. Compare two possible preactivations of the first layer.

| State | Before ReLU | After ReLU |
|---|---|---|
| Projection discarded the distinction | $(g,-g,-g)$ | $(g,0,0)$ |
| Threshold hid the distinction | $(g,d-g,-d-g)$ | $(g,0,0)$ |

Three identity layers preserve both active and silent units. **Every firing and co-firing matrix is identical.** The desired output is $g u^T - 0.8 d v^T$ in orthogonal common and contrast directions. Initially both networks predict $g u^T$.

Use the same unlabeled rule to derive a feedback matrix in both cases. Take the leading right singular vector $a$ of the final hidden activations $H$, oriented to give a nonnegative common score $s=Ha$. Let $Z$ be the first-layer preactivations. Predict each input drive from the common score, then compensate only its negative part.

$$
b = (s^T Z)/(s^T s),\qquad F=a[-b]_+,\qquad H_1'= [Z+HF]_+ .
$$

Here $s=g$, $b=(1,-1,-1)$ and $HF=(0,g,g)$ on every row. In the gated example the new pair is $([d]_+,[-d]_+)$. Their difference is exactly $d$. In the projected example both remain zero. A readout with known gain −0.8 gives the following mean squared vector errors.

| Intervention | Projected | Gated |
|---|---:|---:|
| No feedback | .0046875 | .0046875 |
| Return at half gain | .0046875 | .0046875 |
| Return at fitted gain | .0046875 | < 10⁻²⁵ |
| Return at 1.5 times fitted gain | .0046875 | .0046875 |
| Local correction from H1 | .0046875 | < 10⁻²⁵ |

The exact solution persists over four returns because $g$ stays fixed. The local control succeeds too. No deep loop is necessary here. At 1.5 times gain the recovered difference doubles, which is as bad for this fixed readout as losing it. [Tests](test_circular.py) also fit the gain from zero and transfer it to larger, unseen $g$. The constructed example deliberately makes the hidden difference and common mode easy to separate. [Code](release.py) · [All interventions](controlled.tsv)

### Why a pure return path can fail

Suppose every external input to an iterative circuit is a function of $E(x)$, with state initialised identically for inputs sharing $E$. If $E(x)=E(x')$, then $h_{t+1}=T_t(h_t,E(x))$ yields identical states by induction for every number of steps. Distinct targets on the pair cannot both be predicted. This covers any deterministic recurrent topology under these assumptions. It excludes a fresh input path, a sample-specific initial state and weight changes. In the gated construction $Z$ remains available on every pass, so equality after ReLU does not imply equality of all inputs to the circuit.

Even a surviving weak direction can have the wrong sign. With fixed gates and an isolated scalar mode, let $r_0=0$ and $r_{t+1}=a d+c r_t$, where $a>0$ and $|c|<1$. For $t>0$, $r_t/d=a(1-c^t)/(1-c)$ is positive whenever $d$ is nonzero. Stable scalar recurrence can amplify or attenuate that gain but cannot reverse it. Mixing modes or changing gates lies outside this proof.

## Can feedback help learning escape the original obstruction?

Repeat the [original 32 perturbed initialisations](sign.py). All four forward matrices are trainable. Add a fixed matrix carrying the output back to the first preactivation and differentiate through the unrolled passes. Return matrices have Frobenius norm .25. Test both signs of the common projector and the contrast projector, plus random matrices with one or three returns. Success requires the fitted contrast slope to reach −.4 on the way to −.8.

- At 128 Adam updates every feedback arm scored **0/32**, as did ordinary Adam. The coordinated forward edit plus Adam scored **32/32**.
- At 256 steps, ordinary Adam and each contrast return scored 1/32. The other feedback variants scored zero.
- The original longer experiment reached 32/32 with 4,096 Adam steps. The perturbed case demonstrates a short training horizon limitation. The impossibility proof above only applies if the relevant inputs remain indistinguishable.

[Implementation](feedback_sign.py) · [Per-seed measurements](feedback_sign.tsv)

## Ordinary four-layer networks

Reuse the [rule versus ID task](README.md) and the 80 pretrained starts from [deep.py](deep.py). Each of 20 seeds is paired across ID scales 1, 3, 5 and 10. After 128 Adam updates, reveal two additional label-preserving identity assignments of the training states. A third assignment of these states is reserved for validation. Final evaluation uses unseen parity states with eight tag permutations. Feedback enters the first preactivation, which still receives its original input on each pass.

Freeze a return map derived from the three training views. The main long return uses the positive part of the cross-layer Pearson matrix of binary firing gates, from H4 to H1. The adjacent variant returns from H2. The signed variant keeps negative correlations. The rank-one variant retains the first singular component of the positive matrix. Shuffle permutes source rows. Normalise each of these messages to 15% of the initial first-layer preactivation RMS on the three views. The tonic control uses the mean long message. The inhibitory correction from the constructed example uses its own estimated magnitude.

All arms start from the same forward weights. Optimise with fresh Adam moments at .002. Fixed feedback adds storage and each pass costs extra computation. We compare equal update counts and also run the feedforward baseline for 512 steps. Test error is scalar MSE here, so its scale differs from the vector example.

| Return | Frozen | 32 steps | 256 steps | Cut after 256 |
|---|---:|---:|---:|---:|
| None | .55861 | .31575 | .30658 | .30658 |
| Adjacent | .60889 | .31655 | .30797 | .32789 |
| Long | .62126 | .32229 | .31039 | .33090 |
| Long, no gradient through first pass | .62126 | .32268 | .31350 | .33296 |
| Signed | .62232 | .32873 | .31791 | .33678 |
| Rank one | .60526 | .31686 | .30484 | .33708 |
| Shuffled | .58564 | .31415 | .30394 | .31819 |
| Tonic | .57445 | .31236 | .30410 | .30704 |
| Compensate predicted inhibition | .56235 | .31692 | .30922 | .30999 |

Ordinary Adam after 512 steps scored .30627. Long feedback won 26/80 comparisons at 256 steps. Its mean error rose by .00381, with a paired 95% bootstrap interval of [.00046, .00701] for that increase. Rank one gained .00175 with interval [−.00151, .00472]. The fixed rank-one model depended on its return signal after training. Cutting it increased error above ordinary Adam. Dependence on a loop does not establish that it discovered a better forward representation.

[Training code](circular.py) · [Trajectories](circular.tsv) · [Release controls](release.tsv) · [Frozen sweeps](circular_frozen.tsv) · [Summary](circular_summary.tsv)

## Select the return on validation data

A different pattern emerged in the frozen sweep. Choose the lowest validation MSE for each network among the original prediction and 44 alternatives. For the five activity-dependent matrices above try gains −.15, .05, .15 and .30 and either one or three returns. For the average message try each gain once. Across the initial 80 starts, mean test MSE fell from .55861 to .51097. Validation supplies labels for selecting the map. During inference the selected map is fixed for all examples, with no access to the test labels.

Repeat on **32 fresh seeds (9701–9732), four scales each**. These 128 networks share the original data generator and architecture. The second column below permits changes to the hidden activations alone. In the third column every candidate first receives its own affine output calibration $a f(x)+b$ fitted to validation labels, then the candidate with lowest validation error is selected. All scores are on the unseen-state test set.

| Candidate family | Raw test MSE | Calibrated test MSE | Calibrated rare MSE |
|---|---:|---:|---:|
| No return | .57730 | .44717 | 1.34202 |
| One return allowed | .52867 | .43558 | 1.39481 |
| One or three returns allowed | .52903 | .42940 | 1.42242 |
| Permuted source rows | .54197 | .43314 | 1.41876 |
| Local approximation in H1 | .53491 | .42569 | 1.44046 |

For the local control, predict each return message by least squares from the original H1 and an intercept on the training views. Apply that fixed affine transformation to the current H1 on each iteration. The circuit still has local recurrence but no dependence on deep activity at inference. The shuffled control re-permutes the source rows and matches the original message RMS. Each family includes the option to abstain and a fixed bias option. These are comparisons between **selection procedures**, with different effective numbers of unique choices. The advantage from allowing three passes could partly reflect more choices.

The selected feedback family improved average error over affine calibration alone by .01777 [95% interval .01404, .02165] but **raised rare-case error** by .08040 [.04407, .11805]. Local feedback beat the full family on average by .00370 [.00209, .00533]. The overall gain was concentrated at intermediate ID scales. Calibrating only after selecting the raw winner gave .44532. Regression on the last layer using the labelled training views, a separate control, reached .44993.

[Fresh comparison](choose_feedback.py) · [Selections](choice.tsv) · [Paired estimates](choice_summary.tsv) · [Calibration](calibrated.py) · [Per-run estimates](calibrated.tsv) · [Calibration summary](calibrated_summary.tsv)

## Protecting the exception

In a follow-up on these same seeds, discard any candidate whose calibrated error on the rare validation class exceeds that of calibration alone. Keep the baseline as an option. This task has three exact target values and the least frequent class identifies all eight exceptions among the 128 validation states. This uses supervision and knowledge of how to identify the exception. It does not solve unsupervised rare-feature discovery.

| Selected model | Overall MSE | MSE on exceptions |
|---|---:|---:|
| Affine output calibration | .44717 | 1.34202 |
| Feedback with rare check, one or three returns | .44033 | 1.32560 |
| Local with rare check, one or three updates | .43772 | 1.32784 |
| Local with rare check, one update | .44035 | 1.32402 |

The rare-case gain interval for feedback was [−.00130, .03600]. The one-update local variant gave [.00170, .03664] on these development seeds. We selected the latter for a separate replication because of its simplicity. These are exploratory intervals without adjustment for multiple comparisons.

The single local variant can be written as a feedforward computation at inference. Fit an affine predictor of the first return message from $H_1$ on the training views. Write $Z=XW_1+b_1$ and replace the first hidden representation by

$$
H'_1=[Z+[Z]_+ A+c]_+ .
$$

The deeper network informs the fit of $A,c$ in the mechanisms with deep sources. At prediction time this formula has no deep-to-shallow path and requires no fixed-point iteration. It adds a local transformation and uses an additional nonlinear evaluation. A frozen loop unrolled a finite number of times is itself a tied feedforward computation. The empirical question is whether deeper contextual messages or more iterations add predictive value.

[Validation check](guard.py) · [Selections](guard.tsv) · [Intervals](guard_summary.tsv)

## Independent replication

The primary comparison uses a single local correction with the validation check against output calibration alone. Seeds 9801–9832 each have four ID scales. All choices are made using the same validation protocol as above.

The one-update local variant lowered overall MSE from .44183 to .43600, a paired gain of .00584 [.00406, .00763]. Its rare-case MSE changed from 1.39238 to 1.38833, a gain of .00405 [−.00795, .01629]. **The small average improvement replicated. A rare-case advantage remains unproven.** The policy abstained in 31 of 128 runs. Without the rare check the local update lowered average error further to .42654 but raised rare error to 1.49438.

[Replication](replicate.py) · [All policies](replicate.tsv) · [Paired estimates](replicate_summary.tsv)

## Scope and reproduction

These are synthetic CPU experiments. The anatomy motivates testing feedback. For example, [Fişek et al., Nature 2023](https://doi.org/10.1038/s41586-023-06007-6) observed nonlinear dendritic integration of feedback in mouse visual cortex. Neither these simulations nor that anatomical and physiological observation establish a mechanism for escaping optimisation barriers in brains.

The comparisons use 10,000 paired bootstrap draws of whole seeds, keeping all four ID scales together. They describe variation across initialisations and task draws under this particular generator. They do not represent uncertainty over tasks, architectures or the choice of recurrence. Frozen gain selection, output calibration and the exception check use the same validation examples. Test states are disjoint from all fits. Later analyses were motivated by earlier scores. Only the final replication uses fresh seeds after choosing the exception check.

Use Python with NumPy, pandas, SciPy and PyTorch. Run in this directory. Earlier result tables from [the depth experiment](WORMHOLE.md) are used to cross-check ordinary Adam.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v test_circular test_competition test_depth test_wormhole
python feedback_sign.py
python circular.py --workers 6
python release.py --workers 3
python circular_summary.py
python choose_feedback.py
python choice_summary.py
python calibrated.py
python guard.py
python guard_summary.py
python replicate.py
```

The [separate larger CUDA runner](OVERNIGHT.md) is unchanged and tests forward rewiring. This file reports the feedback rerun on the four-layer benchmark and the two-channel examples.
