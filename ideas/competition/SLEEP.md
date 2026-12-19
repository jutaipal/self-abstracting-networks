# Does temporarily increasing feedback during replay help?

**A stable waking circuit forgets a temporary change of gain once it settles, unless something else stores the change.** In a synthetic replay experiment, raising feedback and updating a readout helped the rare examples but increased overall error. Simply replaying the rare examples twice was better on both calibrated measures.

## A stability bound and a memory constraint

Take the dominant left singular vector $u$ of the positive H1–H4 binary gate correlation block from the [four-layer network](CIRCULAR.md), orient it nonnegative and normalise to unit length. This gives a common direction in H1. Each example has a fixed first-layer input $z$. Repeatedly add a shift along $u$ and measure the resulting activity along the same direction. Centre using the mean score $m$ on training views at zero shift.

$$
s_{t+1}=\operatorname{clip}_{[-L,L]}\big(\gamma(u^T[z+s_t u]_+-m)\big).
$$

This is one local recurrent mode inferred from a deep correlation matrix. It does not simulate a whole brain or a physiological sleep stage. Use $L$ equal to three training standard deviations of the score. In the uncapped comparison remove clipping entirely.

ReLU and clipping are 1-Lipschitz. The change in response to two shifts is bounded by $|\gamma|\|u\|_2^2|s-s'|=|\gamma||s-s'|$. Thus $|\gamma|<1$ guarantees convergence to a unique fixed point. With fixed gates, the local slope before clipping is $\gamma\sum_{i\text{ active}}u_i^2$. Gates can reduce the effective loop gain. A gain above one does not universally imply divergence. In the all-active region a positive slope above one can cause runaway amplification. A leaky interpolation with step $0<\eta\leq1$ replaces slope $c$ by $1-\eta+\eta c$, still greater than one when $c>1$. Clipping bounds amplitude without guaranteeing fast settling.

After any two bounded replay histories, restoring waking gain .5 for $k$ steps makes their shift difference at most $2L\,2^{-k}$ on the same input. A permanent change requires storage outside that contracting state, for example a weight update, a persistent input or another state variable. The proof does not apply to multistable waking dynamics.

## Dynamics on 48 trained networks

Use 12 seeds (9951–9962) paired across four ID scales. Pretrain as in [deep.py](deep.py). The two additional identity assignments supply counterexamples during offline replay. Settle at gain .5 for 48 steps, apply the temporary gain for 64 steps on the three training views, then restore .5 for 48 steps. Test examples only see the waking gain. Every fit uses the capped version. Uncapped dynamics are diagnostic.

| Temporary gain | Networks with at least one final shift above 100 times the cap in magnitude, uncapped | Mean fraction of training views at the cap, bounded |
|---|---:|---:|
| .5 | 0/48 | 0.08% |
| .9 | 0/48 | 17.45% |
| 1.1 | 48/48 | 25.11% |
| 1.5 | 48/48 | 41.10% |

With unchanged weights the maximum absolute difference between restored and initial waking predictions on the replayed inputs was below $8\times10^{-15}$. At gain 1.5, 47/48 bounded networks still had some shifts changing by more than $10^{-6}L$ at step 64. These are finite-duration interventions.

## Where does the improvement come from?

We tried three ways to store a change. Fit each correction by centred ridge regression with penalty .02 times mean column energy.

- **Copy** fits a waking readout correction to reproduce the temporary predictions, without replay labels. Raising gain from .5 to 1.5 worsened test MSE from .5923 to .7477.
- **Replay** fits a correction to labelled residuals using temporary final-layer activations. Add its coefficients and intercept to the readout, then evaluate on waking activations. Changing gain from .5 to 1.5 reduced rare MSE from 1.5687 to 1.2800 but raised overall MSE from .4306 to .4598.
- **Transfer** uses the corrected temporary predictions as targets for a new waking correction. The same comparison gave rare MSE 1.5671 to 1.5381 and overall MSE .4307 to .4324. The weaker effect suggests that fitting and testing the same weights in different activation distributions matters.

[Implementation](sleep.py) · [Raw results](sleep.tsv) · [Stability](sleep_stability.tsv) · [Paired differences](sleep_summary.tsv)

## Controls on 64 fresh networks

Use 16 fresh seeds (10001–10016) across the four scales. Apply the supervised replay rule above. For the shuffled control permute the mode's coordinates and recompute its centring and cap for replay only. For the weighted comparison keep waking gain and duplicate the least frequent labelled class once. That control uses explicit knowledge of which examples count as rare. Fit one affine output calibration per arm on the separate validation view before testing on unseen states.

| Replay condition | Overall MSE | Rare MSE |
|---|---:|---:|
| Waking gain .5 | .41109 | 1.41101 |
| Increased gain .9 | .42140 | 1.34948 |
| Capped gain 1.5 | .42542 | 1.34261 |
| Shuffled mode at 1.5 | .41728 | 1.54495 |
| Rare cases replayed twice at .5 | .41691 | 1.28906 |

The 1.5 versus .5 rare-error reduction was .06839 [95% interval .02809, .11019], with an overall cost of .01433 [.00920, .01982]. Comparing 1.5 with .9, the extra rare improvement was .00687 [−.02174, .02982]. **There is no clear evidence that crossing the contraction bound helped.** The aggregate effect varies by ID strength. At scale 1 the increase actually worsened rare error. The control data include raw and calibrated outcomes. Intervals use 10,000 bootstrap draws of paired seeds, keeping all four scales together. Comparisons are exploratory.

In mice, [Aime et al., Science 2022](https://doi.org/10.1126/science.abk2734) describe a shift toward dendritic disinhibition with somatic inhibition in prefrontal pyramidal cells during REM sleep. That makes a selective release of local plasticity worth testing. It does not establish a scalar gain change or an optimisation mechanism. A useful next distinction is whether a circuit can identify which exceptions to replay from its own errors, without being told the rare class.

[Fresh controls](sleep_controls.py) · [Raw scores](sleep_controls.tsv) · [Intervals](sleep_control_summary.tsv) · [Tests](test_sleep.py)

Run from this directory with the [same dependencies](CIRCULAR.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python sleep.py
python sleep_summary.py
python sleep_controls.py
python sleep_control_summary.py
python -m unittest -v test_sleep test_circular test_competition test_depth test_wormhole
```
