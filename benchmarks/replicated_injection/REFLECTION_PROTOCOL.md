# Robust confirmation on the January update

The [new multitask solver](https://github.com/jutaipal/self-abstracting-networks/blob/0b7a194eb8fcb4f48926eaafa1933165780c72cd/san/lang/multitask_eb.py) appeared during this study. Its generator deliberately balances signs, supplies the only product and tests **noiseless** responses. Keep its R² separate from the earlier v0.5 noisy R². This is a stress test, not a causal ablation of one line of code. Use the original loader and solver without edits. Seeds 90200–90207 are exploratory only. Replay historical seeds 0–4 separately. Score fresh panels from reflection_trial.py. All 4,224 fresh task RNG seeds are distinct.

Compare the native robust solver with first-round proposals using the sibling's weighted split-half score, six-slot limit and 3.6 threshold. For the extension freeze training weights, univariate slopes, shrinkage and intercept on training. Use raw or clipped independent confirmation, plus an unweighted quadratic training-screen ablation. This changes the refit and stopping policy as well as admission. A joint fit and sequential search may be stronger off the near-orthogonal panel. Both assays share the same 600/300/600 budgets per task.

## Reflection test

For a frozen direction g compute $b_i=g_i\psi(y_i)$ on independent confirmation units, with odd clipping function $\psi$ and a per-task cap equal to twice the training median absolute label, or identity. Under the complete null require independent sign invariance conditional on design and training. In the benchmark the zero centre is supplied. The family can have arbitrary magnitudes, including input-dependent noise and dependent spike counts. Conditional on the magnitudes within a candidate, its sum has the random-sign distribution. The product of moment generating functions is bounded by $\exp(t^2\sum_i b_i^2/2)$ since $\cosh(x)\le \exp(x^2/2)$. Optimising the upper-tail bound over nonnegative t gives

$$p=\exp\left[-\frac{\max(0,\sum_i b_i)^2}{2\sum_i b_i^2}\right].$$

Set p to one for a zero vector. Allocate .05 by normalised inverse squared ranks, frozen on training. Whole blocks, not their correlated members, must be the independently flippable units. This is a **complete null** association test, not a risk bound or a test of zero mean without symmetry.

On 48 new balanced 0.35× panels, compare exact recovery of split plus clipping against the native solver. Also examine 0.35× outliers, unequal variance and combined noise, 0.6× combined, and 128 each of the two symmetric nulls. For a deliberate counterexample take 32 panels with noise sign(x0) times a variable equal to −1 with probability .95 and +19 otherwise, plus centred noise. Its conditional mean is zero but its median depends on x0. This violates the premise and should expose the difference between testing a mean and exploiting robust association. Preserve failures even if all other cases pass.
