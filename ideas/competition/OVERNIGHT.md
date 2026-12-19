# Can a coordinated edit preserve an exception that deeper layers lose?

The [exact example](WORMHOLE.md) starts from a known obstruction. This experiment trains ordinary networks from random initial weights. An early layer may still encode a useful distinction even if later layers have almost discarded it. Can we detect the distinction and carry it forward using neurons already present in the network?

## Run on Linux

Use an environment with Python 3.10+, NumPy and CUDA-enabled PyTorch. The [standalone runner](wormhole.py) downloads no data. From this directory run

```bash
python -u wormhole.py --device cuda --smoke &&
python -u wormhole.py --device cuda --hours 4 --out rtx3060
```

The smoke check runs one tiny trial in `wormhole_smoke`. It does not enter the experiment. The full job prints progress, commits each complete four-arm comparison to a separate JSON file and refreshes `rtx3060/morning.zip` after the first trial, approximately every five minutes and on exit. Upload just that ZIP. Keep the output directory locally to resume.

- Ctrl-C once finishes the current comparison. A second Ctrl-C discards the incomplete comparison. The budget is checked between comparisons, so a run can finish a little late.
- Repeat the full command for **another** four hours. Use `--max-blocks 1` to add only one full trial. Keep the code, device, seed and software versions the same for a given output directory.
- To rebuild an archive without training, use `python wormhole.py --report-only --out rtx3060`.
- For an independent replication on Apple Silicon use `python -u wormhole.py --device mps --first 210001 --hours 4 --out mac`. Keep devices separate in analysis. For a CPU check use `--device cpu` and a separate directory. These commands use one CPU thread for numerical libraries.
- Run `python -m unittest -v test_wormhole` from this directory for the [algebra and data tests](test_wormhole.py). CPU tests do not certify a local accelerator installation.

## Paired design

One seed visits all 12 combinations of 1,024 or 4,096 training states, 2, 4 or 8 hidden layers and ID scale 3 or 10, in a shuffled order. Each layer has 128 ReLUs. Seeds start at 110001. Comparisons within a trial share the same trained weights and data. State lists, ID vectors and rotations are paired across depths and scales for a given seed and sample size. The same integer seed groups all conditions in a cycle.

As in the [small task](README.md), the true response is

$$
y = 2(A-1/4)-3(B-1/16).
$$

The first two bits must both be positive for $A$, and the first four for $B$. Every test set has exactly one exception in sixteen states. The training states contain every bit vector of positive parity, the test states every vector of negative parity. There are 11 or 13 bits. Dense Gaussian identity codes fill the remaining coordinates of a 128-dimensional vector. Centre them and scale by the inverse square root of their dimension before applying the ID scale. Mix the signal and code with an orthogonal rotation. This changes the original one-hot identity task, so the larger study tests transfer to dense distractors.

Train on one identity per state for 256 full-batch Adam steps at .004. Then introduce two new label-preserving assignments of identities to the same states and train on all three views together. The third reassignment supplies a validation view. These views carry information about which features should be invariant. Validation shares the training states. The test uses unseen states and two independent permutations of familiar identities. Test labels enter scoring only.

## Finding a distinction and crossing the layers

At the end of pretraining, fit one linear correction per layer to the error on the three training views. Ridge strength is .02 times mean centred column energy, with an unpenalised intercept. Choose the **earlier** layer with lowest validation error among all hidden layers except the last. Flag the trial if that probe beats both the unchanged model and a last-layer probe on validation. Run every arm even in unflagged trials. This lets us measure whether the proposed diagnostic actually separates successes from failures.

For the coordinated edit, choose two units in **each** hidden layer after the selected one. Take the smallest products of RMS activation and outgoing weight norm. Isolate these units, recompute the resulting error, then fit a fresh ridge correction $z = H_s v + b$ to that error. Use the first pair to compute the positive and negative parts of $z$. Copy both along the remaining pairs. Give the final pair readout weights $+1$ and $-1$. At step zero,

$$
f_{\mathrm{route}}(x)= f_{\mathrm{isolated}}(x) + \mathrm{ReLU}(z)-\mathrm{ReLU}(-z)
= f_{\mathrm{isolated}}(x)+z.
$$

This identity is exact in real arithmetic. Removing the existing channels can damage the original prediction. Every comparison includes this cost. All weights subsequently remain trainable.

| Arm | Change before resuming Adam |
|---|---|
| `adam` | Keep the pretrained weights |
| `last` | Fold the last-layer ridge correction into the output weights and bias |
| `sham` | Reuse the same pairs but permute the fitted source weights and recenter the intercept |
| `route` | Install the fitted signed correction across the selected layers |

All arms have identical parameter counts and fresh Adam moments. Vary the arm order by seed and score at 0, 8, 32, 128 and 512 full-batch updates at .002. The sham preserves coefficient norm and routing cost, but can change response variance. The comparison matches training steps. The edit also incurs diagnostic and setup time.

## What to compare

Use paired **Adam minus route test MSE at 32 steps** to measure early benefit. Report the same comparison at 512 steps to distinguish an early advantage from a persistent one. Positive favours the route. Check the final-layer and sham controls and the error on the rare subset. A smaller average error accompanied by a larger rare error needs separate reporting. Estimate uncertainty by resampling whole seeds within each design, preserving the matched arms. For comparisons across conditions use complete cycles. The final time-limited cycle may be incomplete.

Investigate whether the validation probe gain predicts improvement within each design. Compare with chain coverage and sensitivity. Separate one-hop routes from those crossing multiple hidden layers. This is exploratory. A good residual predictor may exploit an easier readout even when standard optimisation can also recover. The findings cannot establish impossibility of escape.

| Archive item | Meaning |
|---|---|
| `manifest.json`, `wormhole.py` | Software, device, seed range start, script digest and exact source |
| `trials.tsv` | Source layer, number of later hidden layers, probe gains, flag, training and conflict errors, sensitivities and timings |
| `probes.tsv` | Training and validation MSE after each frozen probe, gradient sensitivity and chain coverage from layer one |
| `pairs.tsv` | Mean best binary gate correlation and centred linear kernel alignment between each pair of layers |
| `results.tsv` | Paired trajectory including train, validation, test, exception and non-exception MSE, relative fitted rule gains and cumulative training time per arm |
| `summary.tsv` | Mean paired differences and win fractions grouped by design and training step |

A firing chain requires Pearson correlation above .5 between active gates at each adjacent hop. Compute correlations and alignment on an evenly spaced subset of at most 2,048 rows of the three views. For sensitivity, centre the selected probe prediction on the three views and normalise it to a unit vector $q$ (floor $10^{-12}$). If $J_i$ is the Jacobian of the unedited predictions with respect to layer $i$ weights and biases, record $\|J_i^\top q\|^2$. This measures first-order access to the direction. The output head is reported separately. Raw values depend on parametrisation and sample size. Relative rule gains are least-squares slopes on the two centred indicators divided by their true slopes of 2 and −3. A gain of one matches the corresponding teacher coefficient.
