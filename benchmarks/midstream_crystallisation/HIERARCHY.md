# Can a hierarchy transfer beyond familiar items?

[Native flow follow-up](NATIVE_FLOW.md). The main finding is a repeatable reversal in model ranking. Across three disjoint cohorts the equally weighted nonlinear hierarchy beat a linear encoder on unseen pairs of familiar items in 56/56 worlds. The linear encoder won on pairs of entirely new items in 51/56. Even though the simulator is nonlinear, more flexibility can fit the familiar identities better without learning a more transferable rule.

## Choosing a model with the same label budget

After seeing the reversal in the first two cohorts we ran [a fresh test](hierarchy_validation.py) at step 1778 on seeds 90601–90624. Each world compares the same two equal-weight fits using two alternative sets of 512 noisy validation labels. The first holds out combinations of training identities. The second uses the same mask on new independent descriptors for both sides. New validation items and new test items are disjoint. A separate set of identities can cost more to collect even with identical label counts.

| Selection rule | Chose nonlinear | Familiar pair RMSE | Wrong choices for familiar | New item RMSE | Wrong choices for new |
|---|---:|---:|---:|---:|---:|
| Validate on familiar items | 24/24 | .190 | 0/24 | .470 | 21/24 |
| Validate on new items | 2/24 | .227 | 22/24 | .420 | 3/24 |

A wrong choice means the other model had lower test RMSE on that world's indicated endpoint. Selection used validation MSE only. Switching validation populations changed new-item RMSE by −.050 (paired 95% interval −.070 to −.028) and familiar-pair RMSE by +.037 (+.030 to +.044). Always choosing linear reached .420 for new items. There is no demonstrated advantage over that fixed rule here. The lesson is to keep separate validation ladders for the two uses. Report both, and specify how often new identities matter before combining them. [Raw choices](hierarchy/validation.tsv) use 0 for linear and 1 for nonlinear. [Verification](hierarchy/validation.log) includes baseline replay and paired results.

## Hierarchical wiring

The original [eight-context benchmark](SCALE8.md) gave each identity free factors. Here independent four-dimensional input descriptors feed a learned six-unit tanh encoder for each context and side. A single shared 6 × 2 projection maps every encoder to the two factors used in the final dot product. The linear control goes directly from descriptors to two factors per context and side. This changes the task, so absolute errors are not comparable to SCALE8. Context membership, common rank and the use of a dot product are supplied. Generalisation here means new items in familiar contexts. No claim of new-context discovery, deep recursive abstraction or transfer to PWM500.

[First screen](hierarchy.py), seeds 90101–90116. Mean RMSE on previously unseen cross-context pairs at 1778.

| Model | Familiar items | Both items new |
|---|---:|---:|
| Linear, equal weights | .233 | .397 |
| Hierarchy, local emphasis | .350 | .600 |
| Hierarchy, equal weights | .188 | .460 |
| Equal early then local | .210 | .484 |
| Cross-example gradient to shared projection only | .540 | .690 |
| Cross-example gradient to local encoders only | .212 | .498 |
| Alternating gradient wave | .205 | .452 |
| Randomly switch gradient direction | .207 | .462 |
| Tied feedback | .210 | .489 |
| Feedback from 316 | .209 | .477 |
| Pulsed feedback | .210 | .485 |

- During the first 1000 updates of the early arms, gradient routing controls which layer learns from cross-context pairs. Within-context gradients always update both. A sinusoid with period 200 applies opposite multipliers 1 ± sin to the two cross gradients. The random control assigns twice the gradient to one layer every ten steps. These are learning signals, distinct from explicit recurrent feedback. All early arms release to ordinary full gradients and 4:1 local emphasis at step 1000.
- Blocking cross-context corrections to the local encoders hurt all 16 worlds. Alternating gradients beat simultaneous updates with the same release schedule for new items in 15/16 (−.032, interval −.045 to −.019). Against equal weighting throughout, the difference was −.008 (−.022 to +.005). A general benefit from waves is unproven.
- For preactivation A and shared projection Q, tied feedback replaces tanh(A) by tanh(A + α tanh(A) Q Qᵀ) before the final projection. Gradients propagate through every use of Q. Gain .4 is active throughout the early phase, inserted at 316, or modulated from 0 to .8 by a sine. None showed a clear advantage over the corresponding early schedule. Tying the two directions is only one design.
- [Trajectory means](hierarchy/means.tsv) expose late overfitting. For the equal-weight hierarchy new-item error went from .413 at 316 to .460 at 1778 while familiar-pair error fell from .202 to .188. These are descriptive test checkpoints, not a rule for selecting epochs. [Contrasts](hierarchy/contrasts.tsv) and [raw scores](hierarchy/shared.tsv) include paired baselines.

## Preserving the old predictor during insertion

[Independent follow-up](hierarchy_skip.py), seeds 90401–90416. Equal weighting throughout. Compare factors xL + tanh(xB)Q with either path on its own. Set Q to zero upon insertion so all predictions are exactly preserved. Since the linear path is already active the derivative with respect to Q can immediately be nonzero. The direct and residual routes subsequently train together unless frozen.

| Model at step 1778 | Familiar items | New items |
|---|---:|---:|
| Linear | .232 | .407 |
| Hierarchy | .191 | .465 |
| Parallel paths from start | .188 | .433 |
| Add residual at 316 | .201 | .412 |
| Add at 316, freeze linear | .232 | .404 |
| Add at 316, fix random hidden features | .229 | .407 |

Late insertion improved familiar-pair RMSE over linear in 16/16 (−.030, interval −.036 to −.025). The new-item difference was +.005 (−.001 to +.012). Preserving predictions at insertion does not guarantee later retention. The frozen linear control preserved most of the baseline but gained little. [Scores](hierarchy/skip.tsv) · [Paired contrasts](hierarchy/skip_contrasts.tsv) · [Selection audit](hierarchy/choices.tsv).

## Evidence boundaries and reproduction

Each side has eight contexts with eight familiar and eight new descriptors each. Independent Gaussian descriptors have norm two after normalisation. The teacher rotates by context and side, applies tanh at gain 1.4, sums adjacent coordinates in pairs divided by √2, then takes a dot product weighted by 1 and .75. Labels have independent Gaussian noise SD .30. All test errors compare to noiseless truth. Disjoint familiar training, validation and test masks have 832, 512 and 2752 cells. Eight matched controls in each of the first two cohorts scramble relative signs by directed context block across both visible splits, preserving local labels and shared structure inside blocks. In the first screen, [scrambled](hierarchy/scramble.tsv) equal-weight new-item sign error was 51.4% linear and 50.9% nonlinear. [Second control](hierarchy/skip_scramble.tsv) is independently seeded.

Full-batch GD uses .035 for local weights, .0025 for Q and ridge .002. The linear, nonlinear and combined predictors have 128, 396 and 524 parameters. Equal update count does not equalise capacity or runtime. [Checks](check_hierarchy.py) cover disjoint descriptors, schedule transitions and 15 numerical directional derivatives for each loss channel. The first excluded smoke test (90999) exposed a backward-pass broadcasting error conflating the side and loss channel axes. It was corrected before the scored runs. All smoke scores were discarded. Both cohorts replayed the first seed with masked test labels. The final comparison also uses masked labels. Intervals use 10,000 paired world resamples with seeds 90300, 90500 and 90700 respectively. No multiplicity correction. Blanketing every input with the same architecture or picking a winner on familiar pairs alone is not supported by this small pilot.

Run in this directory with Python 3.12 and NumPy 2.3.5. No GPU or external datasets required.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nohup bash -ec 'python check_hierarchy.py && python hierarchy.py && python hierarchy_summary.py && python hierarchy_skip.py && python hierarchy_transfer.py && python hierarchy_validation.py' > hierarchy-run.log 2>&1 &
```

Next discriminate sample scarcity from structural failure by varying the number of independent descriptors per context separately from the number of labelled pairs per descriptor. Use fresh-item validation and hold out whole contexts as a separate question.
