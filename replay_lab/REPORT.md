---
lang: en-GB
title: "When does feedback help a network generalise?"
subtitle: "Paired tests of projection, replay and rule extraction"
date: "19 December 2026  ·  Working report"
---

**A simple matrix edit did most of the work.** On three synthetic tasks, removing directions that changed between matched input views after each training block reduced mean test error from 0.594 to 0.162. Releasing feedback during training helped on rare cases in some comparisons, at a cost in overall error. Rising noise helped about as much as constant noise. The main failure was instructive. With translated digits, enforcing exact agreement in the first layer erased information needed for classification.

![Mean squared error on all held-out states and on the six rare states per task. The axes use different scales.](comparison.png)

## 1. Alternate ordinary updates with one projection

Each training case has two paired variants. Stack the changes from the original in a matrix $D$. Let $W_1$ map input rows to first-layer drives. Compute the projector once, then apply it after each of four blocks of eight Adam updates.

$$
Q=I-D^{+}D,\qquad W_1\leftarrow QW_1 .
$$

**Why it works under the right assumption.** $D^+D$ projects onto the row space of $D$, so $DQ=0$. Every pair has exactly the same first-layer drive after the edit, including its bias. All deeper deterministic layers therefore agree as well. Among matrices satisfying $DW=0$, this edit minimises the Frobenius distance to the current weights, by orthogonal projection of each column. It also makes later updates effectively $W_1+Q\Delta W_1$ whenever the previous weights already satisfy the constraint. The result applies to the observed difference span. It gives no guarantee that the span contains only irrelevant variation.

| Placement of projection | Overall MSE | Rare MSE |
|:--|--:|--:|
| Ordinary training | 0.596 | 1.673 |
| Before training only | 0.255 | 0.711 |
| After training only | 0.288 | 1.257 |
| At the beginning and end | 0.194 | 0.578 |
| After each block | **0.162** | 0.321 |
| Initially and after each block | 0.172 | 0.314 |
| Initially and after each of 16 blocks | 0.187 | **0.298** |

In the projection experiment, alternating reduced error by **0.126** relative to a single final projection, with a 95% paired bootstrap interval of 0.114–0.139. The rare-case reduction was 0.936 [0.771, 1.112]. Both comparisons favoured alternation in all 24 seed averages. The final row used four times the ordinary training steps. On two further seed sets the after-each-block result was 0.163 and 0.162.

## 2. What survives when feedback is switched off?

The sleep analogy here is temporary relaxation of feedback damping during learning. The return direction $u$ is the leading left singular vector of the positive part of the first-to-fourth layer gate correlation matrix, measured once on training views. Feedback is a rank-one loop at the first layer, informed by the deeper layer. It does not propagate a changing fourth-layer signal back through the network.

For drive $z$, start $s=0$ and repeat 12 times

$$
 s\leftarrow\operatorname{clip}_{[-L,L]}\{g[u^T\operatorname{ReLU}(z+su)-m]\}.
$$

Here $m$ and $L$ are the batch mean and three standard deviations of the initial scalar score, recomputed for each episode. The direction is nonnegative and has unit norm. Thus the uncapped map has Lipschitz constant at most $g$. At $g=0.5$ it contracts. At $g=1.5$ a cap keeps the shift bounded, while multiple equilibria are possible. All scores use ordinary feedforward inference with no noise or return path.

**Matched gradient experiment.** Every arm used the same training examples, labels, initialisation and 32 Adam steps. In each block the last four steps could see altered drives. Gradients treated the temporary offset as fixed. The comparison below includes no separate output regression. It tests what is retained in the network weights.

| Update | Overall MSE | Rare MSE |
|:--|--:|--:|
| Ordinary training | 0.594 | 1.694 |
| Strong feedback | 0.609 | 1.470 |
| Projection | 0.162 | 0.368 |
| Projection and mild feedback | 0.175 | **0.331** |
| Projection and strong feedback | 0.222 | 0.357 |
| Projection and flat noise | 0.153 | 0.335 |
| Projection and rising noise | **0.151** | 0.350 |
| Projection, rising noise and strong feedback | 0.213 | 0.366 |

Adding mild feedback to projection reduced rare MSE by 0.0367 [0.0073, 0.0686] while increasing total MSE by 0.0135 [0.0065, 0.0208]. With rising noise, strong feedback increased overall MSE by 0.0618 [0.0516, 0.0727] in 24/24 seed averages. These are two distinct objectives. A schedule selected only for mean error may discard useful exceptions.

**Is the rise itself important?** Noise is additive Gaussian perturbation of the first-layer drive, held fixed during each altered phase. Its standardised RMS follows 0, 0.1, 0.2, 0.3 for the rising schedule. Falling, flat, reordered and final-pulse schedules have equal total squared amplitude with the same underlying random draws. The reordered control ends at the same 0.3, with the first three amplitudes reversed. The pulse uses the full budget in the last block. This is a noise experiment. It does not model thermodynamic temperature or human creativity.

| Noise | Projected gradient, gain 0 | Projected gradient, gain 1.5 | Projected readout edits, gain 1.5 |
|:--|--:|--:|--:|
| Off | 0.1618 | 0.2217 | 0.2155 |
| Falling | 0.1591 | 0.2185 | 0.2068 |
| Constant | 0.1529 | 0.2154 | 0.2022 |
| Rising | **0.1514** | **0.2132** | 0.1974 |
| Reordered, same last value | 0.1539 | 0.2144 | 0.1965 |
| Final pulse | 0.1559 | 0.2133 | **0.1940** |

At zero gain in the gradient experiment, rising noise improved on cold by 0.0104 [0.0068, 0.0139]. The difference against constant noise was only 0.0016 [−0.0009, 0.0040]. In the readout experiment a final pulse beat rising noise by 0.0034 [0.0022, 0.0046]. Noise has a reproducible effect in some configurations. A distinctive advantage of gradual warming remains unestablished. Columns one and two use the same seeds. Column three is a separate experiment with an initial projection, a different noise reference scale and additional readout fits.

## 3. Can matrix operations replace replay?

Two separate operations answer different parts of this question.

**Solving the return path.** For nonnegative $u$, order units by the scalar shift needed to turn each gate on. Each active prefix gives an affine return $a_k s+b_k$. The full uncapped return is their maximum. For a contraction the fixed point is the clipped maximum of $b_k/(1-a_k)$. With higher gain, an upper as well as a lower bound can determine the basin. The Hasse appendix covers boundary cases. This solves the equilibrium of one scalar mode. A finite transient can give different predictions.

**Changing what the network retains.** The first experiment fitted an additional ridge correction to the final affine layer after each eight-step block. Each correction used 65% of the fitted increment. The target was either the original noisy label or a fixed Hasse circuit extracted from the pretrained predictions. The latter is a teaching signal, so the student can still run alone. These arms use the same 32 ordinary updates. The additional computations differ.

| Readout target and schedule | Overall MSE | Rare MSE |
|:--|--:|--:|
| No readout edits | 0.595 | 1.549 |
| Label, no feedback | 0.638 | 1.598 |
| Label, strong feedback | 0.611 | 1.505 |
| Hasse, no feedback | 0.513 | 1.409 |
| Hasse, strong feedback | 0.509 | 1.302 |
| Hasse, strong feedback solved at equilibrium | 0.509 | 1.300 |
| Hasse, strong feedback, four edits at the end | 0.602 | 1.283 |
| Hasse, strong feedback, one edit at the end | 0.541 | 1.308 |
| Hasse circuit used directly | 0.328 | 0.632 |

Alternating Hasse-guided edits beat four late edits by 0.0935 [0.0852, 0.1013]. The rare-case difference included zero. For labels alone, alternating and late strong-feedback edits were essentially tied. With the same alternating Hasse target, adding strong feedback gave a small 0.0041 [0.0003, 0.0080] improvement. Replacing 12 recurrent rounds by the analytic equilibrium changed aggregate MSE from 0.50871 to 0.50867. Similar mean errors do not imply equality of individual trajectories.

## 4. Let the rule explain what it can

The Hasse extractor suppresses paired changes, whitens the remaining drives, separates approximately binary factors with a fourth-order statistic and scores a rule and its exception jointly. A competing greedy list allows several unrelated effects. The selected circuit $C$ stays fixed. A residual model $r$ then learns the remaining signal on projected inputs.

$$
\widehat y(x)=C(x)+\alpha\,r(xQ),\qquad r\text{ is fitted to }y-C(x).
$$

| Predictor, no validation adjustment | Nested | Mixed | Smooth | Mean | Rare |
|:--|--:|--:|--:|--:|--:|
| Hasse circuit | **0.005** | 0.569 | 0.365 | 0.313 | 0.467 |
| Projected network, edit after each block | 0.132 | 0.215 | 0.138 | 0.162 | 0.321 |
| Quadratic on projected input | 0.242 | 0.274 | 0.107 | 0.208 | 0.798 |
| Hasse plus projected network residual | 0.112 | **0.135** | 0.133 | 0.127 | 0.202 |
| Hasse plus projected quadratic residual | 0.067 | 0.156 | **0.101** | **0.108** | **0.176** |

In this experiment the quadratic residual improved overall MSE over projection after each block by 0.0535 [0.0418, 0.0656]. A pure rule was better on the task it could express exactly. The residual can reintroduce noise there. Fitting a single $\alpha$ in $[0,1]$ on **32 additional noisy validation states** lowered the neural residual mean from 0.1266 to 0.0883 and quadratic from 0.1081 to 0.0898. The latter raised rare error from 0.176 to 0.181. Validation results use extra labels and retain both terms.

**Fresh input-only control.** On 24 new seeds, Hasse plus quadratic residual scored 0.11132 using either trained weights and predictions or the identity matrix and original noisy labels. The paired difference was under 0.000001. In this balanced setting the network was dispensable. The paired interventions and favourable geometry supplied the information. This control changes both the feature map and the response source.

In the same fresh run, the neural residual scored 0.1290 without feedback and 0.1254 with mild feedback, a 0.0036 [0.0011, 0.0059] improvement. With rising noise those two scores were 0.1264 and 0.1245, with uncertainty spanning a tie. With validation shrinkage the cold comparison reversed to 0.0933 and 0.0954. This is a reason to keep testing mild feedback in the residual alone.

## 5. When a useful invariance becomes destructive

To check transfer, I used handwritten digits from the scikit-learn digits dataset. The task predicts odd versus even with 128 labelled training images per seed. The same 500 held-out images were used throughout. In one condition, unrelated identity vectors were appended and randomly mixed with pixels. In the others, paired views were one-pixel translations with zero padding. Prediction used one unshifted test image per case.

| Paired change | Training with paired views | Always project | Screen first | Screen and use strong feedback with rising noise |
|:--|--:|--:|--:|--:|
| Artificial identity tags | 80.7% | 90.4% | 90.4% | 89.2% |
| Horizontal shifts | 91.6% | 59.3% | 91.6% | 89.1% |
| Vertical shifts | 90.0% | 50.3% | 90.0% | 88.8% |

The earlier digit experiment showed the same reversal, from 80.2% to 89.7% with tags and 91.7% to 57.7% with horizontal shifts. A separate quadratic baseline using the augmented pixels reached 95.6% for horizontal shifts. The digit task tests the projection and feedback mechanisms. It uses no Hasse extractor.

**What went wrong?** A perfectly linear invariance to all sampled translations left only about two of 64 dimensions for horizontal shifts. A later nonlinear transformation could have used the discarded structure. Label preservation by a transformation does not imply that its entire displacement span can be removed.

**An exploratory screen.** With each view centred separately, divide the projected original squared norm by the average inner product of all pairs of views. In the additive, independent, zero-mean nuisance model, the expected cross-view inner product measures common signal energy. For this diagnostic, reject when the denominator is nonpositive or the ratio is below 0.8. The ratio can exceed one in finite samples. I chose the threshold after seeing the first failure and inspecting pilot ratios. On fresh training draws it retained every synthetic tag projection and rejected every horizontal and vertical translation projection. These are the same underlying digit images, so this is an exploratory check.

**A rare-feature failure that this screen misses.** The supplied test gives one coordinate a rare indicator and changes just one positive example in a paired view. The resulting difference matrix spans that entire coordinate. Projection erases the indicator even though more than 99% of the aggregate shared variation remains. The next useful safeguard is a held-out comparison of proposed edits on repeated small groups, retaining a reversible residual until their error is known. Aggregate variance alone cannot certify that a proposed invariance is safe.

## 6. What the connectomes suggest

I reviewed the [connectome study and analysis files](https://github.com/jutaipal/self-abstracting-networks/tree/045dcec7abf4db6c11b0c5fe39703318d1290054/connectome). The figures below come from its [motif table](https://github.com/jutaipal/self-abstracting-networks/blob/045dcec7abf4db6c11b0c5fe39703318d1290054/connectome/run/comparison.tsv). Each number is the ratio to the mean count under degree-preserving rewiring at a one-synapse threshold. Each trained RNN entry pools six initialisations. The counts were already in the repository.

| Circuit | Bi-fans | Matched RNN bi-fans | Pairs sharing ≥2 targets | Directed three-cycles |
|:--|--:|--:|--:|--:|
| Larval fly, early | 4.71× | 0.97× | 1.22× | 2.52× |
| Larval fly, higher | 3.11× | 0.99× | 0.63× | 0.63× |
| Worm, sensory | 3.47× | 1.29× | 3.11× | 2.93× |
| Worm, interneurons | 1.53× | 1.00× | 0.94× | 1.12× |

A bi-fan is a pair of senders sharing a pair of targets. A sender pair with ten shared targets alone makes 45 bi-fans. In the higher circuits, the excess is concentrated among relatively few sender pairs at this threshold. In the higher fly circuit 75.3% of bi-fans involve Kenyon-cell pairs. Matching endpoint class and hemisphere reduces 3.11× to 1.10×. The worm pair deficit reverses at a three-synapse threshold. Cycles also vary strongly with stage. One anatomical graph per species, missing functional signs and a single RNN task limit inference.

**A direct test of the idea.** For each first-layer neuron retain the six largest outgoing weights by magnitude. If $m_{ij}$ is the number of targets shared by two neurons, form the symmetric matrix with off-diagonal entries $m_{ij}(m_{ij}-1)/2$ and zero diagonal. Use its principal direction as the feedback axis. Compare it with the analogous axis after degree-preserving edge swaps and a shuffled assignment of the original axis. The network weights themselves stay fixed during this construction.

In the projected replay check with rising noise, the bi-fan direction scored 0.1992 versus 0.1962 after rewiring and 0.1961 after shuffling. The improvement over rewiring was −0.0030 [−0.0072, 0.0018]. No clear advantage emerged. The result tests one global direction. The anatomy suggests a more specific follow-up using small, overlapping groups of senders with shared targets, each allowed to propose a local edit. Compare those groups with size-, layer- and degree-matched random groups before attributing any effect to wiring.

## 7. Scope and reproducibility

- **Task design.** The synthetic inputs are eight signs rotated together with 128 dense nuisance coordinates. Each training state has two paired ID reassignments. The same noisy label is reused, so the three views provide only one independent label. The model initially sees one identity per state for 128 full-batch Adam steps. The comparison starts from identical copies of each four-layer, width-32 ReLU model. Each subsequent block resets Adam moments. Prediction uses unseen states with familiar tags reassigned.
- **Ground truth.** The nested rule gives a positive effect to the first two bits being on and a negative exception when all first four are on. Mixed adds a distributed nonlinear effect of the other four bits. Smooth includes that distributed effect, a pair product and a weaker exception. Training noise has SD 0.5. Test MSE uses clean targets. Rare MSE covers six of the 96 distinct test states, each evaluated with four tag assignments. The 32 validation states have separate noisy labels. Splits are by parity with validation balanced on the first four bits.
- **Uncertainty.** Each experiment has 24 paired seeds. For synthetic means, average tasks within seed, then resample whole seeds 10,000 times to form percentile 95% intervals. These describe variation across draws under this generator. Repeated views and tasks are never counted as independent replicates. Digit comparisons condition on a fixed set of test images. Many comparisons were explored without multiplicity correction. The small effects merit fresh tests.
- **Fairness.** Equal gradient-step counts do not give equal total compute. Factorisation, replay, closed-form fits and Hasse enumeration have different costs. The Hasse search uses a $3^d$ table for $d$ binary factors. No conclusion about large-network speed, actual sleep, cognitive processes or arbitrary network architectures follows.
- **Earlier investigation.** The accompanying Hasse appendix finishes the derivation of the joint rule score, the scalar equilibrium solver and the earlier structural tests. The adaptive extractor found both masks in 24/24 balanced and 21/24 random splits. One of 24 shuffled-label controls yielded a nonconstant rule. The [existing code and earlier data](https://github.com/jutaipal/self-abstracting-networks/tree/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition) are pinned in the reproducibility package.

**Research decision.** Keep the lines of investigation open. Use the projection as a strong baseline wherever a linear nuisance subspace is justified. Measure the incremental effect of feedback on residuals and rare groups separately. The most consequential open question is how to identify a valid intervention from ordinary recordings without being given paired nuisance changes.
