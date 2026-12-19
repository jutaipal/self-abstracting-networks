# When can one connection replace many paths?

**Look for a stable total effect across changing paths.** In a trained example we cut all 32 outgoing weights of one neuron. One new edge to the output restored 96% of the squared effect lost on unseen cases. The strongest candidates were near the output. Replacing a computation faithfully can also preserve memorisation. To look for a more general solution we separately tested a two-column matrix of input and output moments.

[Plan recorded before the first run](https://github.com/jutaipal/self-abstracting-networks/blob/6b84d2f9d94d5cbde10b3684e8aa0eb3b0e56fbe/ideas/paths/PLAN.md) · [Path decomposition](mine.py) · [Replacement circuit](two_gates.npz) · [Example code](example.py) · [Paired comparisons](contrasts.tsv)

![A measured source over training, six branch contributions and their combined effect on held-out data](bypass.png)

The figure shows zero-based unit 24 of hidden layer 3 at seed 19105. Among the final weak-distraction winners this unit had the strongest cancellation on **training inputs**. The example is illustrative. In the middle panel each column is one of the 176 held-out cases on which the unit was active, sorted by firing strength. Branches are grouped by the first edge to layer 4. Blue and red denote opposite contributions. The line on the right is the replacement $0.30957 h_{24}$ fitted on training inputs. All 32 branches enter the sum. [Every contribution](example_paths.tsv)

## 1. A test of the co-firing hypothesis

Consider these complementary relay neurons, with threshold $c$ and nonnegative source activity $h$.

$$
r_1=[h-c]_+,\quad r_2=[c-h]_+,\quad r_1-r_2+c=h .
$$

They **never fire together**, yet their signed sum and a bias give a perfect shortcut. Conversely, two units can co-fire on all the training cases and diverge on a missing combination. This suggests mining effects alongside co-firing.

For each hidden source $i$ measure $d_i(x)=f(x)-f_{-i}(x)$ by setting its outgoing weights to zero and recomputing the downstream network. A proposed edge of weight $b_i$ leaves output error $d_i-b_i h_i$. The optimal coefficient on the training inputs and the test statistic on independent inputs are

$$
b_i=\frac{h_i^T d_i}{h_i^T h_i},\qquad
R_i=\frac{\lVert d_i-b_i h_i\rVert^2}{\lVert d_i\rVert^2}.
$$

On the same rows the minimised ratio is one minus the squared uncentred cosine. On new rows the ratio can exceed one. The denominator measures the effect of deletion. A ratio of 0.04 means that the replacement left 4% of that squared change. It is not a percentage of the true rule recovered.

**Exact contributions.** For each intervening ReLU put the secant slope $([z]_+-[z']_+)/(z-z')$ on the diagonal of a matrix, using the original gate when $z=z'$. Multiplying the weight matrices and secant matrices propagates the actual finite difference exactly, because biases cancel and every scalar difference satisfies the secant identity. Leaving the first outgoing edge index uncontracted gives one contribution per child. These sum to $d_i$ even when the deletion changes gates. This is a decomposition of a specified edit, not a unique attribution under arbitrary interventions.

For child contribution $p_j$, subtract its best scalar multiple of $h_i$ to obtain $e_j$. The cancellation statistic is $1-\|\sum_j e_j\|^2/\sum_j\|e_j\|^2$. Positive values indicate cancellation. In the figure the value was 0.506. The average among weak-tag winners was **negative** (−0.349). Stable totals often came from individually stable routes. Strong cancellation was one mechanism, not the typical result.

### Which ranking found replaceable units?

The first experiment used 16 paired seeds, three conditions and five checkpoints. In each layer we restricted every method to the eight largest measured training deletion effects. All rankings used the same fitted coefficient once the unit was chosen. Co-firing used the highest binary gate correlation with any later unit. The derivative method estimated $d_i$ by $h_i\partial f/\partial h_i$ for ranking. The weight control used the absolute product of downstream matrices without the activation gates. The random baseline averages over the eight choices. Lower test ratios are better.

| Selection method | Weak tags | Strong tags | Shuffled training labels |
|:--|--:|--:|--:|
| Random eligible source | 0.490 | 0.544 | 0.577 |
| Weight product | 0.424 | 0.436 | 0.431 |
| Binary co-firing | 0.347 | 0.445 | 0.586 |
| Local derivative | 0.198 | 0.282 | 0.308 |
| Measured finite change | **0.190** | **0.263** | **0.290** |

At step 256, the measured-change ranking beat co-firing by 0.157 [0.105, 0.214] under weak distraction and 0.182 [0.141, 0.221] under strong distraction. Derivatives gave a close approximation. Every ranking shared the deletion-based shortlist. This is not a cost comparison.

| Source layer | Weak tags, passes out of 16 | Strong tags | Shuffled labels |
|:--|--:|--:|--:|
| H1, skipping three hidden layers | 0 | 0 | 0 |
| H2, skipping two | 6 | 1 | 1 |
| H3, skipping one | 15 | 10 | 13 |

A pass requires $R_i\le 0.10$ on unseen inputs for the winner of the measured-change ranking. Each edit starts from the untouched network. Simultaneously removing individually replaceable sources may change other routes. On weak tags the average single edit **increased** target MSE by 0.019 and rare MSE by 0.045. The shuffled-label passes show why a separate test of meaning is essential.

### Does co-firing signal the formation of an abstraction?

Following the same final selections back in time on weak tags, mean maximum gate correlation rose from 0.333 at initialisation to 0.575 by step 32. Absolute correlation of those source activations with the true parent rose from 0.186 to 0.641. Correlation with the exception went from 0.109 to 0.099. This is retrospective.

A separate [timing analysis](timing.tsv) uses the top eight sources at the **middle** checkpoint, so later performance cannot select them. Within each layer and seed, rank them by change in co-firing and compare with changes in absolute correlation to the evaluator's known rule.

| Change in co-firing, steps 8–32 | Weak tags, mean rank correlation | Strong tags |
|:--|--:|--:|
| Parent alignment change, 8–32 | 0.278 | 0.257 |
| Exception alignment change, 8–32 | −0.044 | 0.038 |
| Parent alignment change, 32–128 | 0.047 | 0.022 |
| Shortcut error reduction, 32–128 | 0.017 | 0.004 |

Thus the signal accompanied formation of the common feature in this interval. Its value as an advance warning was limited. Checkpoints are coarse, and a maximum can involve different partner neurons at different times. The experiment does not establish causality between co-firing and abstraction.

## 2. A complementary path for a whole subnetwork

The single-source test was weak far from the output. On fresh seeds we replaced the whole network after a chosen layer with an affine path plus four ReLU units. Each row of $J$ is the gradient of the original output with respect to that layer for one training case. It sums the signed products along open paths. Take four leading eigenvectors of the centred matrix $J_c^T J_c$. Along these directions, fit up to four thresholds by successive partial regression against the network's outputs. Refit all retained weights jointly. This uses the original training inputs and predictions only.

After H2 this replaces two width-32 layers and the readout with a linear skip and four hinges. Including biases, a dense implementation uses 169 scalar parameters in place of 2,145 downstream. No inference timing claim is made. [Code](complement.py) · [Runs](complement.tsv)

| Directions used after H2 | Weak tags, relative distortion | Strong tags | Shuffled |
|:--|--:|--:|--:|
| Linear skip alone | 0.192 | 0.380 | 0.668 |
| Four random directions | 0.158 | 0.374 | 0.669 |
| Top activity variance | 0.110 | 0.353 | 0.628 |
| Correlation to downstream gates | 0.106 | 0.329 | 0.628 |
| Output-weighted covariance | 0.078 | 0.294 | 0.532 |
| Signed path variation | **0.071** | **0.230** | **0.450** |

Here distortion is the test MSE relative to the original network divided by the variance of its predictions. The output-weighted alternative uses eigenvectors of $H_c^T\operatorname{diag}(f_c)H_c$ ordered by absolute eigenvalue. Under strong distraction it gave **better ground-truth MSE** than the closer path copy, 0.452 versus 0.487. This motivated testing the output's higher moments.

## 3. Two columns that separate a rule and an exception

The most promising exploratory result uses the network's predictions on unpaired training cases. Put activations or inputs in the rows of $H$. For centred predictions $f_c$, form

$$
V=\left[f_c,\ (f_c^2)_c\right],\qquad M=H_c^T V.
$$

The second column captures differences in response magnitude that may disappear in the signed average. The two columns need not be orthogonal. Obtain a basis by QR. Search within that plane for a short description of the network response. No parent or exception masks are supplied. The choice to search for up to two threshold gates is a strong prior.

### Why it can work exactly

Let $x$ be a random orthogonal mixing of independent balanced signs and independent, centred nuisance coordinates. Write $u$ for the sum of the first two sign directions and $v$ for the sum of the first four. Let $A$ require the first two signs to be positive and $B$ the first four. For the uncentred, noiseless response $f=2A-3B$, nesting gives $AB=B$ and $f^2=4A-3B$. Since $E[xA]=u/4$ and $E[xB]=v/16$,

$$
m_1=E[xf]=u/2-3v/16,\qquad
m_2=E[xf^2]=u-3v/16 .
$$

Hence $u=2(m_2-m_1)$ and $v=(16/3)(m_2-2m_1)$. The tests $x^Tu>1$ and $x^Tv>3$ recover the two masks exactly. Centring the response changes the second moment by a multiple of the first and leaves the span unchanged. Independent additive noise with zero conditional mean and constant conditional variance preserves these population moments for observed labels. A trained predictor does not automatically satisfy those assumptions.

The analytic coefficients and thresholds appear only in the proof and unit test. In the runs, the miner searches 20 directions in the plane and 23 thresholds per direction, excluding sides with fewer than eight observations. A two-column Gram solve scores each distinct pair. A description-length penalty allows zero, one or two gates. Consequently this is a candidate low-dimensional space followed by search. For a symmetric interaction with zero first moment in every coordinate and constant squared response, both columns can vanish. A binary-valued teacher also cannot supply two independent columns.

### Removing self-support

In the first [two-moment run](levels.tsv), at the input under weak distraction, adding the second moment lowered MSE from 0.151 to 0.037. With strong distraction it lowered MSE from 0.271 to 0.221 while increasing rare MSE from 1.285 to 2.098. An example can influence its own apparent support through the diagonal of the example Gram matrix.

For the [fresh check](track.py) write $M=QR$ and $K=H_cH_c^T$. When both columns have full rank, training coordinates can be written $H_cQ=KVR^{-1}$. For fitting thresholds, replace those coordinates by

$$
Z=(K-\operatorname{diag} K)VR^{-1}.
$$

Prediction uses the original coordinates $H_{\mathrm{new},c}Q$ with the training mean. This removes the direct self-term. The network, basis, scaling, centring and model selection still use all training cases. This is not full leave-one-out estimation. At the input the selected directions fold into a standalone circuit. [Saved circuit](two_gates.npz) · [Fresh trajectories](track.tsv)

| Final check, 16 new seeds per condition | Original MSE | Two moments | Remove diagonal | Direct labels, diagonal removed | Original rare MSE | Edited rare MSE |
|:--|--:|--:|--:|--:|--:|--:|
| Nested, weak tags | 0.071 | 0.060 | 0.052 | 0.052 | 0.113 | **0.368** |
| Nested, strong tags | 0.499 | 0.244 | 0.196 | 0.196 | 1.863 | **1.428** |
| Two independent rules, weak tags | 0.111 | 0.016 | 0.015 | 0.015 | 0.696 | **0.064** |

Strong-tag MSE improved on all 16 paired seeds. The mean reduction was 0.303 [0.261, 0.349]. With weak tags the overall reduction of 0.019 had an interval spanning zero [−0.003, 0.040], while rare MSE increased by 0.256 [0.076, 0.460]. In the shuffled-label control the input-based fit went from selecting at least one gate on 16/16 to selecting none on 16/16 after diagonal removal. The same safeguard failed inside H2, where it still selected 1.875 gates on average. A representation already trained on the same noisy labels can carry other forms of self-support.

The strongest predictive result used **raw inputs and the network's outputs**. Fitting directly to noisy training labels produced nearly identical performance. After H2 the strong-tag two-gate model with diagonal removal scored 0.481 and rare MSE 2.230. The data support a useful transformation for this family. They do not establish that the trained network contains the exact recovered circuit or that its internal structure was necessary.

On the strong-tag input extraction, the fitted gates' absolute correlations with the evaluator's parent and exception masks rose from 0.559 and 0.098 at step 8 to 0.785 and 0.369 at step 32, then 0.893 and 0.747 at step 128. The two masks were matched to distinct gates after fitting. These measurements describe a recoverable progression in predictions, distinct from the co-firing of individual internal neurons.

## Scope, testing and next question

- Each run uses 512 training states and 512 disjoint test states of opposite parity on 12 signs, balanced on the first four bits. A fresh Gaussian tag with 64 coordinates and expected squared norm 1 or 25 is mixed with the signs by a random orthogonal matrix. Labels have independent noise of SD 0.2. The nested target is $2(A-1/4)-3(B-1/16)$. The independent-rule check uses signs five through eight for $B$. The rare metric uses the true $B$ rows only after fitting. Shuffled controls permute training labels. Their test error against the original truth is not a meaningful learning target.
- All networks have four width-32 hidden ReLU layers, one affine output and 256 full-batch Adam steps at 0.004. The four runs use seeds 19101–19116, 19201–19216, 19301–19316 and 19401–19416. Only the first experiment had a pre-scoring plan. Later runs are exploratory. Fresh seeds share a generator and do not test generalisation to arbitrary neural networks.
- [Summary](summary.tsv) and [contrasts](contrasts.tsv) use the seed as the replicate. Intervals are 10,000 paired whole-seed percentile resamples, without correction for multiple exploratory comparisons. A reduction is reference minus candidate. In the first comparison layers are averaged inside each seed. For a source with zero measurable effect the test ratio can be undefined. None of the selected sources had that issue.
- A stronger next test would mine on one set of cases, choose whether to keep a bypass on a separate set of disagreements, and reserve a third set of rare and unseen combinations for scoring. Compare against training a simpler model directly. Test whether running the edit early actually saves training time, charging for the search. This study measured replacement and generalisation, not training acceleration.

## Reproduction

Run in this directory on the `ideas` branch. The code imports the existing [training implementation](../competition/deep.py). We used Python 3.12, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and Matplotlib 3.10.8. The first four commands after the environment settings regenerate the trial files. The remaining commands can be used with the saved results alone.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python study.py --workers 5
python complement.py --workers 5
python levels.py --workers 5
python track.py --workers 5
python path_summary.py
python timing.py
python example.py
python figure.py
python -m unittest -v test_paths
```

[Source measurements](sources.tsv.gz) include all 23,040 unit observations. [Edit results](edits.tsv.gz) have one row per ranking, time, layer, seed and task. Layer zero in later tables denotes raw input, layers 1–3 denote the retained prefix, and layer 4 with method original denotes the full model. The columns parent and exception in the later runs are fitted effect sizes divided by the true coefficients. The match columns are absolute gate correlations, a separate statistic.
