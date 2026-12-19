# What fires together when a rule competes with memorisation?

**Four-layer follow-up** · [When a coordinated jump helps, with proofs and between-layer matrices](WORMHOLE.md)

**A co-firing matrix can be converted back into weights.** The useful distinction here was whether two units continue to agree when an irrelevant part of the input changes. Agreement on the training set alone can be perfect even for units that implement different functions.

[Exact algebra and proofs](ALGEBRA.md) · [Measured 64 × 64 matrices](matrices.tsv) · [Code for the reverse maps](reverse.py)

## An exact four-neuron experiment

![Correlation before and after changing identities and the resulting readout transfer](exact.png)

A is a general rule requiring two positive bits. B is an exception requiring those two bits and two more. The desired response is $2A-3B$ up to an intercept. Two lookup units a and b retrieve the training example's stored A and B from its identity. On the training set A and a always fire together, as do B and b. A model using either pair or any interpolation of the two solutions fits exactly.

Vary identity independently of the bits. Now the correlation between A and a drops from 1 to 0. A and B retain their 0.447 correlation. The last matrix maps the memorising readout $(0,0,2,-3)$ to $(2,-3,0,0)$ exactly. This works because both real detectors already exist and the intervention tells the learner which part of the input may vary. The negative exception survives. Reversing the intervention would favour the lookup.

## What happened inside a trained network?

![Activation correlations and responses to the known rule and lookup over training](cofiring.png)

The simple example supplies four ideal detectors. The learned network starts with 64 random ReLUs and has no assigned rule or lookup units. Give 128 examples distinct identity tags. The same training responses could come from a rule on eight bits or a table keyed by identity. Test on all 16,384 combinations of 128 *new* bit patterns and 128 *familiar* identities.

At identity scale 5, the mean absolute off-diagonal activation correlation rose from .085 to .127. The correlation of binary firing gates changed only from .083 to .090. The cosine between the 64 signed neuron contributions to the rule and to the lookup rose from .055 to .726. So both computations can use many of the same units. The sign of a co-firing correlation alone does not identify a general rule.

| Training step | Training MSE | Rule gain | Lookup gain | Output variance from state / ID / interaction |
|---|---:|---:|---:|---:|
| 4 | .287 | .202 | .198 | 49% / 44% / 7% |
| 8 | .038 | .306 | .428 | 45% / 51% / 4% |
| 16 | .021 | .285 | .609 | 24% / 71% / 4% |
| 256 | <.00001 | .299 | .535 | 33% / 63% / 4% |

Means over 16 seeds from [the training histories](history.tsv). Gains are regression coefficients on independently varied targets. A perfect rule has gains (1,0). A perfect lookup has (0,1). Gains need not sum to one. State variance includes responses to irrelevant bits. The figure orders units once by the final leading eigenvector, so its block pattern is a visualisation of that mode. The unit order in [the numerical matrices](matrices.tsv) is the original order.

## Turning the signal back into weights

Three levels of information give different answers. The table shows general-rule test MSE for identity scale 5 on 12 new seeds. Lower is better.

| Information used in the edit | Operation | MSE |
|---|---|---:|
| No edit | Continue Adam | .6723 |
| Weights and biases | Predicted gate correlations under isotropic Gaussian probes | .7099 |
| Training activations | Mix incoming weights using measured activation correlations | .6040 |
| Paired views | Transfer the readout to preserve predictions when identity varies | .5098 |
| Training inputs and activations | Rebuild with the gradient of squared hidden covariance | .4108 |
| Training inputs and weights | Apply the input covariance to each incoming weight vector | **.3169** |

[Full comparison](validation.tsv). Only the edit itself can be label-free. The network is trained on labels. The paired readout is a single post-training edit using three rearrangements of training IDs. Other edits occur after updates 4, 16 and 32 and are followed by more training. Editing the readout with the opposite pairing increased rule MSE to 1.0982 while improving lookup MSE from .3742 to .2152. These are different assumptions about what the learner should preserve.

## What part of the improvement came from removing self-connections?

For centred training inputs $X$ and centred ReLU activity $H$, try the update

$$
W_{\rm new}=\mathcal N\left(X^\top [XX^\top-\operatorname{diag}(XX^\top)]H\right).
$$

Here the diagonal operator returns a diagonal matrix. $\mathcal N$ restores the old length of each column. Each example receives activity from the other examples, weighted by input similarity. The transpose writes it back to the input weights. There is no pairing or knowledge of the eight hidden bits in this edit.

| ID geometry and scale | No edit | Keep diagonal | Remove diagonal | Added improvement from removing it |
|---|---:|---:|---:|---:|
| Centred one-hot, 5 | .6779 | .3087 | .2989 | 3.2% |
| Centred one-hot, 10 | 1.0583 | .6854 | .6082 | 11.3% |
| Dense random, 5 | .6458 | .3664 | .3606 | 1.6% |
| Dense random, 10 | .9944 | 1.0082 | 1.0064 | 0.2% |

[Matched ablation](diagonal.tsv), 16 fresh paired seeds. Removing the diagonal beat the otherwise identical version on 16, 16, 15 and 8 seeds respectively. The paired differences in MSE were −.00979, −.07716, −.00588 and −.00174 (SE .00081, .00251, .00105 and .00259). The last condition showed no clear benefit and both edits performed worse than no edit.

At one-hot scale 5 the full update reduced general-rule error by **55.9%** versus no edit. The simpler input covariance update alone achieved 54.1%. Replacing ReLU activity by preactivations in the full update gave 55.3%. The recovered exception coefficient rose from .168 to .446 of its true value, still less than half. If the lookup really is correct, its error more than doubled from .355 to .772. The same intervention raised error on a 50/50 mixture from .159 to .178.

**Interpretation.** Repeated structure in the input explained most of this success. A method based solely on the network's own weight correlations did poorly. A better test of abstraction would hold input covariance fixed and ask whether co-firing predicts which distinctions persist across independently sampled contexts.

## How to reproduce

- [Generator and training](trial.py) use all eight-bit ±1 patterns, splitting by parity into 128 training and 128 held-out states. The four unused bits vary freely subject to parity. The parent occurs in 32 states per split, the nested exception in eight. The centred target is $2(A-1/4)-3(B-1/16)$. A random orthogonal rotation mixes bits and identity coordinates. Tags are centred one-hot vectors or centred independent Gaussian vectors with entry SD $1/\sqrt{128}$ before scaling. Width 64, scalar output, full-batch Adam at .004 for 256 steps. All methods including controls restart Adam moments at steps 4, 16 and 32. Checkpoints at edits precede the weight change. There is no test-based checkpoint selection.
- [Initial survey](run.py) covers five settings with 16 paired seeds 9201–9216, following an exploratory pilot on 9100. [All 1,120 endpoints](edits.tsv) include a shuffled control, PCA readout, paired and unpaired methods. [Second comparison](validation.py) uses 9301–9312. [Diagonal test](diagonal.py) uses 9401–9416. Conditions reuse seeds. SEs are computed across seeds, not across grid cells. The follow-ups were motivated by the previous results. All comparisons are synthetic.
- [Definitions and derivations](ALGEBRA.md) describe the three information levels and the controls. The simulation can score the same predictions against general, particular and mixed targets because the targets are identical on training examples.

Run from this directory with Python 3.12, NumPy 2.3.5, SciPy 1.17 and Matplotlib 3.10.8.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python run.py
python validation.py
python diagonal.py
python figures.py
python summary.py
python -m unittest -v test_competition
```
