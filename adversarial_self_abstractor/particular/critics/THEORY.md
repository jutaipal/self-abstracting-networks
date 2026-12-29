# What can a critic diagnose for itself?

## Three separate limits

Fix a distribution P of observations, a generator Q and a visible input Z. Write P_Z and Q_Z for their laws after the same measurement or projection. Under balanced classes, an unrestricted decision rule can attain

$$
A^*(Z) = \tfrac12(1 + \mathrm{TV}(P_Z,Q_Z)).
$$

For a decision region S its accuracy is $(1+P_Z(S)-Q_Z(S))/2$. Take the supremum. The identity applies to accuracy. AUROC measures ranking. For any realised decision rule with allowed size s, write $A_s^*$ for the best population accuracy in that class, and $A_{fit}$ for its achieved population accuracy. If the raw measurement X includes everything used to compute Z,

$$
A^*(X)-A_{fit} =
[A^*(X)-A^*(Z)] +
[A^*(Z)-A_s^*(Z)] +
[A_s^*(Z)-A_{fit}].
$$

All three terms are nonnegative. They separate a lost observation, insufficient expressivity, and finite data or ineffective search. X here includes the response when discriminating joint laws. A single validation score does not identify the terms. Keep the generator description length, the critic capacity and the search budget separate. A wider critic can be discarded once it has taught the generator a small rule.

If all accessible views factor through the same Z with equal laws, every deterministic or independently randomised downstream critic has identical output laws on fresh samples. Unlimited width, restarts, new losses and ensembles cannot help. If each view *separately* has equal laws, their joint view can still distinguish the sources. A nonlinear combiner with access to the informative joint representation can be an additional critic. Averaging two scores need not exploit that information.

## A witness small enough to write down

In the synthetic stratum let $H$ be a product of three independent fair input signs. Real response sign Y has mean $0.7H$ given the inputs. The generator uses a fair sign. Magnitudes are independent and identically distributed. Observing $HY=+1$ has probability 0.85 against 0.50. Thus the optimal balanced accuracy is 0.675. The binary score has the same AUROC. Drop any one required input and the missing fair sign cancels the discrepancy. Both laws coincide exactly in the remaining view. Even perfect use of that view yields 0.5. This proof applies to the hard mask. The arena's dynamic critic sees all columns in other terms and has a restricted triple catalogue. Its near-chance result outside the prefix is empirical.

There is also a constructive capacity check. Let $u_1,\ldots,u_m$ be the relevant raw inputs and response, each within 0.1 of its sign. For m = 4 put $t=(m-\sum u_i)/2$, and let $[v]_+=\max(0,v)$. A network with four ReLU units and an output bias can compute

$$
g(t)=3-2[t+1]_+ +4[t-1]_+ -4[t-2]_+ +4[t-3]_+.
$$

At the integer k counting negative signs, g is $(-1)^k$. Since $|t-k|\le0.2$ and the slopes are bounded by two on this interval, the signed margin is at least 0.6. The analogous five-unit construction has margin at least 0.5 on the four-input task. This proves the **decision** fits in the small network. It supplies the hidden coordinates and weights. It says nothing about finding them or about the AUROC of the unthresholded varying-margin score.

[Lean](Visibility.lean) checks postprocessing of aligned observations, the integer mass calculation per hidden sign, the optimal 27/40 decisions and the four-unit interval inequalities for integer and scaled rational inputs. The probability argument, extension by continuity and numerical training are separate from those lemmas. [Audit output](proof.txt) lists dependencies. [report.py](report.py) checks all magnitude endpoints for 2, 4 and 5 coordinates.

## Where a training signal can come from

Let $r=Y-\hat m(X)$ and let h be a proposed dormant direction. In the current context under squared loss, holding the old fit fixed, a coefficient a reduces risk by

$$
2a\,\mathbb E[rh]-a^2\mathbb E[h^2].
$$

For $\mathbb E[h^2]>0$ its maximum is $\mathbb E[rh]^2/\mathbb E[h^2]$. If old linear coefficients can refit at their least-squares optimum, first project h off the old span. For general models a local version uses the tangent span and warrants a fresh test. This motivates **orthogonalising incremental predictions** within each relevant stratum. Orthogonal weights alone say little about errors. Here the truth is orthogonal to every lower-order sign product. A scan of single-coordinate gradients can return zero at the same time as the right joint direction yields a gain of 0.49. Failure to find a gradient cannot certify a local minimum.

For constant context frequency p the unconditional squared-error gain is scaled by p. Use a loss price in those units or a separate constraint for rare errors. For a code comparison pay for private feature definitions, indices, fitted numbers and residuals in bits. A training-only search shortcut may leave no deployed bits while still costing compute. Compare thresholds in like units. See the [previous budget and neighbourhood analysis](../landscape/THEORY.md).

## Prior work

- [Kolmogorov (1965), in Russian](https://www.mathnet.ru/rus/ppi68) on descriptions and execution resources, [Levin (1973)](https://www.mathnet.ru/rus/ppi914) on search, and the [earlier annotated Russian sources](../landscape/SOURCES.md) motivate keeping these budgets distinct. No exhaustive-history or priority claim.
- [López-Paz and Oquab](https://arxiv.org/abs/1610.06545) develop classifier two-sample testing. [Arora et al. (2017)](https://proceedings.mlr.press/v70/arora17a.html) analyse neural-net distance and the limits of restricted discriminators. The within-pair swap test here follows directly from conditional exchangeability.
- [Durugkar, Gemp and Mahadevan](https://arxiv.org/abs/1611.01673) train against multiple discriminators. [Neyshabur, Bhojanapalli and Chakrabarti](https://arxiv.org/abs/1705.07831) give discriminators different projections. [Liu and Yao (1999)](https://doi.org/10.1016/S0893-6080(99)00073-8) study deliberate diversity via negative correlation. Our block views do not implement their training algorithms.
- [Daniely and Malach (2020)](https://proceedings.neurips.cc/paper/2020/hash/eaae5e04a259d09af85c108fe4d7dd0c-Abstract.html) study learning parities under particular distributions. [Pezeshki et al. (2021)](https://proceedings.neurips.cc/paper/2021/hash/0987b8b338d6c90bbedd8631bc499221-Abstract.html) study gradient starvation. [Evci et al. (2020)](https://proceedings.mlr.press/v119/evci20a.html) use gradient information to change sparse connectivity at fixed parameter count. The pilot isolates a search restriction and does not diagnose gradient starvation in the live system.
