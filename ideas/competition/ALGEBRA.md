# From co-firing back to weights

Let examples be rows. A ReLU layer has preactivations $Z=XW+\mathbf 1b^\top$, activations $H=[Z]_+$ and prediction $Hv+c$. Write $H_c$ for column-centred activations.

## Three ways to measure agreement

1. Pearson correlation of the columns of $H$ measures co-variation in strength. Apply it to $1[Z>0]$ for binary co-firing. With binary units $F$, the matrix $\mathrm{diag}(F^\top F)^{-1} F^\top F$ gives conditional firing probabilities for units with nonzero support, using the diagonal as a diagonal matrix. In the [worked example](README.md), $P(A|B)=1$ and $P(B|A)=1/4$. Thus the parent and child are distinguishable by direction. Exact duplicate detectors are indistinguishable on training support.
2. A matrix can also be predicted from the weights alone **given a probe distribution**. For a standard Gaussian input, standardise thresholds with $b_i/\|w_i\|$ and let $r$ be the cosine of two incoming columns. The two preactivations are jointly Gaussian. At zero bias the correlation of binary gates is $2\arcsin(r)/\pi$, by the fraction of directions in their agreeing angular sectors. For biases $a,b$ after scaling, integrate the bivariate normal density at $(a,b)$ over correlation from zero to $r$ to get the Bernoulli covariance. This follows by differentiating the joint CDF in correlation, since the derivative of the density equals its mixed derivative in the two coordinates. [Code](reverse.py) uses the substitution $r=\sin t$ and Gauss–Legendre quadrature. Gaussian probes need not resemble the observed inputs.
3. On a balanced crossing of state and identity, decompose $H_{si}=\bar H+A_s+B_i+E_{si}$ using centred row and column means. The residual has zero mean on both axes, hence total covariance is $C_A+C_B+C_E$. Output variance partitions exactly into $v^\top C_k v$. The diagonal-only statistic drops cross-neuron terms. For the task-specific alignment, compare vectors of individual signed contributions $v_j\operatorname{Cov}(A_j,g)/\operatorname{Var}(g)$ and $v_j\operatorname{Cov}(B_j,p)/\operatorname{Var}(p)$ by cosine, with known general and lookup targets $g,p$. These diagnostic probes never enter the blind edits.

## Exact transfer to the output weights

Let $H_0$ contain the original responses repeated for each intervention, and $H_1$ the corresponding responses after varying identity. Centre both. Solve the least-squares problem of reproducing the original prediction for each intervention.

$$
v'=(H_1^\top H_1+\lambda I)^+ H_1^\top H_0 v.
$$

Adjust the intercept to preserve the original mean. This follows directly from the normal equations. No labels enter the transfer, but the choice of valid intervention conveys information. The coefficient in [validation.py](validation.py) is .0001 times average column energy. At zero penalty, for centred parent and child columns $U$ and their independent identity copies $V$, the original activity is $[U,U]$ and intervened activity $[U,V]$. Since $U^\top V=0$ and both blocks have full column rank, the map is exactly

$$
T=\begin{pmatrix}I&I\\0&0\end{pmatrix}.
$$

This is an idempotent projection. Every decomposition of the same coefficients between rule and lookup maps to the same rule. The reverse pairing gives the opposite solution. With no pairing, $[U,U]$ is rank deficient and cannot tell which should remain. A readout transform cannot invent a feature outside the hidden span.

## Feedback to the hidden layer

For $C=H_c^\top H_c/n$, differentiate $L=\|C\|_F^2/4$ through centring and the ReLU. The gradient is

$$
\nabla_W L=X^\top\left[1[Z>0]\odot(H_c C)\right]/n.
$$

The experiment replaces the incoming columns by this direction, restoring their prior lengths. It does not assert that maximising co-firing is a general objective. For centred $X$, the simpler $X^\top X W$ favours input directions with large variance and can prefer nuisance features.

## Why removing self-similarity can help here

For the centred one-hot case the rotated input Gram matrix satisfies $XX^\top=SS^\top+\alpha^2(I-\mathbf1\mathbf1^\top/n)$, where $S$ is the unrotated eight-bit state. Since each state has squared norm eight, setting the diagonal to zero gives $K_0$ with

$$
K_0H_c=SS^\top H_c+(\alpha^2/n-8)H_c.
$$

The direct identity term shrinks from $\alpha^2$ to $\alpha^2/n-8$. Its sign can change and its absolute value need not shrink for weak tags. Dense tags have off-diagonal correlations that survive this edit. The identity concerns the inner multiplication only. The final multiplication by $X^\top$ can reintroduce tag dependence. This calculation explains why this trial rewards input structure. It gives no distribution-free guarantee.

## Code names

[All updates](algebra.py) use the same optimiser restarts in the trained comparisons. Let $R$ be the measured activation correlation. These formulas omit per-column length restoration on incoming proposals.

| Code | Calculation |
|---|---|
| `none`, `cofire`, `linear`, `double` | No change, $WR$, $X^\top XW$, or $(X^\top X)^2W$ |
| `hebb`, `back`, `both` | $X^\top H_c$, $X^\top H_cR$, $X^\top XWR$ |
| `no_self`, `include_self` | $X^\top K_0H_c$ and the same expression with the diagonal retained |
| `no_self_linear`, `shuffled`, `no_self_shuffled` | Use $XW$ in place of activity, or permute example rows for the corresponding Hebbian or diagonal-free control |
| `energy`, `gate_model`, `weight_cos` | Squared-covariance gradient, or unit-length incoming columns multiplied by predicted Gaussian gate correlations or weight cosines |
| `pca_out` | Retain 90% variance in standardised hidden coordinates and transfer that projection to the readout |
| `paired_h`, `wrong_h`, `paired_z` | Use $T=(C+4D)^{-1}C$ where $C$ is covariance with a 1% average-variance ridge, and $D$ is mean outer product of paired changes. Apply $Tv$ on activations, use the wrong pairing, or apply $WT$ to preactivations. Restore the mean. |
| `delta_x` | Remove incoming directions in the row span of known paired input differences |
| `keep_state`, `keep_id` | Apply the exact transfer formula with ridge after training, varying the tag or varying the state respectively |
