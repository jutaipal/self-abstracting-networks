# Which part of the interaction is missing?

This is a conditional calculation for two binary path systems. [Plávala, Phys. Rev. D (2026)](https://arxiv.org/abs/2508.03052) treats indirect inference from single-delocalization experiments using linear channels, complete positivity, and additional symmetry or mass assumptions. Here the four proposed controls use the **same two masses and geometry**. No extrapolation from rubidium to mesoscopic coherent masses is assumed. The four control readings have not been measured here.

## Two extensions from one-source data

Let the single-source phase matrix be $\theta_{ij}$ for paths $i,j\in\{0,1\}$. Independent choices of phase references add a row and a column function. The subspace of such shifts has rank three. Searching signed unit coefficients for a nonzero invariant gives, up to orientation,

$$
\Phi=\theta_{00}-\theta_{01}-\theta_{10}+\theta_{11}.
$$

For ideal diagonal coherent evolution $|ij\rangle\mapsto e^{i\theta_{ij}}|ij\rangle$, local phase rotations leave $U=\exp(i\Phi Z\otimes Z/4)$. A balanced product input has concurrence $|\sin(\Phi/2)|$. The two-source Newton interaction is counted once. Adding both test-particle actions without the field term would double it.

For an explicit competing model, with initial populations $p_i,q_j$, set

$$
b_{ij}=\sum_l q_l\theta_{il}+\sum_k p_k\theta_{kj}-\sum_{kl}p_kq_l\theta_{kl}.
$$

When either body is fixed to a path, b and θ coincide on the occupied paths. For a balanced product input b is a sum of local phases. It cannot entangle that input. In fact $b+\lambda(\theta-b)$ gives the same single-source answers for every λ, and produces nonlocal phase λΦ for the balanced input. This family is generally preparation dependent and nonlinear in the state. It is a witness of missing information if no common linear channel is assumed. It is **not** a counterexample within the linear channel model.

Even within ordinary quantum channels, probing only one direction leaves a loophole. Apply U and then dephase the source path completely. All probe fringes for a fixed source survive, but a balanced pair emerges as a separable mixture. Two more settings with the roles reversed are informative.

## Four measurements and one fixed channel

Assume the same linear completely positive trace-preserving map on both path qubits in all five preparations, with no path transitions and no correlated change in the initial environment. Each path-basis density matrix is fixed. Each Kraus operator must then be diagonal, since every leakage probability is a sum of squares. The channel multiplies matrix elements entry by entry by a positive semidefinite Gram matrix C with unit diagonal. Conversely every such matrix defines a channel.

Prepare the balanced superposition on each edge of the four-state square in turn. Hold B on either path while A interferes and then reverse roles. On an edge (j,k), measure the real quadrature of its complex fringe relative to the prescribed ideal phase difference, including known local phase references. In the local frame where $u_j=U_{jj}$ this is

$$
v_{jk}=\mathrm{Re}(C_{jk}\bar u_j u_k).
$$

These are signed projections. Fringe magnitudes alone are inadequate. If all four are exactly one, the phase-corrected Gram vectors agree on every edge. Connectivity makes all identical, so the whole channel is fixed. If the edges disagree with the candidate phases or the channel assumption fails, this conclusion does not follow.

For noisy data, let $F$ be the mean of the four projections. Had both particles been prepared in balanced superpositions the output would be $\rho=C/4$. Direct expansion gives

$$
F=\mathrm{tr}(\rho H), \qquad H=U[(X\otimes I+I\otimes X)/2]U^\dagger
 =\frac{\cos(\Phi/2)}2(XI+IX)-\frac{\sin(\Phi/2)}2(YZ+ZY).
$$

Here two letters mean a tensor product. This yields the following **tight ceiling for a separable output**, with $c=|\cos(\Phi/2)|$ and $s=|\sin(\Phi/2)|$.

$$
F\le B(\Phi)=
\begin{cases}
c & c\ge s,\\
1/(2s)& c<s.
\end{cases}
$$

For a product of Bloch vectors a,b, Cauchy–Schwarz bounds $|a_y b_z+a_z b_y|$ by $\sqrt{1-a_x^2}\sqrt{1-b_x^2}$. Bound the product by the mean of its two squares. The result is at most the maximum on [0,1] of $c x+s(1-x^2)/2$. Its maximizer is 1 if c ≥ s and c/s otherwise. Convexity extends this to every separable state.

To attain the bound use the optimal X component on both qubits with the sign of the cosine. Place the remaining components along Y and Z respectively with signs maximizing the second term. Average over simultaneous reversal of both transverse components and interchange of the two qubits. The mixture is explicitly separable, has uniform diagonal, and saturates all four projections. Four times that state is a valid C. Thus the bound is sharp for this aggregate even with the path constraint. A smaller F is inconclusive.

## Numerical consequence and falsification

For the [reference setting](out/experiment.tsv), Φ = −2.140462 rad, the ceiling is 0.569923. Under the **assumed** visibility floor 0.85, local phase errors ≤0.15 rad and error in Φ ≤0.10 rad, the predicted average projection is ≥0.85 cos(0.15) cos(0.05) = 0.839405. Opposite edge orientations cancel the sine error term for each qubit. The local channels and visibility are taken to be the same for the two edges of each orientation. This lower bound is a model prediction. The separability ceiling needs none of those visibility assumptions.

A lower confidence bound on F exceeding the ceiling certifies an entangling prediction conditional on a common channel. For N independent ±1 readings per edge, a one-sided 99% bound is the measured mean minus $\sqrt{\log(100)/(2N)}$ for preselected settings and trusted phases. Account separately for calibration bias, preparation drift, path leakage and uncertainty in Φ. The [numerical checks](out/channels.tsv) verify the ceiling, saturation and channel identity at the three settings and 129 other phases, using [explicit matrices](channel.py). Only the reference setting clears the ceiling under the assumed lower bound.

One direct test of the common-channel assumption is to measure H on the balanced pair as well. Its expectation must equal the mean of the four edge projections. A reproducible discrepancy beyond errors rules out that shared path-preserving description, including its state-preparation and calibration assumptions. A match cannot single out a mediator or a high-energy theory. [Discussion of the locality issue](https://doi.org/10.1103/r8ry-sp35).
