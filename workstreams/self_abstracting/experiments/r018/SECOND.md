# R018b · Recursive abstraction of the private residual

The first pilot suggested that a single learned direction can lock onto the wrong family. Test a second learned direction within its orthogonal complement. This is a new hypothesis motivated by the pilot. The first experiment stands unchanged.

For each held-out feature j, use its first fitted unit axis u, $S=I-uu^T$, and scatter $C=\sum_{i\ne j}z_i z_i^T$. Set

$$
v=\mathrm{normalize}[(I+SCS)^{32} Ju],\quad
J=\begin{pmatrix}0&-I\\ I&0\end{pmatrix}.
$$

Even output dimension permits a continuous, nonzero perpendicular initial vector because $J^T=-J$ and $J^TJ=I$. The power preserves the complement. Use normalised squaring and project again before normalisation to limit floating-point error. Thus $z_j=uu^Tz_j+vv^Tz_j+Sz_j-vv^Tz_j$ is reversible and pairwise orthogonal. Learn the second abstraction from the unattenuated residual even when it had little permission to predict. No true axes enter the fit.

Apply the same scalar gate to both axes and the original private rule with k−2 degrees of freedom to the remaining residual. Interpolate the original and two-axis predictions by $\sigma((v^TCv-150)/12)$. The cutoff is a heuristic for d=64,k=12. The independent-noise spectral edge estimate $(\sqrt{63}+\sqrt{11})^2$ is about 127, and correlation and selected axes invalidate any literal null threshold. The gate is not a test. Independent confirmation remains mandatory.

Freeze 24 fresh paired seeds 18100–18123 at 512 discovery and 512 confirmation, same generator, splitting, test, shortlist and controls. Primary comparison in the **competing** case is two-axis revision vs original revision, evaluated on confirmed weak count and excess MSE. Matched one-pass two-axis model checks whether iterative reweighting is needed. Rank-two reduced-rank regression controls for subspace expansion. Repeat all initial comparators and adverse cases, including independent directions. Check predicted and realised recovery separately and record the cost of fitting each method. This small follow-up is exploratory. No parameter tuning on these seeds.
