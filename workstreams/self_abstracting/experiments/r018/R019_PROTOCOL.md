# R019 · Orthogonality of predictive contributions

21 December 2026 · [Prompts](https://github.com/jutaipal/self-abstracting-networks/blob/27bbd74/prompts/2026-12-21-r019/prompts.json)

For any additive decomposition, stack observations and outputs into rows of P, with one column per predictive contribution. Columns can come from different levels of abstraction. For a positive Fisher metric W on these rows, define

$$
G=P^T W P,\quad S=(G+\epsilon I)^{1/2},\quad Q=P S^{-1}.
$$

Use the symmetric positive root, so reordering columns simply reorders the result. Then $QS=P$ and $Q^TWQ=I-\epsilon S^{-2}$. The columns of $Q\,\mathrm{diag}(S\mathbf 1)$ are mutually orthogonal for zero ridge and sum to the original prediction. At positive ridge the augmented basis stacking Q above $\sqrt\epsilon S^{-1}$ is exactly orthonormal in metric diag(W,I). Prediction space alone has a defect, measurable even if the reconstruction is perfect. Dependent columns cannot all become orthonormal in their original span. Recover the original named features with S before interpreting individual evidence. Orthogonality in prediction space is local to the training distribution and metric. It is not statistical independence.

The root derivative satisfies $S\,dS+dS\,S=dG$. In its eigenbasis divide entry ij by $s_i+s_j$, which stays positive even for repeated eigenvalues. Keep this derivative for reverse mode as well. All transforms act on the discovery fit only. Retain S for reversal and reuse the same transform on new rows.

## Locked exploratory test

Whitening with exact reconstruction cannot change predictive accuracy. Test separately whether allowing shared directions to predict while suppressing unsupported contrasts helps. On the orthogonal representation apply the smooth filter $F=G(G+I)^{-1}$ to the original prediction coordinates $S\mathbf1$. For two equal-energy columns of energy a and correlation c, sum and contrast retain fractions $a(1\pm c)/(1+a(1\pm c))$. A weak contrast can reopen continuously as its energy rises. This is a heuristic in unit-noise score units, not a test of significance. A diagonal-only filter on named columns controls for ordinary shrinkage.

Use frozen R018b two-axis revision, seeds 19000–19015, n=512 discovery, 512 confirmation and 2,048 test rows in all five original scenarios. Use W=I for Gaussian outputs. Include the general fit as one column alongside all 64 candidate contributions for orthogonality. Leave the general contribution unattenuated in the filter comparison, as it is already orthogonal to all residual columns. Use ridge 1e−8 for the transform. Compare unchanged R018b, exact reconstruction, diagonal shrinkage and full filter. Measure independent excess MSE and independently confirmed weak counts using the original top-12 directional rule, including rare and product components. A feature rescaled by a positive scalar can change its shortlist rank but not its confirmation direction. Report numerical error, nulls and failures. No biological data or large sweep.
