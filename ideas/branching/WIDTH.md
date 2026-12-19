# Additional dimension check

The 16-cell CPU smoke test showed identical outcomes in several cells after rescaling nuisance variables. This can follow directly from the linear algebra. For a full-rank centred design X and invertible coordinate transform A,

$$
(XA)^{+}=A^{-1}X^{+},\qquad (HA)(XA)^+=HX^+.
$$

Thus for a fixed starting response the entire sequence of sample projections is invariant under this change of coordinates, including at held-out rows H. Rescaling nuisance variables before an orthogonal rotation is such a change. The sign estimate uses a response-weighted eigendecomposition which can change under rescaling, so the full estimator need not be invariant.

Before the 100 confirmation seeds are run, add a separate descriptive check. Keep the original confirm stage and decision rules intact. At SD 1 pair each primary cell with a second version adding 128 new independent nuisance coordinates and applying a fresh orthogonal rotation to all 256 inputs. Keep latent signs, existing nuisances, intervention pairs, splits and noisy responses fixed. The 200 extra cells use the same 100 seeds. They are paired observations, never extra independent replicates. Report MSE, rare error and intervention error changes within seed and between-method differences at width 256. No additional confirmatory tests. Include one smoke seed at both widths to test pairing.
