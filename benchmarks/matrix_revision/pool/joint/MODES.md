# Revisable directions and retained predictions

See README.md for the generator, paired controls and intervention definitions. This is a synthetic extension. All effects in a context are orthogonal by construction. No direction, peer identity or test label is supplied to the estimator. Nuisance amplitude is 120 times noise standard deviation with a supplied imperfect tangent basis. The main setting has 384 fitting and 192 calibration observations per task plus 512 untouched test rows. Timings are per 12-task fit, exclude scoring and are approximate.

## Algebra

For each task, let Q(M) be the centered quadratic response xᵀMx − tr(M) and K(r) the empirical mean of (r − mean r)xxᵀ. For standard independent Gaussian coordinates the population K applied to Q(B) is 2B by fourth moments. For attention A from the original training signatures, the shared update is

    H = M + (1/8) A K(y − Q(M))
    F = I − H² / (tr(H²) + ε)
    M_next = H − H F^p

A mixes tasks, while powers are within each task. The local pass uses identity attention and targets the training residual after scalar regression on the shared fit. Each pass runs 16 iterations. Each eigenvalue t of H is multiplied by 1 − (1 − t²/(||H||²_F + ε))^p, between zero and one. Repeated squaring uses three or five products for p=8 or 32. This filters the accumulated estimate. Future updates can change the basis or restore previously attenuated modes. Spectral attenuation is not a convergence or optimality proof. The larger shared exponent admits smaller directions and was chosen after the initial pilot. Its rationale weakens for dependent or unrelated tasks.

Light keeps the last shared (32) and local (8) matrices. Open keeps iterations 4 and 16 of both. This is freedom to reweight snapshots, not arbitrary independent control of every eigenvalue. Refitting with exponent 8 everywhere (reopen), shuffled attention (scramble for light), separate local fits (refit), stacking those fits (restack), and extra filtered copies (bank) test alternatives. Fallback adds the previous local fit to open.

On calibration rows, normalize each prediction column of Z and use ridge Gram G = ZᵀZ + 0.05I. With d columns, start C = I/d and repeat C ← C(2I − GC) ten times. The inverse residual squares each iteration. Since eigenvalues of G lie in [0.05,d+0.05], the start contracts even with redundant columns. Combine matrices using CZᵀy adjusted for normalization. Energy scales the entire fallback prediction by sigmoid(gain/2 − d), where gain is calibration reduction in squared error divided by residual mean square. This is a heuristic, not independent confirmation of each component. Smooth operations throughout the fitted model. Assignment and eigenvectors are only used to score the model.

## Evidence and failures

- Seeds 26001–26016. Primary shared test MSE light 0.374 vs stack 0.510. Paired difference −0.136 (95% t interval −0.155 to −0.116). Open further reduced MSE by 0.053 (0.044–0.062 reduction) and raised weak intervention recovery from 68% to 88%, with unchanged 68% private intervention recovery. Compared to light, open's signed private axis rate fell slightly, 63% to 60%. At 192 training rows open found only 2.6% of private axes. Unrelated weak recovery fell to 6%. See modes_fresh_means.tsv.
- Separate seeds 28001–28016. Energy vs stack MSE 0.336 vs 0.529, difference −0.193 (−0.204 to −0.182). Signed private axis recovery 65% vs 17%, mean signed axes 3.34 vs 2.88 of four. Weak response recovery 91% vs 100%, private response 69% vs 31%. Local alone retained 82% private responses but only 53% private axes. False power 0.185 vs 0.290 under sharing, 0.011 vs 0.027 on joint permutation. Under permutation energy vs local difference −0.0023 (−0.0088 to +0.0041). No clear superiority over local there. Attention still assigned 99% mass to the true group under this null. It cannot certify mechanisms.
- Gains on signals came mainly from retained revisions. Gating left real-signal results virtually unchanged but reduced permutation power from 0.053 for fallback. Unrelated private response recovery rose from 18% open to 36% fallback, far below local 85%. Aligned with correlated noise, energy MSE 0.514 vs stack 0.835. Compute cost in shared case 81 vs 16 ms. Secondary comparisons are exploratory. Confidence intervals are descriptive over seeds without multiplicity correction.
- Limitation for the next experiment: a global evidence gate passes weak false components whenever a strong component is present. Test conditional evidence under partially null mixtures with matched local controls. Distinguish direction discovery from amplitude recovery throughout.

## Run

From this directory use NumPy, SciPy and pandas. The initial pilot is preserved at e8caafb. Raw tables contain per-seed averages over the 12 dependent contexts. Both checks replay the first shared seed. modes_check.py also verifies rotation equivariance and agreement with a direct ridge solve under exact column duplication.

    export OPENBLAS_NUM_THREADS=1
    nohup bash -ec 'python modes.py fresh && python modes_check.py && python fallback.py && python fallback_check.py' > modes_run.log 2>&1 &
