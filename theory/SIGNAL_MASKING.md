# Signal-induced masking and the learning schedule

## A simple finite-sample calculation

Strand A: discovery power, not a local-minimum theorem. Let u,v be orthogonal unit directions and X~N(0,I). Define U=(u^T X)^2-1 and V=(v^T X)^2-1. They are independent centered chi-square(1) variables, with E U^2=E V^2=2 and E V^4=60. Let Y=A U+s V+epsilon with independent zero-mean noise of variance sigma². A and s are fixed amplitudes. Both features are statistically identifiable and the population cross moment E[V Y]=2s does not depend on A.

Nevertheless, the **finite-sample** cross-moment estimator (1/n) sum V_i Y_i has variance

    (4 A² + 56 s² + 2 sigma²)/n.

This follows by expanding the variance, since E U=E epsilon=0, independence cancels all cross-covariances of A UV, s V² and V epsilon, and Var(V²)=60-4=56. A strong true computation therefore creates sampling noise in the discovery statistic for a weaker orthogonal computation, even with homoscedastic observation noise. It is not high-dimensional measurement noise in Y itself.

If an independent training split has supplied the correct u direction and coefficient estimate Ahat, condition on that estimate and evaluate the residual moment on new observations:

    E[V (Y-Ahat U) | Ahat]=2s,
    Var[(1/n) sum V_i(Y_i-Ahat U_i) | Ahat]
        = [4(A-Ahat)² + 56 s² + 2 sigma²]/n.

For |A-Ahat|<|A|, variance decreases without deleting the weak signal. With exactly removed A, the ratio of original to residual standard deviations is sqrt[(4 A²+56 s²+2 sigma²)/(56 s²+2 sigma²)]. At A=12,s=1.5,sigma=1 this is sqrt(704/128)=2.345; under the null s=0, it is 17. These are standard-deviation or moment SNR ratios, not exact detection-power ratios. A Gaussian approximation at sufficiently large n gives a related test-power improvement. If u is misestimated, residual bias and covariance need separate analysis; data-dependent reuse of the same observations also invalidates the above independent-split conditional law. The pilot uses same-A residual proposals with independent validation B and test C, not a cross-fitted formal test.

## Why the middle ground is plausible

The full raw observations contain the same information throughout. A correctly fitted partial representation can act as a nuisance predictor, so new proposals drawn from its residuals can have a much higher effective signal-to-noise ratio. A one-pass discovery bank might never include those directions. A fixed-graph local learner could represent them but can reach poor solutions, as earlier structural examples demonstrate. The new benchmark illustrates this combination empirically; it does not prove that the local optima in this specific model are strict, or that residual discovery is the only solution. Full conditional regression, variable projection, boosting, stagewise additive fitting and other constructive methods can exploit the same principle. If recursive features-first includes learning and refining directions between discovery rounds, it overlaps the proposed middle ground by definition.

## Results and limitations

See [masked-interactions experiment](experiments/masked_interactions/README.md): common direction amplitude ~12, weak 1.5, homogeneous observation noise, power-law context prevalence. Partial fitting -> residual proposal -> joint fitting outperforms broad one-pass plus joint fitting in 7/8 seeds and balanced best-of-three local optimizations in 8/8. Fresh ablations compare the same learned anchor with random expansion, raw bank, broad raw bank and residual expansion; residual wins 7/8 vs broad and 8/8 vs raw/random. Uniform prevalence also shows a separation; weaker masking does not consistently favor the same partial schedule. No universal improvement claim. The hypothesis is better prediction at constrained representation complexity, including supported rare rules. Next cross-fit proposals, unknown interaction family and real sequence/CNN residual tests. Full joint variable projection and optimized constructive baselines remain necessary.
