# Predeclared held-out context experiment

17 Dec 2026. Before running: 48 independent seeds 26101–26148;
d=24, rank=4, 6+6 TF-state nodes, observed 18 edges (b=a,a+1,a+2
modulo 6); held-out edge (a=0,b=3). The source graph is connected.
Each node has independent Gaussian coefficients (variance .5) in
the true four-dimensional interaction subspace; edge effects are
sums. Source singleton evidence consists of 48 noisy coefficient
vectors in an old rank-four subspace, noise SD .25; observed pair
residual coefficient vectors have SD .45. These are idealized
sufficient statistics, not raw source DNA or expression measurements;
the common parent predictor is assumed removed. All models have
access to exactly these source statistics except target-only ridge.
Target responses are raw Gaussian designs with additive SD 1 noise.
Target prefix sizes 0,4,8,16,32,64,128; target error .5 fixed in advance.

Three conditions: stable (old subspace correct), revised (two of
four old directions replaced by orthogonal directions), private
(revised plus target-specific squared energy 4 orthogonal to new
span). Reuse same seed and random designs across scenarios. Compare
frozen singleton PCA, reconstructed pair-residual PCA (identical
to ordinary interaction PCA, no special nonlinear algorithm), and
an adaptive revision which chooses old/new using leave-one-edge-out
source prediction error, no target labels. All have rank four,
same graph and target ridge. Additional baselines: full isotropic
graph transfer, graph transfer with conventional empirical pair
covariance prior, and target-only ridge. Hybrid adaptive bank
retains private variance .025; oracle true interaction subspace
included. Known source noise, rank and coefficient prior variance
are granted; all hyperparameters fixed, no target test tuning.
Target-only prior variance (4+private energy)/24 is oracle-tuned
for total signal scale. Evaluate conditional population squared
coefficient error, zero-shot and sample curves; record first tested
n reaching mean .5. Count choices of revised bank and bias loss.
Do not claim that stable/revised model-selection ablation is a
complete recursive features-first algorithm. Prediction: revision
helps relative to frozen in revised case; no necessary gain vs
conventional empirical covariance/PCA; adaptive choice may make
errors, and private target should expose bias floor. Source costs
identical across transfer methods but not amortised over target-only.

Additionally compute unit-noise effective resistance of held-out
pair using graph least squares, compare to a shortest single path;
this is a deterministic variance comparison, not neural execution.
No new compute benchmark (previous note covers exact factor
execution). No inference of an unknown composition law.
