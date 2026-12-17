# Predeclared nonlinear composition experiment

17 Dec 2026. 32 fresh seeds 26301–26332. Six binary TFs, 24-dimensional
whitened sequence coefficient vectors, rank four. Source contexts
include all 22 Boolean vertices of size <=2; all triples and quadruples
(35 vertices) held out. Each source vertex has three independent
coefficient-vector measurements (D,C,F, Gaussian SD .35 each).
48 independent noisy old-feature source vectors (SD .25) identify an
old span. This is idealized sufficient-statistic data, not raw DNA
or actual TF labels. Source context monomial design through degree
two supplied to every interaction model; active pair identities not.

Truth: baseline and six main effects in old four-dimensional span
(independent Gaussian coefficients SD .5); five of 15 pair terms
chosen uniformly without replacement; active pair coefficients SD
1.2 in a shared rank-four span. Four paired scenarios: additive
(no pair), stable (pair span same as old), revised (two old
directions replaced by two orthogonal ones), private triple (same
source data and pair truth as revised, plus independent orthogonal
effect of energy 4 on all contexts containing TFs 0,1,2).
No source information about this private triple; all source
statistics identical to revised. Target context {0,1,2}, raw
Gaussian input vectors, noise SD 1, prefixes 0,4,16,64,128;
evaluate excess squared coefficient error. Also score mean zero-shot
error across all 35 held-out contexts and pair coefficient error.
Reuse random seeds/designs across conditions.

Fit all source methods by the same joint Gaussian ridge objective
on mean of D,C,F. Main coefficients share the same estimated old-span
prior (variance .5 inside, .01 outside); pair prior variance .48
within a learned rank-four bank (mixture prior expected variance
of active effects), or .08 per coordinate for full isotropic.
Compare additive only, frozen old bank, pair PCA from D contrasts,
partial revision (k=0..4 restricted old and complement eigenvectors,
plus unrestricted pair PCA), continuous covariance regularization
(C_D+gamma P_old, gamma=0,.25,.5,1,2,4, infinity), full isotropic
joint ridge, and full empirical pair covariance ridge (subtract
known contrast noise, floor .02). All bank choices use C contrasts
to score prediction from D contrasts (fixed shrink .65). No target
label tuning. The main prior variance is deliberately fixed, not
oracle optimized. Also include oracle true pair span and support,
not true coefficients. Source graph law, noise and rank supplied.

Independent F projected contrast tests for each of 15 pair
identities, Laurent-Massart bound at alpha .05 per method; compare
frozen, partial and full-coordinate tests. FWER is per pipeline,
not simultaneous across the three reported pipelines. Record true
and false discoveries. Additional partial-certified model uses only
confirmed pairs. All fitting subsequently uses pooled source data;
the significance certificate is for the pair null, not the risk of
the fitted endpoint. No claim of unbiased selected coefficient
estimates. No extra target validation. Adapt each zero-shot prediction
with the identical full-coordinate ridge prior centered at that
prediction, variance .2; target-only uses mean zero and same
variance .2. This fixed common adaptation can be suboptimal,
particularly for large private effects. Record first target prefix
with mean excess error <=1.0, chosen before execution. Report
negative results and no tuning on held-out targets. No matched
source training compute; conventional shrinkage/partial are
standard constrained PCA estimators.

Predictions: revised partial bank may improve on frozen bank at same
rank; strong joint and continuous shrinkage comparators may match
or exceed it. Independent confirmation protects against false pair
calls but may lose genuine weak effects. Low-order data cannot
identify a private triple; quantify loss and adaptation rather than
claim generalization of an unknown composition law. This is a
supplied degree-two language and unknown active interaction
support, not general grammar learning or neural graph rewriting.