# Statistically supported representational abstraction

Working hypothesis: signal often admits compact computational descriptions while sampling noise is less reusable. This is an inductive bias, not a law: structured noise and irreducibly complex signal are counterexamples.

A representation R defines a predictive family F_R, a code length C(R), and a learning procedure A_R. Seek a short representation with acceptable population prediction risk, while preserving useful residuals. An exact rewrite preserves the computed function but need not preserve subsequent learning dynamics. Approximate abstraction requires independent evidence that its predictive loss increase is tolerable; particularisation requires evidence of improvement beyond the existing representation. Lack of significance is not evidence of equivalence. Use paired loss contrasts on independent observations, simultaneous confidence bounds or appropriately calibrated sequential testing, and retain an uncertain state. Description length should include the primitives, graph, parameters and residuals, not just parameter count.

A useful extension is to evaluate future learning regret: expected held-out loss after A_R adapts to a small independent batch, relative to a less constrained learner. In whitened linear regression, the irreducible approximation loss of restricting a target coefficient w to an orthogonal subspace U is exactly ||(I-UU^T)w||^2; finite-sample estimation variance trades against this loss. The analogous nonlinear tangent-space gradient projection is only a local proxy, not a general guarantee. Candidate subspaces can be proposed by algebraic rewrites, joint jumps, or learned primitives, and tested without storing every memorised state.

## Prior art and novelty limits

- MDL (Rissanen, 1978, https://doi.org/10.1016/0005-1098(78)90005-5), structural risk minimisation and information bottleneck already address simplicity/generalisation.
- Webb (2007, https://doi.org/10.1007/s10994-007-5006-x) and Hämäläinen & Webb (2019, https://doi.org/10.1007/s10618-018-0590-x) already address statistically supported pattern discovery and redundant specialisations.
- Ferrari & Yang (2015, https://www3.stat.sinica.edu.tw/statistica/oldpdf/A25n418.pdf) already study model-selection confidence sets.
- DreamCoder (Ellis et al., 2021, https://doi.org/10.1145/3453483.3454080) already learns reusable primitives through wake/sleep library learning.
- Sparse reduced-rank regression already combines learned subspaces and sparsity (https://doi.org/10.1080/01621459.2012.734178).

The proposed framework is not a new statistical principle. A candidate contribution would be statistically calibrated, autonomous discovery and replacement of computational subspaces, preserving multiple general rules, supported residuals, and subsequent adaptation. Test against existing model selection, low-rank and sparse methods, random proposals and direct training with the same final representation. Seek predictive/complexity Pareto improvements or a recovery theorem under stated assumptions; report failures and avoid novelty claims based merely on combining known techniques.
