# Which part of a learned graph transfers without its sign?

A training result may specify how to compute a feature without revealing its sign in a new context. If that feature enters **before a nonlinearity**, setting the coefficient to its mean can erase a predictable change.

## The exact statement

Let $p$ and $m$ be the two possible **whole-model** predictions. For any predicted vector $q$ the equally weighted squared error is

$$\tfrac12\big(\|p-q\|^2+\|m-q\|^2\big)
=\tfrac14\|p-m\|^2+\|\tfrac12(p+m)-q\|^2.$$

Expand both squares. The first term is irreducible given these two equally likely possibilities. Their midpoint minimises the average error and also the larger of the two errors, since it attains the lower bound on that maximum given by the optimal average. **A fitted prediction improves on the baseline exactly when it is closer to the true midpoint.** For an affine injection with unknown symmetric sign the midpoint equals the baseline. For a square applied after the edit,

$$\tfrac12\big((h+az)^2+(h-az)^2\big)=h^2+a^2z^2.$$

The transferable term is the part unchanged by reversing the sign. No theorem says it must be present. One can lose the sign while retaining predictive information about the output. The graph placement controls this distinction. A prior probability other than one half changes the mean-optimal answer. The minimax answer for two fixed worlds still holds.

[SymmetricTransfer.lean](SymmetricTransfer.lean) verifies these identities, optimality, attainment and the comparison with a baseline for finite integer vectors with denominators cleared. It adds eight theorems to [the 11 admission results](JointAdmission.lean). Lean 4.16.0 uses no choice or admitted proof. Axiom output is in results/transfer_lean.txt.

## What happened

The [locked protocol](GRAPH_PROTOCOL.md) used 128 independent panels, six source contexts and balanced hidden signs. The target distribution has denser graphs. At four source discovery graphs per context and two independent confirmation graphs, the learner retained the correct interior feature and site on **100/128** panels. It ranked the right site first on **126/128**. The sign measure counted rejections as failures and reached 91.1%. At one discovery graph per context the exact admission rate fell to 68/128.

| New-context information | At local mean | After square | Before neighbour reduction |
|---|---:|---:|---:|
| Sign-averaged coefficient or rollback | .00945 | .01936 | .00127 |
| Flexible output readout | .00330 | .01952 | .00131 |
| Expanded readout given hidden field | .00300 | .01953 | .00132 |
| Average of learned program outputs | **.00269** | .01936 | **.00108** |
| One labelled graph, 24 nodes | .00156 | .00239 | .00082 |
| True midpoint, unknown sign | .00236 | .01936 | .00107 |
| Learned program, true sign | .00043 | .00023 | .00012 |

Values are mean clean squared errors. The primary decrease for interior injection was .00676, paired 95% bootstrap interval .00572–.00785, or **71.6%** of rollback error. Against the expanded readout the reduction was just .00031 (.00018–.00046). The known parent, mask grammar and symmetric sign model make this favourable to the writer. The exact nonlinear identity holds independently of that benchmark.

Interior effects occurred on 8.08% of test nodes. On affected nodes, averaging program outputs reduced error from .11659 to .03245. Catastrophic errors above .30 fell from 2.416% to .747%, with mean severity among affected panels .488 to .412. The late control showed no cold benefit. Its one-anchor gain required target labels. The upstream case was harder because averaging over neighbours dilutes rare contributions.

At the larger budget, 4/128 block-permuted and 6/128 pure-noise panels admitted the selected edit. The smaller budget gave 2/128 and 3/128. Discovery by itself always proposed an expression. Exact feature IDs under the null have no meaning. Both splits and the veto matter. No claim about generic unknown operators, causal graph reconstruction or unseen biological contexts follows.

Reproduce with the commands in the branch guide. The 1,280 cases took 60 s elapsed on one CPU worker, including 35.7 s of fitting. The numerical test compares all 420 shadow ASTs to the discovery specialisation. The parent is immutable and each returned prediction can revert to it. The gate acts on output differences, so deploying a merged internal mutation would require a fresh equivalence check.
