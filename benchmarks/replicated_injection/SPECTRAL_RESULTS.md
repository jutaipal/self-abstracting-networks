# A sign is only the first ambiguous direction

The [new matrix-free implementation](https://github.com/jutaipal/self-abstracting-networks/blob/c8cb37c4cbb6d3bb5f9810707295436e27e0ce82/san/lang/spectral.py) arrived during this study. This exploratory audit calls its actual Fiedler function. It leaves that branch unchanged. [Reproducer](spectral_trial.py) · [small reference](spectral_orbit.py) · [raw rows](results/spectral.tsv.gz).

## Failure and a transferable feature

The parent uses $n v_i^2$ for a unit eigenvector $v$ at the first nontrivial eigenvalue of the symmetric normalised graph Laplacian. Reversing its sign leaves this number unchanged. The eigenvalue can have multiplicity $k>1$. In that case a solver may produce **any unit vector in the eigenspace**, even with vanishing residual.

On a cycle, the two normalised sine and cosine modes both solve the same equation. A squared cosine varies around the ring. Every node is equivalent under a graph automorphism, so any deterministic node score that transforms correctly under relabelling must be constant on this graph. A sign fix cannot meet this requirement. Deflating the constant mode leaves this ambiguity intact.

Let $U$ have $k$ orthonormal columns spanning the **whole cluster**. Define node and edge energy

$$e_i=\frac nk\|U_{i,:}\|^2,\qquad
d_{ij}=\frac nk\|U_{i,:}-U_{j,:}\|^2.$$

A relabelling by $P$ gives a basis $PUQ$ for some orthogonal $Q$. Both formulas commute with relabelling because right multiplication by $Q$ preserves row norms and distances. Their weighted local edge average shares the property. The edge score uses squared differences. It is a different descriptor from the original absolute gradient. The node energy reduces exactly to the original when $k=1$. It averages to one and can be nonconstant on graphs with multiple orbits.

## Why it also predicts

Consider hidden unit direction $\theta$, feature $z_i=\sqrt n\, U_{i,:}\theta$ and outcome $(h_i+a z_i)^2$. If the conditional first moment is zero and the second moment is $I/k$, the mean outcome is $h_i^2+a^2 e_i$. This holds for uniform directions on the sphere and for a uniform choice among the $2k$ signed coordinate axes. Predicting $h_i^2+a^2 f_i$ instead costs exactly $a^4(f_i-e_i)^2$ in expected squared error. This claim uses the specified moments. If the direction is known up to its sign, retaining that axis can be strictly better by the same amount. A repeated eigenvalue alone imposes no distribution on the hidden state.

[OrbitTransfer.lean](OrbitTransfer.lean) verifies the finite risk identity, optimality of a centred prediction and the balanced signed-axis moment identity with common denominators cleared. Orthogonal invariance and the sphere calculation above are algebra on real matrices, outside the Lean result. The earlier [two-sign result](GRAPH_RESULTS.md) also proves a minimax statement. No such general minimax claim is made here.

## Numerical audit

The unit is a constructed graph, with 32 seeded permutation checks per graph. Reversing a permutation compares predictions on the same physical nodes. Values below are the maximum absolute score change over all tested nodes and relabellings for the indicated graph.

| Graph | Nodes | Rank | Single vector | Full cluster | Maximum parent residual |
|---|---:|---:|---:|---:|---:|
| Cycle | 128 | 2 | 1.999 | 4.0e−13 | 1.2e−9 |
| Cycle with one pendant at each vertex | 256 | 2 | 2.996 | 1.2e−12 | 6.0e−10 |
| Complete bipartite, 5 and 17 | 22 | 20 | 14.361 | 2.7e−15 | 5.0e−16 |
| Path | 128 | 1 | 2.1e−8 | 1.5e−12 | 2.5e−10 |

The pendant graph retained a node-energy range of 0.999 after averaging. The reference did not solve invariance by assigning a constant everywhere. For a cycle with $a=.4$, the excess mean loss from one mode was .0128 under the balanced axis model. The aligned-axis counterexample reverses this advantage. These are deterministic checks of a proposed response function, separate from independently learned prediction on the [420-program benchmark](GRAPH_PROTOCOL.md). The 352 checks cover eleven graphs. They do not estimate a prevalence.

A second edge case is a triangle. The upstream small-graph shortcut returns an all-zero vector, eigenvalue 0 and residual 0. The actual first nontrivial eigenvalue is 1.5. A zero vector always passes the residual equation. Check unit norm as well.

## Integration limit

The dense reference stops at 512 vertices. It declines isolated vertices, asymmetric or disconnected graphs, and narrow gaps outside its tolerance for equality. Floating-point clustering is a diagnostic. It cannot certify exact multiplicity. For sparse deployment, require the caller to supply a complete, separated subspace or decline the feature. The row and edge reductions can then use $O(k(n+|E|))$ operations without a dense projector. A sparse eigensolver that returns a small residual for one vector has not yet supplied that subspace.
