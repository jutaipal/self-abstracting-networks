# What the cubic operation actually guarantees

Write $B$ for a supported real matrix with input rows and output columns. Use absolute degrees $r_i=\sum_j |B_{ij}|$ and $c_j=\sum_i |B_{ij}|$. Ignore empty rows and columns and put them back as zeros. Set $S=D_r^{-1/2} B D_c^{-1/2}$.

**Proposition.** Hold the degrees fixed. Iterating $S \gets SS^\top S$ and undoing the scaling in the end has the following limit on each connected component of the bipartite support.

- If the signs factor as $\operatorname{sgn} B_{ij}=a_i b_j$ on all its edges, the limit is one hidden linear unit, with weights $a_i r_i$ into the unit and $b_j c_j/m$ out, where $m=\sum_i r_i$ on that component.
- Otherwise the limit is zero.

**Proof.** For unit vectors $x,y$, apply Cauchy–Schwarz to the edge-indexed vectors with entries $\sqrt{|B_{ij}|} x_i/\sqrt{r_i}$ and $\sqrt{|B_{ij}|}\operatorname{sgn}(B_{ij}) y_j/\sqrt{c_j}$. Each has norm one. Their inner product is $x^\top S y$, so no singular value exceeds one. Equality at positive one requires identical vectors. Connectedness then forces every scaled magnitude to equal $1/\sqrt{m}$ and the signs to factor. Conversely these factors give the singular vectors $a_i\sqrt{r_i/m}$ and $b_j\sqrt{c_j/m}$. They are unique up to simultaneous sign on that component. An SVD shows that $t$ steps raise each singular value to $3^t$. Only the unit value survives. Undoing the scaling gives the formula. ∎

In particular, every nonzero disjoint rank-one block is exactly fixed, regardless of its gain or size. The discarded normalised operator norm at step $t$ relative to the limit is the largest subunit singular value raised to $3^t$ (zero if none). A noisy bridge between two positive blocks eventually fuses them. A single inconsistent cycle in a connected block eventually kills it. A singleton always survives. This explains the risk of indefinite iteration. One finite pass need not give a compact map.

**Connection to attention.** In weight coordinates one step equals $B D_c^{-1}B^\top D_r^{-1}B$. This mixes input rows according to shared destinations. It includes backtracking terms even on an isolated connection. Positive $B$ gives a mass-preserving diffusion. Signed weights can cancel. This is distinct from the hard spectral truncation and amplitude refit in [the first experiment](LAYER.md).
