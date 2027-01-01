# Precedents for H-ASA decomposition and learning a language

This is a targeted comparison with primary literature on the mechanisms in the [unified API snapshot](https://github.com/jutaipal/self-abstracting-networks/tree/65ebd3ce548a2f71b6820e1cf6ae8c5597413342). It does not establish priority for the combined architecture. There are several distinct operations that might be called decomposition.

## Closest matches in the code

| H-ASA operation | Precedent and scope |
|---|---|
| [Greedy symbolic projection](../../san/hasa/math_graph_projector.py#L683) chooses a basis column by normalized residual correlation and jointly refits selected columns. | Pati, Rezaiifar & Krishnaprasad (1993), [orthogonal matching pursuit](https://doi.org/10.1109/ACSSC.1993.342465). This is the direct algorithmic precedent, named in the code. The projector also quantizes coefficients and can replace selected terms. Orthogonality of a least-squares residual need not survive quantization. |
| [Cumulative orthogonal peeling](../../san/hasa/topology.py#L494) constructs blocks from selected features and centered squares, projects out previously selected directions and takes a truncated SVD. | [Block orthogonal matching pursuit](https://arxiv.org/abs/0906.3173) is a close algebraic relative. The peeler selects groups from dependence and distributional diagnostics and constructs the blocks from data. The block-recovery guarantees of Eldar, Kuppinger & Bölcskei require assumptions that need separate verification. |
| [Reversible removal and recovery](../../san/hasa/topology.py#L1228) permits previously removed features to re-enter a search. | Zhang, [adaptive forward-backward greedy learning](https://www.tongzhang-ml.org/papers/it11-foba.pdf), shows how backward deletions can correct forward feature choices. The SAN evidence check for dormant candidates has a separate role. |
| Predictive decomposition into several local theories followed by consolidation | Wu & Tegmark (2019), [Toward an AI Physicist for Unsupervised Learning](https://arxiv.org/abs/1810.10525), learns both local predictive laws and their domains, simplifies and unifies them, and reuses prior theories. This is the closest conceptual precedent I found for the broader objective. [AI Feynman 2.0](https://proceedings.neurips.cc/paper/2020/hash/33a854e247155d590883b93bca53848a-Abstract.html) also recovers modular structure in a formula's computational graph. |
| Sparse laws in a supplied language | Brunton, Proctor & Kutz (2016), [SINDy](https://pmc.ncbi.nlm.nih.gov/articles/PMC4839439/), makes the dependence on a suitable candidate basis explicit. Schmidt & Lipson (2009), [free-form natural laws](https://pubmed.ncbi.nlm.nih.gov/19342586/), search for conserved relations from experimental observations. |

For the peeler, let $X$ denote the standardized observations and $U_i$ the mutually orthogonal retained blocks with orthonormal columns. The reconstruction identity is

$$
X=\sum_i U_iU_i^\top X+\left(I-\sum_i U_iU_i^\top\right)X.
$$

This identity follows from linear algebra. Keeping all components plus a full residual can increase storage. A compression claim must also price the basis, selectors, coefficients, precision and residual. A mechanism claim needs transfer or intervention checks.

## Closest precedents for the next step

- **Axioms from finite observations.** The [Duquenne–Guigues basis](https://doi.org/10.1016/j.dam.2007.04.014) minimizes the number of implications for a formal context under fixed inference rules. Minimum implication count and minimum encoded length are different objectives. [Angluin, Frazier & Pitt](https://doi.org/10.1007/BF00992675) study learning Horn theories with queries. [QuickSpec](https://research.chalmers.se/en/publication/525705) generates compact equational conjectures given functions and tests. Each starts with an explicit language or inference system.
- **Learning and compressing primitives.** [DreamCoder](https://arxiv.org/abs/2006.08381) learns reusable symbolic abstractions and a search policy across tasks. [Stitch](https://arxiv.org/abs/2211.16605) finds library functions that compress an existing program corpus. Both suggest pricing a new operator by the savings it delivers over multiple programs after its definition has been paid for.
- **Inventing tests.** [Bongard & Lipson (2007)](https://pmc.ncbi.nlm.nih.gov/articles/PMC1891254/) alternated symbolic model fitting with designing experiments that induce disagreement between rival predictions. This is an especially relevant baseline for a director that can propose new measurements.

## What to compare next

Benchmark the combination of reversible exploration, independent permission to affect predictions, and revision of the language itself. Give OMP with replacement, a symbolic regression system and the full H-ASA combination the same information and cost limits. Compare the full method with frozen primitives, randomized probes and no accumulated library. Evaluate on fresh families and report both the gain from a good supplied vocabulary and any gain from learning one. This would make the contribution of the integration measurable.
