# Recovering operations from the responses of a whole system

[Results and limitations](README.md) · [Executable construction](recover.hpp) · [Original specification](DESIGN.md)

This is a proposed derivation for a restricted function class. No novelty or machine-verified proof claim. The intervention oracle answers a chosen input with its final output. Passive samples alone need not supply those inputs. A surrogate oracle teaches us the surrogate's computation, which requires independent testing against the actual system.

## Claim

Let $f$ have $n\ge2$ inputs of $q$ levels each and $q$ output states. Assume a rooted binary tree of deterministic operations uses each input once. Each edge carries at most $q$ states. No operation tables, states, order, symmetry, balanced shape or hidden observations are supplied. There is a known baseline. Each input swept alone with all others at baseline must attain every output state.

Then a program computing $f$ on **every** input can be reconstructed from at most

$$
1+n(q-1)+{n\choose2}(q-1)^2+2{n\choose3}
$$

noise-free final-output measurements. The number of possible full inputs is $q^n$. This bounds measurements, not arithmetic or black-box training data. The program need not have the original physical wiring or minimal description length.

### 1. Use observable coordinates for hidden states

Write $e$ for the baseline output. Label every input level by the response it generates alone. Label an internal state by the response it produces with all side branches on its path to the root fixed at baseline. Every such map is onto because any descendant single sweep is onto. The edge has at most $q$ states, so the map is bijective. Thus each hidden node can be expressed in final-output coordinates. Every node operation in these coordinates has a two-sided identity $e$. The change of coordinates can differ at every node.

Sweep inputs $i,j$ together to obtain the ordered table $B_{ij}(x,y)$. With all others at baseline, only their lowest common ancestor combines two nontrivial arguments. Its normalized table is precisely $B_{ij}$ with the arguments in the indicated order. No global invertibility of that table is needed.

### 2. Ask for a triple only when it could change a decision

For a triple $i,j,k$ there are at most three different response functions. If $i,j$ combine first in the induced tree, then $B_{ik}=B_{jk}$ as ordered tables and the response is

$$
H_{ij|k}(x,y,z)=B_{ik}(B_{ij}(x,y),z).
$$

Permute the indices and arguments to obtain the other two possibilities. Discard groupings contradicting pair tables. Search the *computed* tables for a setting where surviving functions disagree. Ask the oracle there. Each such measurement eliminates at least one hypothesis, hence at most two measurements. Cache the entire set of surviving groupings for each unordered triple. If they agree everywhere, retain all. One should not infer the order of operations from an arbitrary tie break.

### 3. Why a local substitution can be used globally

Contract $i,j$ only when $ij|k$ survives for every other live $k$. Some pair always passes since any true sibling pair passes. The crucial case is when the chosen pair are not siblings.

In a realizing tree, orient the two subtrees at their common ancestor so one contains $i$, the other $j$. If the first subtree is nontrivial, write this fragment as $((A,B),C)$ with $i$ in A and $j$ in C. Pick any leaf $k$ in B. Single sweeps in A, B and C can independently realize arbitrary output-coordinate values $a,b,c$ in those subtrees. Their measured triple therefore gives the full identity

$$
B_{ij}(B_{ik}(a,b),c)=B_{ik}(B_{ij}(a,c),b).
$$

The left side is the actual fragment, the right side follows from the surviving grouping $ij|k$. This equality holds for all combinations of the three subtree states, so we can rotate the entire fragment from $((A,B),C)$ to $((A,C),B)$ without changing any output in any outside context. The path between $i$ and $j$ is now shorter. Apply the same argument on either side until they are siblings. Every rotation preserves the complete function and therefore all earlier measurements. Swapping child order in this argument transposes the table.

Record the gate $B_{ij}$, replace the pair by representative $i$, and set $j$ to baseline in the remaining problem. The reduced problem again satisfies the assumptions. All necessary measurements are restrictions of the original ones, so recursion incurs no further oracle cost beyond the stated bound. Induction completes the construction. The implementation tests possible contractions rather than materializing rotations.

### 4. Why double perturbations can contain zero wiring information

When every node uses the same commutative unital operation, every pair table is identical for **all** trees. A nonassociative table has a triple of values with two unequal bracketings. Permuting that witness distinguishes any two of the three possible closest pairs. This gives an ordinary rooted-triplet query using at most two measurements. If the operation is associative as well, all trees compute exactly the same function. Independent tests should reward the prediction and decline to identify the wiring.

In the homogeneous nonassociative case, insert leaves one at a time. Candidate attachment edges correspond to the nodes of the current tree including its stem. When there are $m>1$ possibilities, pick a deepest node whose subtree contains more than $m/2$ candidates. Each child has at most $\lfloor m/2\rfloor$, and the rest including the pivot at most $\lceil m/2\rceil$. Query one representative leaf from each child together with the new leaf. The closest pair identifies left, right or outside. If the best witness only separates one group, permute it to isolate the largest. The worst remaining count is at most $\lfloor2m/3\rfloor$. This gives $O(n\log n)$ triple measurements. A single pair table suffices **if** homogeneous reuse is assumed. Otherwise full pair tables or an independent challenge are needed. A finite challenge cannot certify the prior.

## Residuals after the tree breaks

A four-way modification that activates only when four specified inputs are off baseline is invisible to every measurement in the main claim. It need not belong to the class. Keep independent high-order challenges.

Suppose one measured discrepancy at $x^*$ has shift $d$ modulo $q$, and the set of inputs producing this shift is a Cartesian product $\prod_i S_i$. Then $a\in S_i$ iff changing only coordinate $i$ of $x^*$ to $a$ preserves the shift. Exactly $n(q-1)$ further noiseless queries suffice. This is worst-case sharp for arbitrary sets containing the witness if all other shifts are zero. There are $2^{n(q-1)}$ such supports and each query returns only one bit. The lower bound uses arbitrary sets, not the much smaller planted family.

For the pilot's single region, an optimistic passive comparison gives a useful bound. Give a learner the correct base, the shift and an independently sampled uniform positive witness, with the stated uniform random choice of two singleton and two three-value axes among twelve. Each of the four sets excludes the baseline. If the witness has $t\ge4$ nonbaseline coordinates, there are $\binom t2\binom{t-2}2\binom42^2\ge216$ equally likely supports. The witness is drawn uniformly inside a region of fixed size. With 60 additional uniform, independent, noise-free full inputs, the probability of even one additional positive is $1-(143/144)^{60}$. For any fixed input list, the all-negative transcript permits only one correct guess across all compatible hypotheses. The probability of exact recovery is therefore at most $1-(143/144)^{60}+1/216$, about 34.6%. This is a standalone comparison, not an empirical score or a bound for an adaptive search that already has a history of negatives.

If each nonzero shift identifies one product, a sweep can encounter another shift. Preserve this as a new witness. The implementation follows witnessed shifts. It can reach regions intersected by the actual sweeps. General graph adjacency does not suffice if the witness is far from the boundary. No local continuation can guarantee discovery of a disconnected region. Noise, nonproduct level sets, or multiple products sharing a shift break the guarantee. A missed or rejected region should remain an open residual.

## Related work and scope

- [Learning Arithmetic Read-Once Formulas](https://doi.org/10.1137/S009753979223664X) studies structural learning with an arithmetic grammar.
- [Krotov, On reducibility of n-ary quasigroups](https://arxiv.org/abs/math/0607284) studies decomposition via restrictions, close to the finite substitution question. Here bijectivity is assumed on baseline sweeps only.
- [Emamjomeh-Zadeh and Kempe, Adaptive Hierarchical Clustering Using Ordinal Queries](https://arxiv.org/abs/1708.00149) studies tree recovery given triplet answers. The special-case baseline here obtains those answers from response experiments.
- [Symbolic tree representations and modular decomposition](https://arxiv.org/abs/2406.18713) provide context for interpreting pair tables as ancestral labels.

The literature check is preliminary. In particular, priority for reconstruction from low-order restrictions of unital operations remains unresolved. The contribution to this repository is an explicit, falsifiable search procedure and a limit on what its local measurements can establish.

