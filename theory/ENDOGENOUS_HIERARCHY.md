# Endogenous discovery hierarchy: a statistical closure theorem

18 December 2026. Extends RECURSIVE_ACCESSIBILITY.md. Unknown order,
depth, topology and signed sparse primitive identities. Multiple parents,
overlapping supports, alternative derivations, cycles and context
revision are permitted under explicit separation hypotheses. The
observation language (finite noisy tensors indexed by relation, with
known arities) is supplied. This is not a theorem about arbitrary raw
neural observations or a universal joint-learning lower bound.

## 1. Unknown rules and noisy operators

Let U={u_1,...,u_K} be unknown distinct canonical signed-sparse unit
vectors in R^d. Each nonzero coordinate of u_i has magnitude 1/sqrt(s_i).
Canonical means the first nonzero sign is positive. A bound Kmax>=K
is supplied, not the dictionary itself. Vectors may share coordinates;
they need not be orthogonal. Assume max_{i!=j}|<u_i,u_j>|<=mu<1.
A small anchor set A is revealed by noisy vectors w_a=alpha_a u_a+g_a
with |alpha_a|/sqrt(s_a)>=4b, independent standard Gaussian noise.

For each observed relation r with known arity k_r>=1, observe tensor

    Y_r=sum_{e in E_r} a_e u_{i_1(e)} tensor ... tensor u_{i_k(e)}
                                tensor u_{o(e)} + Z_r.

Entries of Z_r are independent N(0,1) within each tensor. The latent
rule table E_r is unknown, with at most one output for each ordered
input tuple in that relation; a different relation may give a different
output for the same tuple. A child may have several parents in the
same rule (AND) or several different derivations (OR). Repeated
parents are allowed. Coefficients are nonzero signed reals; assume
|a_e|/sqrt(s_o(e))>=4b. All latents and coefficients fixed or conditioned
on independently of measurement noise. No supplied depth, parent
assignment, topological order, acyclicity or grouping of tensors by layer.

Define Q=d*(number of anchor vectors + sum_r Kmax^k_r), and
b=sqrt(2 log(2Q/delta)), 0<delta<1. Contract a tensor along a tuple
of already discovered unit primitives; the result is a d-vector.
Use a coordinate threshold |x|>2b, retain signs, normalize and
canonicalize. Empty output means "no rule found by this query".

## 2. Exact condition for discovery in a superposed operator

For any tuple I of true primitive indices (whether known yet or not),
the contracted vector is

    q_r(I) = [a_e u_o if an exact rule e has input I, otherwise 0]
             + c_r(I) + g_r(I),

where c_r(I)=sum_{f:input(f)!=I} a_f u_o(f)
                   product_l <u_{I_l},u_{i_l(f)}>.

Each g_r(I) coordinate is Gaussian N(0,1), since contraction is
against a unit tensor product. Independence across queries is NOT
assumed. Suppose uniformly over r,I,

    ||c_r(I)||_infty <= b.                         (separation)

Sufficient, more explicit, condition is

    sum_{f:input(f)!=I} |a_f|/sqrt(s_o(f))
               * mu^(HammingDistance(I,input(f))) <= b.

If all per-coordinate amplitudes equal 4b and each relation contains
at most N rules, mu<=1/(4N) suffices, even with overlapping supports.
This condition is conservative; cancellations or dual queries may
permit weaker assumptions. It excludes unresolved multiple children
for the same relation and exact input tuple.

For every possible true tuple, and every anchor coordinate, impose
the event that its projected noise has magnitude <=b. The Gaussian
tail and union bound give probability >=1-delta over ALL Q tests.
The event is defined using the latent dictionary before the data are
observed, not a data-dependent selected query. Adaptive reuse of the
same tensor is valid on this event because exact recovered vectors
belong to this finite dictionary.

On that event, error (cross-talk plus noise) is <=2b coordinatewise.
For a strict margin use |a_e|/sqrt(s_o)>4b (anchors may use >=4b
since no cross-talk). Then on active coordinates the magnitude is
strictly >2b with correct sign, and on inactive coordinates it is
<=2b. For a missing tuple every coordinate is <=2b. Thresholding
recovers the exact signed support up to the sign of a_e; canonicalize
to recover u_o, retain the orientation sign separately. Thus the
query returns the correct child if and only if a rule exists for
that tuple. This is an exact finite-sample result, not a claim that
small noise alone implies the assumed separation. Use a strict margin
in implementations; e.g. amplitude 5b and mu<=1/(5N).

## 3. The hierarchy is a least fixed point

For S subset U define
    F(S)=S union {u_o(e): all inputs of e belong to S}.
This operator is extensive and monotone. Define C(A) as the union
of the iterates F^t(A). Since U is finite, at most K strict increases
occur. C(A) is the least rule-closed set containing A, and C is a
closure operator: extensive, monotone, idempotent. Closed sets form
a lattice: meet=intersection, join=closure of union. This structure
contains chains and trees as special cases; no hierarchy is supplied.

Algorithm: decode anchors, place all new canonical primitives in
a bank, evaluate each previously unqueried (relation, ordered input
tuple) of bank members, add the child returned by a nonempty query,
and record its rule. Continue until no query remains. Deduplicate
canonical signed supports and keep provenance. Do not require
disjoint supports or exactly one incoming derivation. The schedule
can be breadth-first or any fair exhaustive schedule.

Proof on the uniform noise event: initially the bank equals the
anchor set. Each accepted query returns a true rule and child, so
induction gives bank subset C(A). Conversely, after termination
every tuple of final bank members has been evaluated and every
corresponding true child added; the bank is closed and contains A,
so C(A) subset bank. Hence exact equality. Every rule whose inputs
lie in C(A) is recovered, and no false rule is recorded. The algorithm
also gives derivation ranks (minimum number of rule rounds from A)
if desired. It need not know K, depth or topology, only a bound for
calibration. Runtime: at most sum_r |C(A)|^k_r tensor contractions;
dense contraction arithmetic O(d^(k_r+1)) per query (or exploit
sparse parent supports). This can be expensive for high arity; no
polynomial bound uniform in arity, no comparison to best joint
factorisation. Unreachable cycles or private mechanisms cannot be
guaranteed recoverable by this query algorithm; absence of a
derivation is not a statistical proof of absence.

## 4. Nonempty regime, including overlap and multiple parents

For independent uniform supports and independent signs (canonicalize
after drawing), conditional on one unit vector and another's support,
the absolute inner product obeys a subGaussian tail
Pr(|<u_i,u_j>|>mu)<=2 exp(-s_j mu^2/2).
Union bound over pairs yields failure <=K(K-1) exp(-s_min mu^2/2).
For bounded K, N and arity, s_min->infinity permits the uniform
incoherence sufficient condition with high probability; the support
sets can overlap substantially. Choose |a_e|=5b sqrt(s_o) and
mu<=1/(5N); all margins hold. With delta=1/d, b=O(sqrt(log d)).
If all non-anchor supports satisfy s_o log d=o(d), the per-rule
energy a_e^2=o(d). In the single-rule subcase, even the correct
parent contraction followed by common global shrinkage has recovery
a_e^2/(a_e^2+d)->0, whereas thresholding exactly recovers the
direction. For a single order-one rule with random signed supports
s_parent and s_child, previous isolated matrix bound applies when
a_e^4/(s_parent*s_child)->0. For multiple-parent/multi-rule
observations, we do not assert an equivalent isolated lower bound.
The exact closure theorem does not require decreasing support size.

## 5. Revisions across evidence regimes

Take a second independently observed context with rule table E',
potentially different primitive vectors, and anchors A'. Assume the
same hypotheses separately in the new context, including separation.
Old and new vocabularies may overlap; old primitives can be retained
as *candidate representations* but must not become unconditional
axioms in the new context. Starting from A', query its closure and
recompute reachability. On the two uniform events, exactly the new
reachable rule table and C'(A') are recovered; previously valid
derivations can be retracted and new ones added. Union bound gives
joint success >=1-delta_old-delta_new. This is a theorem for revision
of a context-specific rule map, including changed child identity,
not a theorem for arbitrary near-duplicate or continuous feature
boundary edits. Such edits may violate incoherence. Keep old rules
in their original contexts and store the discovery evidence
separately. A cached representation can be queried diagnostically,
but reachability in the new context must have a new supported
derivation. If the new context supplies no evidence distinguishing
old and new rules, no revision is guaranteed.

## 6. Better-conditioned queries (algebraic extension)

If the learned parent bank U_S has linearly independent columns,
define its dual query matrix V=U_S(U_S^T U_S)^(-1). Then V^T U_S=I.
Contractions against dual columns eliminate cross-talk from other
known parent tuples exactly, even when the parent vectors overlap.
The projected Gaussian variance becomes product_l ||v_{I_l}||^2,
so near-collinear representations pay a noise amplification cost.
Unknown parent vectors can still leak. This is an exact identity,
not a uniform adaptive recovery guarantee: the above union bound
would have to cover all admissible dual banks (or use independent
confirmation). It gives a useful criterion for revising a bank:
not only descriptive compactness but conditioning for future queries.

## 7. What is proved and what is not

This joins sparse statistical discovery with an endogenous
multiple-parent closure structure and exact recovery under
simultaneous margins. The closure/lattice part is standard Horn-rule
forward chaining and the measurement part is matched filtering.
No priority claim for either. The novel direction to investigate is
statistically learned implication closure as a representation of
self-abstraction, with explicit cross-talk and error accounting.

The theorem assumes a finite latent language of signed equal-weight
vectors and known operator arities, supplied seed observations,
one output per relation/input tuple and uniform separation.
It does not learn the tensor language from raw observations, prove
arbitrary overlapping continuous abstraction recovery, identify
unreachable components, or exclude a same-evidence joint method.
The recursive discovery is a constructive sufficient algorithm, not
a necessary learning order for all methods. Lean certificates cover
the deterministic threshold margin and closure algebra, not Gaussian
probability or tensor contraction formalization.
