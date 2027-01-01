# Oblique cuts, translation and shared languages

Finite research note, 2027-01-01. This follows [Finite questions](FINITE_QUESTIONS.md) and [Recursive duality](RECURSIVE_DUALITY.md). A cut here means an observation map. It need not be a geometric projection. A representation may concatenate several such maps.

## Which cuts are sufficient?

For a scalar target f, absolute tolerance e ≥ 0 and finite inputs, a decoder d satisfying |d(c(x)) − f(x)| ≤ e for every input exists exactly when

    |f(x) − f(y)| > 2e  implies  c(x) ≠ c(y).

Necessity follows from the triangle inequality. For sufficiency, within each cell choose the largest of the lower ends f(x)−e. The condition ensures this is at most every upper end f(y)+e. Unused codes can decode arbitrarily. Equality at 2e is allowed. A tuple of cuts therefore suffices exactly when every incompatible pair is separated by at least one cut. A minimum-price choice with additive costs is a weighted set cover on those pairs. Computing the cuts and storing the decoder can cost extra.

[ObliqueCuts.lean](ObliqueCuts.lean) constructs the decoder and proves both directions, even for individual interval endpoints. Its arithmetic uses integer ticks. Clear denominators for a finite rational instance. The same paper argument works for real endpoints. [Verification log](ObliqueCuts-verification.txt). For arbitrary structured outputs the test is joint compatibility of every cell. Pairwise intersection can fail to ensure a common answer.

## Many equivalent pairs

Take x,y modulo 5. Use the five maps c_a(x,y) = x + a y modulo 5 with a = 0,…,4, and a sixth map d(x,y) = y. Each partitions 25 points into five cells of five. Given c_a and c_b with a ≠ b, obtain y by dividing their difference by a−b modulo 5. Then recover x. Given c_a and d, recover x directly. All fifteen pairs work. This paper example shows that a sufficient pair need not be unique. It concerns distinct directions over a finite field and makes no assertion about Euclidean angles. In a fixed finite world there are only finitely many distinct partitions.

Mathematical expressions and executable graphs are candidate languages. Neither has a privileged compression advantage from the word “duality”. Any comparison requires the data, loss, allowed error, code, decoder, side information and resource budget to be fixed.

## Can either language be strictly shorter?

Yes on particular tasks, in both directions, for the **same fixed pair of languages**. Here are exact two-input examples. Both languages denote functions of x ∈ {2,3} with natural outputs. Compare self-delimiting binary descriptions and charge the interpreter separately if it is not installed. Size here is program bits. Execution and output storage can be much larger.

- M is an expression tree. Encode x by 0, multiplication by 10 followed by two expressions, and adding a nonnegative literal by 11 followed by its width w in unary (w ones and a zero), its w data bits and an expression. No sharing.
- G is an acyclic straight-line graph. Node 0 is x. Each subsequent node takes a successor or a product of previous nodes. The output is the last node. Encode the gate count r in unary and use one opcode bit and two indices of width ⌈log₂(r+1)⌉ per gate. The unused second index for successor is zero. Repeated operands are allowed. No literal gate.
- U can read either language, using one leading tag bit per expression. For two outputs in a prescribed order concatenate two self-delimiting expressions. The same two-output convention applies to M and G. No hidden forwarding or tuple primitive is allowed.

| Required output | M | G | Explicit U witness |
|---|---:|---:|---:|
| T(x) = x^256 | ≥256 bits | ≤81 bits | 82 bits |
| S(x) = x+256 | ≤22 bits | ≥256 bits | 23 bits |
| Ordered pair (T(x), S(x)) | ≥256 bits | ≥256 bits | 105 bits |

**Why the inequalities hold.** At x = 2 every M expression of length s has value at most 2^s. Multiply subexpression bounds, or for addition use the width of the literal and the extra tag bits. Hence T requires at least 256 bits in M. Eight repeated squarings with sharing cost 9 + 8(1+2×4) = 81 bits in G. For S choose a 9-bit literal in M. Every G intermediate has value at 2 at least two and increases by at least one between inputs 2 and 3. Multiplication increases this gap to strictly more than one. Successor preserves the gap. The final gap for S is exactly one, forcing a chain of at least 256 successor gates. The exact bounds also hold for any tolerated error below 1/2 since both languages output integers.

[TwoLanguages.lean](TwoLanguages.lean) proves the formula bound, the graph depth obstruction, the repeated square recurrence and the displayed bit arithmetic. [Verification log](TwoLanguages-verification.txt). The graph relation includes all outputs obtainable at bounded depth. A chain that feeds its previous output to both operands uses one gate per squaring. The encoding convention and the correspondence of gate count to depth are paper arguments. No parser, machine latency or universal ranking of mathematical formulas and graphs is claimed.

These are deliberately restricted languages. Giving M a let-binding or G binary literals removes the respective obstruction. The mixed program can beat both on a composite task because it chooses a language **per component**. A selector for the entire task alone has no such guarantee. If deployment of U costs H extra bits over the comparator, the witnessed saving on this pair survives whenever H < 151. This condition suffices, since the two lower bounds are conservative.

## Uniform inequalities and the proposed common language U

Fix a finite task family, common checker, allowed error e, computational limits and common side information. Let L_F(t,e) be the smallest number of bits in language F for an accepted solution of t, or mark infeasible. For scalar summaries the loss is absolute error here. For functions require it on the entire specified domain. A supplied program of length s gives an upper bound on L_F. A language definition and a program in the language are different objects.

1. **Translation.** If a compiler preserves acceptance and adds at most c bits, L_G(t,e) ≤ L_M(t,e) + c. Thus s+c < g suffices for a graph strictly shorter than g. For an approximate translator with uniform added error δ, the left side instead uses e+δ by the triangle inequality. Reverse the roles for the other direction and use that compiler's overhead. Without a content-aware bound there is no general strict improvement. For the same task the strict inequalities L_G < L_M and L_M < L_G cannot both hold. Alternating rewrites may shorten nonminimal starting programs.
2. **Shared interpreter.** For a decoder installed on both sides, a tag selecting between two prefix languages gives L_U(t,e) ≤ 1 + min(L_M(t,e), L_G(t,e)). For that pure tagged union there is equality whenever a solution exists. A language with composition or new primitives may do better. Charge the decoder, new dictionaries and required background once per deployment, and do not omit computation cost. Recovering one behavior does not require recovering which source program wrote it.
3. **Sharp worst case.** Fix s as side information. Let T_s consist of behaviors implementable with ≤s bits in either source. Let N_e be the fewest admissible reconstruction outputs needed so every behavior in T_s is within e of some output. The smallest worst-case payload v for an arbitrary preinstalled finite codebook is ⌈log₂ N_e⌉ when T_s is nonempty and coverable. Store one index per reconstruction for the upper bound. At most 2^v distinct prefix codewords can have length ≤v, since their disjoint length-v extensions fit in 2^v slots. For any pairwise incompatible subset of size P, P ≤ N_e. In particular, 2^s incompatible tasks preclude a uniform v < s. Two disjoint s-bit catalogs can require s+1 bits for their union. A bound v < s is possible exactly when N_e ≤ 2^(s−1) for integer s ≥ 1 under this free-codebook convention. This is a capacity result. It gives no fast encoder or small decoder guarantee.
4. **If both source artifacts must be recovered.** Two independent s-bit strings allow 2^(2s) pairs, requiring 2s bits worst case. If one is a known function of the other, s can suffice. More generally count feasible joint pairs. A proposed hidden common generator counts as compression only after adding its description, both readouts, residuals and any private side information. Without restrictions, the “generator” could be a lookup table containing the data.

For the codebook claim distinguish representing a mathematical operation once from approximating an already approximate program. Two successive lossy projections can spend two error allowances. Check against the original objective each time. If graph size means gate count, fix fan-in, allowed operations and constant precision before seeking a bit-to-node inequality.

## Are local minima the Kolmogorov phenomenon?

The connection is informative. The [Kolmogorov structure function](https://arxiv.org/abs/cs/0204037) minimizes log model cardinality over finite-set models containing the data under a model-complexity ceiling. The [individual rate–distortion function](https://arxiv.org/abs/cs/0411014) addresses approximation. [Bédard and Bergeron](https://arxiv.org/abs/2205.12997) discuss multiple drops as an approach to emergence. The current language costs are explicit finite codes, without claims to computing unrestricted Kolmogorov complexity.

Three landscapes must be distinguished.

- **Under a ceiling.** D(s) = min{loss(p) | bits(p) ≤ s} cannot increase when s grows and all else is fixed. Plateaus and sharp drops are possible. Strict interior peaks and valleys are impossible. This includes a minimum of total cost over an expanding feasible set.
- **Paying for size.** A score such as s+h(s) charges the full allowance plus a residual code length. It can rise on a plateau and fall at a drop. This differs from charging actual size and then minimizing total length over all smaller budgets.
- **Local rewrites.** Programs form a graph whose edges are allowed edits. A description can be locally shortest, and far from globally shortest. This depends on the edit set. Multiple drops in an optimal curve alone do not establish such a barrier.

Suppose n pieces initially cost b+d bits each. Installing a new primitive costs H once. Each of k migrated pieces then costs b bits. Relative to leaving all pieces alone the change is H−kd. The new representation strictly wins iff kd > H. When d < H < nd every single adoption loses while migrating all wins. If d > 0, the first profitable bundle contains ⌊H/d⌋+1 pieces, provided so many exist.

**A decodable example.** Store two nine-bit blocks, each with an initial mode bit. Put both mode bits first. With no migration, store both blocks verbatim for 20 bits total. If either migrates, transmit a shared nine-bit descriptor. It supplies bits 1–5 for the prefix of block one and bits 5–9 for the prefix of block two. For each migrated block store only its four-bit suffix. The remaining blocks are verbatim. Both migrations are possible exactly when the two five-bit prefixes agree at the shared bit. For a compatible pair the path costs **20 → 24 → 19**. Each mode fixes a payload length, so the code is prefix-free. If the shared bit disagrees, the double migration is invalid. The flags are part of the baseline, and the decoder is fixed in advance. This is a statement about the given code. Other codecs may be better.

[ProjectionPrices.lean](ProjectionPrices.lean) proves the compiler and tagged-union rules, the incompatible-task counting lower bound given slot capacity, the monotone frontier implication and the exact reuse threshold and local barrier. [Verification log](ProjectionPrices-verification.txt). The prefix capacity argument, explicit layout and codebook optimum above are paper derivations. No novelty claim.
