# Oblique cuts, translation and shared languages

Finite research note, 2027-01-01. This follows [Finite questions](FINITE_QUESTIONS.md) and [Recursive duality](RECURSIVE_DUALITY.md). A cut here means an observation map. It need not be a geometric projection. A representation may concatenate several such maps.

**Summary.** A shortest code, a local minimum under rewrites, the price of a new language and the resolution needed to detect missing structure are four different quantities. The examples below use finite domains and exact accounting. The [last section](#when-do-fragments-reveal-a-common-source) gives an executable threshold for distinguishing cheaper explanations from a proposed generator.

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

## When do fragments reveal a common source?

The distinction between linked and unlinked projections is crucial. In the first section all cuts are observed on the same input. Here a view reports a set of possible values without telling us which values in other views came from the same input. Let D_q be the recorded values for view q. Assume at first that these are exhaustive sets, with no missing or noisy measurements. Put

    J = {x | for every observed q, view_q(x) belongs to D_q}.

Every possible common source set W lies inside J. A common source exists iff projecting J recovers every D_q exactly. Equivalently, every recorded value has at least one global extension. To demand a nonempty source require J nonempty as well. The projection criterion follows by inclusion in both directions. On coherent data, x in J can be omitted from some consistent W iff every one of its local answers also occurs at another point in J. The alternative point may depend on q. Indeed in that case J minus x is itself a witness. Thus for a finite unrestricted source, uniqueness requires each point to have at least one identifying local answer.

[FragmentRecovery.lean](FragmentRecovery.lean) verifies these tests and the following two counterexamples. [Verification log](FragmentRecovery-verification.txt). These are related to [local and global consistency of database projections](https://research.ibm.com/publications/properties-of-acyclic-database-schemes).

- **Coherent but ambiguous at every lower order.** Take all n-bit strings of even parity, or all those of odd parity. In every projection omitting at least one coordinate their supports are identical to the full cube. Flip one hidden bit to satisfy the desired parity. Full order distinguishes them. The law has a short repeated rule, despite an arbitrarily high threshold in coordinate projection order. The result also holds for exact distributions under uniform sampling within each class by the same bijection. The Lean proof concerns supports only. Keeping the views linked across coordinates or allowing the one derived query “what is the parity?” changes the problem.
- **Incoherent even though every two fragments fit.** On three Boolean variables, each of the three pair views reports exactly the two unequal pairs. Any two tables have a joint realization. No three Boolean values can all differ. These data cannot be the exact projections of one world with those semantics. If a true world produced the tables, investigate sampling, changes in context, mismatched labels or a broken measurement model before inferring inconsistency of the underlying theory.

**An exact threshold for a finite generator catalog.** Give every test a resolution level. At r all tests of level at most r are available. For a particular candidate H, let b(H) be the level of its first failed test, or R+1 if it survives the full menu through R. Use the same tolerance and independent acceptance contract for every candidate. For a proposed cost v define

    r*(v) = max { b(H) | price(H) < v },     max ∅ = 0.

For 0 ≤ r ≤ R, every surviving program costs at least v iff r ≥ r*(v). Each cheaper rival must fail one available test, and excluding the last of them suffices. To establish an attained optimum, also exhibit a surviving program costing v. For unique recovery up to a specified equivalence, take the maximum over all inequivalent rivals instead. An R+1 sentinel means unresolved through the available menu. A partial catalog proves a result only about that catalog. Level is the cost of reaching a nested menu, not necessarily the sum of individually purchased queries.

[ShardThreshold.lean](ShardThreshold.lean) computes the first failure and the last-rival threshold, then proves the exclusion and price-floor equivalences. [Verification log](ShardThreshold-verification.txt). Given nonempty feasible sets, the minimum surviving program size can rise in steps as observation resolution increases, while best achievable error can fall in steps as program size increases. Neither direction implies a local minimum in the rewrite graph.

**Example.** Consider only the full Boolean cube (0), the even class (10) and the odd class (11), with the codewords in parentheses. Suppose the observed source is the even class. At every projection order r < n the one-bit hypothesis and both two-bit hypotheses survive. At r = n only 10 survives. This price step belongs to this specific code and query family. The detection threshold n and the one-bit increase in best description length can be arbitrarily far apart.

## Implication for SAN

Record three separate numbers for each proposed abstraction. First, its net description saving once its interpreter, residuals and common resources are charged. Second, its rewrite barrier, the minimum peak excess cost along an allowed path to a cheaper solution. In the two-block example this is four bits under one-block edits and zero with a joint edit. Third, the observation level that excludes the last viable cheaper rival. A higher observation order can justify a richer model. A better search can find a cheaper equivalent. A new measurement is required when the data leave the candidates observationally indistinguishable under the present menu.

These are exact finite results and restricted examples. They do not show that a unique underlying formalism exists, that neural learning can find one, or that any particular SAN decoder is efficient. The fixed-domain examples use no empirical datasets or random simulations. The proofs are independent Lean 4.37.1 files. For each file in this directory run `nohup lean -j1 -DwarningAsError=true FILE.lean >FILE.log 2>&1`. The verification records list source digests and proof dependencies. No production code was modified.
