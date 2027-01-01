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
