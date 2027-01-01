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
