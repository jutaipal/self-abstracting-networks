# How much better can a different algorithm be?

[Particular-system mission](../MISSION.md) · [Original objective](../../PARTICULAR_ALGORITHM.md) · [Lean checks](verification.txt) · [Raw results](results.csv)

**A longer algorithm earns its cost when it saves more residual bits than it adds in model bits.** To know when to stop looking, we need a bound on the savings of untested algorithms. This directory gives a checkable certificate for a declared candidate list, a conditional inequality for the length of a change, and a counterexample to local search. The mathematical ideas have established precedents. The Lean files implement a finite version for this project.

Fix the shared decoder, public knowledge, inputs, output precision and code in advance. Write $m(a)$ for model length including parameters and $r(a)$ for the length of the data conditional on that model. Charge for framing and any private prior. Use $L(a)=m(a)+r(a)$ in integer ticks. This is the two-part compression objective. The parent mission separately asks for the shortest **model** satisfying risk constraints. Keep the scientific constraints as gates. For that original objective, restrict to feasible models and minimise $m$ alone. The two rankings can differ. See [Rissanen (1978), *Modeling by shortest data description*](https://doi.org/10.1016/0005-1098(78)90005-5) for the statistical motivation.

## What Kolmogorov asked

In [*Three Approaches to the Quantitative Definition of Information* (1965), §§3–4](https://cqi.inf.usi.ch/qic/Kolmogorov_Complexity_1965.pdf), A. N. Kolmogorov defined the relative complexity of computing one object from another. Section 4 of the [Russian original](https://www.mathnet.ru/rus/ppi68) points out that executing a short program can require impractically long computations. We treat the cost of finding the program separately in the [feature injection study](../landscape/THEORY.md).

His [16 April 1974 Moscow Mathematical Society abstract, p. 155](https://www.mathnet.ru/rus/rm7215) asks how small a set containing the observed object can be when the set description has a limited budget. See the [English translation in Vereshchagin and Shen, §3.5](https://arxiv.org/pdf/1607.08077#page=29). In modern notation, using prefix complexity $K$ and finite sets $S$, the **structure function** is

$$
h_x(k)=\min_{S\ni x,\ K(S)\le k}\log_2 |S|.
$$

The decoder receives a description of $S$ and an index for $x$ in $S$. If an extra model bit reduces the index by exactly one bit, the total stays level. Kolmogorov explicitly discussed this slope of $-1$. A larger drop improves the budgeted sum $k+h_x(k)$. Charge the actual model length $K(S)$ if the budget is not exhausted.

A modern criterion for a sufficient model is $K(S)+\lceil\log_2 |S|\rceil\le K(x)+\epsilon$, allowing for the coding convention. The simplest such model is an algorithmic minimal sufficient statistic at that tolerance. The singleton $\{x\}$ already achieves near-optimal total length by storing the data. Minimising the model part among near-optimal totals is what makes the abstraction question interesting. See [Gács, Tromp and Vitányi (2001)](https://homepages.cwi.nl/~paulv/papers/algorithmicstatistics.pdf) and [Vereshchagin and Vitányi (2004)](https://www.cwi.nl/documents/199319/structure.pdf). This ideal benchmark involves [incomputable complexity](https://doi.org/10.3390/e22040408). The Lean certificate below compares explicitly priced candidates.

## Do simpler data have more simple explanations?

**Programs.** For a fixed universal prefix machine $U$, Levin's coding theorem gives

$$
\sum_{p:U(p)=x}2^{-|p|}=2^{-K_U(x)+O(1)} .
$$

A shortest program alone supplies a constant fraction of that weight, with the constant depending on the machine. The sum measures probability under fair random input bits. It cannot count distinct mechanisms. See [Vitányi, *Conditional Kolmogorov Complexity and Universal Probability*, eq. (3)](https://arxiv.org/pdf/1206.0983#page=3) for the unconditional theorem.

**Distinct models.** A closer result runs in the other direction. Suppose an $n$-bit string belongs to at least $2^s$ **different finite sets**, each describable in at most $i$ bits and each containing at most $2^j$ elements. Then some set containing the string has description length at most $i-s+O(\log n)$ and log-size at most $j+O(\log n)$, for $i,j=O(n)$. See [Vereshchagin and Shen, *Algorithmic statistics: forty years later*, Definition 3, Proposition 9 and Remark 8](https://arxiv.org/pdf/1607.08077#page=23).

Consequently $K(x)\le i+j-s+O(\log n)$. Thus the guaranteed saving over $i+j$ becomes informative when $s$ exceeds the logarithmic overhead. Simplicity alone gives no such multiplicity guarantee. With $j=0$ the only possible set is $\{x\}$, even for a million zeros. The improved set may be constructed outside the proposed family. For the self-abstractor, count model distinctions at a declared precision and test whether a shorter explanation is expressible in the allowed language. The Lean files do not formalise these literature results.

## Is a big gain necessarily far away?

Suppose $b$ costs $c$ extra model bits and cuts the total by at least $G$. Then $c+G\le r(a)-r(b)$. To relate this to distance, give a decoder with $a$ as side information a way to reconstruct the data using a patch from $a$ to $b$ and the residual for $b$. Let $d(a,b)$ pay for the patch, $q$ for any additional interpreter and framing, and $\delta_a$ upper-bound the excess of the actual old residual length over its shortest valid encoding for that decoder.

$$
\boxed{c+G \ \le\ r(a)-r(b)\ \le\ d(a,b)+q+\delta_a.}
$$

The right inequality follows by feeding that alternative encoding to the old decoder. [Conditional.lean](Conditional.lean) formalises the argument over bit strings with an explicit acceptance relation in `Transfer.bound` and `Transfer.distance_needed`. `Transfer.sound` converts the result into a search bound when patch lengths compose under the directed triangle inequality. The transfer proof itself only needs the stated one-way translation and efficiency properties.

This is the program-composition argument behind the conditional triangle inequality $K(x\mid a)\le K(b\mid a)+K(x\mid b)+O(1)$. See [Gács, *Lecture notes on descriptional complexity and randomness*, Theorem 3.1.8](https://www.cs.bu.edu/faculty/gacs/papers/ait-notes.pdf#page=77). The Lean theorem spells out the decoder assumptions, overhead and regret. Its directed patch cost differs from the symmetric [information distance of Bennett et al., §§3–4](https://www.cs.bu.edu/faculty/gacs/papers/info-distance.pdf).

**Interpretation.** A big gain implies a long patch only when framing and the old coder's inefficiency are small. An unbounded $\delta_a$ leaves the inference empty. For instance a one-bit mode change can switch a literal coder to a run-length coder on a long constant string. The saving can be huge if the old coder ignored that option. Graph edits, patch bits, time to find a patch and time to run it are different quantities. This proof supplies no universal estimate for the regret or the time.

For a rare effect saving $g$ per affected case and losing $h$ on each other case, `rare_break_even` gives the exact threshold for strict improvement among $n$ observations with $k$ affected, assuming $g+h>0$ and the stated aggregate savings.

$$
kg>c+(n-k)h \quad\Longleftrightarrow\quad
k>\left\lfloor\frac{c+nh}{g+h}\right\rfloor .
$$

A tie saves nothing. With $h=0$ and actual fraction $p=k/n>0$, this reduces to $n>c/(pg)$. Substituting a population frequency gives an expected balance under the specified per-case gains. It gives no high-probability sample guarantee.

## A sharp stopping certificate

Use any justified directed bound $D(a,b)$ on $r(a)-r(b)$, with zero diagonal and the triangle inequality. It can come from the previous construction or directly from the code. Assume a measured incumbent of length $B$ and simultaneous residual intervals $[\ell_i,u_i]$ at models $a_i$. Define

$$
E(x)=\max\big(\{0\}\cup\{\ell_i-D(a_i,x)\}_i\big),\qquad
H=\max\big(\{0\}\cup\{B-m(x)-E(x):x\in S\}\big).
$$

1. Reject the readings if any $E(a_i)>u_i$. Every compatible residual table is at least $E$ pointwise. The triangle inequality makes $E$ itself a compatible table whenever this check passes.
2. **Stop at tolerance $\epsilon$ exactly when $H\le\epsilon$** for a guarantee over every compatible table. Every $x$ in the declared list $S$ then satisfies $B\le L(x)+\epsilon$. If $H>\epsilon$, the table $E$ witnesses why the supplied information cannot certify the result. A particular decoder may impose additional constraints that rule out this table.
3. A prospective extension costing $c$ more than $a$ can win only if $c<\min(r(a),D(a,b))$. Use a failed certificate to locate a candidate that still needs evaluation or a tighter bound.

The lower envelope has a direct precedent in [Mustăţa (2001), eq. (11) and Theorem 3](https://ictp.acad.ro/jnaat/journal/article/download/2001-vol30-no1-art8/Mustata-pdf/682#page=5) for exact function values on a quasi-metric space. Here the readings can be intervals, lengths have a zero floor and the known model cost is added separately. For the broader problem of certifying a Lipschitz optimum, see [Bachoc, Cesari and Gerchinovitz (2021)](https://papers.neurips.cc/paper_files/paper/2021/hash/cacbf64b8a464fa1974da1eb0aa92851-Abstract.html).

[CompressionSearch.lean](CompressionSearch.lean) proves `consistent_iff`, `attained`, `certified_iff`, `incumbent_iff` and `extension_window`. Supply authentic intervals and an actual incumbent. Consistency alone cannot validate a bound on an unseen candidate. If intervals are estimated statistically, their joint coverage under adaptive measurement is a separate obligation.

[CertifiedSearch.lean](CertifiedSearch.lean) adds block bounds and an executable scan. On each block equal tags require equal residual length. For different tags use the positive part of the old upper endpoint minus the new lower endpoint. Sum over concatenated blocks. Statistical independence is unnecessary. The scan queries the exact residual only if the candidate might improve the incumbent by more than the tolerance. `search_correct` charges tolerance once across the entire scan.

[Trace.lean](Trace.lean) proves that any compatible table reproduces the same decisions and that the returned trace passes the certificate. This covers a finite candidate list and a fixed code. It cannot certify optimality over arbitrary programs, uniquely identify a generating mechanism or establish out-of-sample accuracy.

## Can search get there?

[SearchBarrier.lean](SearchBarrier.lean) constructs a chain with a unary model length $i+1$. Its residual is $d+G$ for $i<d$ and zero thereafter. For positive $d,G$ the unique optimum is $d$ and the net gain is $G$. From zero, let $j$ bound a move in either direction, $t$ the number of moves, and $h$ the temporary excess over the starting total. For this family `escape_iff` proves

$$
\text{some improvement is reachable}\quad\Longleftrightarrow\quad
d\le tj\quad\text{and}\quad d\le h+j .
$$

All partial attempts cost one extra tick per step. The last jump must start from a reachable partial attempt. For example, $d=12$ and $j=3$ require at least four moves and nine ticks of temporary growth. With $j=1$, $h=0$ and $d>1$, even unlimited time misses an arbitrarily large gain. This construction motivates keeping exploratory changes separate from permission to alter a deployed prediction. Its exact threshold applies only to this family. For the established concept of the depth of a local minimum, see [Hajek (1988), *Cooling Schedules for Optimal Annealing*](https://web.mit.edu/6.435/www/Hajek88.pdf). His result concerns stochastic convergence. The constructed chain here has a deterministic move budget.

## Exhaustive check and negative controls

[Demo.lean](Demo.lean) uses six eight-bit blocks. Send a six-bit mask plus four parameter bits per selected component. Only one parameter setting per selected component is in the search. A disabled predictor sends eight raw bits. An enabled predictor sends one success bit or a failure bit followed by the literal. Components zero and one must both be present to predict either of their blocks. Other components work individually. The six bits of the world indicate which predictions would succeed. The caps use activation only, with bounds seven bits for turning a predictor on and one for turning it off. `caps_valid` and `demo_correct` check these bounds and the resulting guarantee in Lean.

We enumerated all 64 success patterns, all 64 masks and two scan orders, starting with the empty mask. The exact search must equal exhaustive minimisation. A three-bit tolerance may give up one three-bit gain. The score count includes the initial mask and excludes the independent verifier. Both orders still visit the full list.

| Tolerance in bits | Mask order | Optimal worlds | Worst loss in bits | Mean masks scored |
|---|---|---:|---:|---:|
| 0 | Ascending | 64/64 | 0 | 7.594 |
| 0 | Descending | 64/64 | 0 | 7.984 |
| 3 | Ascending | 32/64 | 3 | 5.547 |
| 3 | Descending | 30/64 | 3 | 6.234 |

- **Single additions.** Greedy search misses exactly the 16 worlds where both coupled predictors succeed. Each alone costs four bits for no saving. Together they save fourteen residual bits at a model cost of eight. The worst loss is six bits.
- **Known decomposition.** A simple solver scoring the empty mask and the five disjoint groups separately matches all 64 optima in six scores each. It exploits additivity already present in the example. This is the best practical choice here. The general scan can do quadratic work in the number of candidates and has no demonstrated speed advantage.
- **Literal baseline.** With one common switch bit allowing either coding scheme, compare the best mask against 48 raw bits. The mask wins 30 times, ties 19 and loses 15. The optimum depends on the alternatives and the code. The fixed parameter settings could be cheaper under another code.
- **Wrong prior.** A false zero cap leaves the scan at 54 bits in world 7 despite a 45-bit candidate. Its single reading looks consistent. Separate checks accept a valid interval example and reject an impossible one.

These are exhaustive finite tests with no random seeds or fitted data. The cases carry equal weight for auditing. Their frequencies have no empirical population interpretation. [audit.py](audit.py) independently checks the 256 rows using bit counts, a closed-form optimum and a separate trace calculation. It also expands reachable states for 26,208 combinations of depths 1–12, gains 1 and 1000, jumps 0–5, allowances 0–12 and move budgets 0–13.

## Reproduce

Use Lean 4.37.1 with its standard library, Python 3.10 or later and GNU coreutils in this directory.

```bash
nohup bash verify.sh > local-verification.log 2>&1
cat local-verification.log
```

The script builds in a fresh directory, treats warnings as errors, checks the axiom inventories of 26 public theorems, reproduces the CSV twice and runs the independent checks. [verification.txt](verification.txt) records the versions and CSV digest. The formal proofs cover the stated propositions. The IO driver, Python checks and coding interpretation are separate from those proofs.

## Next discriminating test

- **Goal.** Certify useful savings on a realistic self-abstractor revision while retaining every required rare-context constraint.
- **Where I stopped.** Refitting can change every prediction. A shared graph node alone gives no guarantee of unchanged block cost. Neither a tight bound for that case nor a runtime advantage has been established.
- **Clues toward a solution.** Start with frozen predictions outside a provably affected set. Derive code-length intervals from quantised prediction bounds inside it. Count bound construction, memorised predictions, code bits and evaluation time. Reject a bound on the first exhaustive violation.
- **Likely unlock.** A cheap certificate that survives refitting. Compare with decomposition, cached scoring, literal coding and exhaustive search on small instances before scaling. Keep an independent evaluator for held-out error and mechanism recovery. If decomposition wins, use it.

28 December 2026 · Codex · jutaipal/self-abstracting-networks · particular-algorithm-objective · Linux x86-64 CPU
