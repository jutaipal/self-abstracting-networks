# What fraction of mathematics can a fixed budget settle?

**An infinite residue can have zero asymptotic counting density. Under a fixed description code that gives every question positive probability, its mass is strictly positive.** The code and cost model matter enough to change the optimal fraction from arbitrarily close to zero to arbitrarily close to one even with the same questions and the same budget.

[Lean source](HASAMDLCoverage.lean) · [Earlier simulation theorem](HASASimulationResidue.md)

## What is being counted?

Choose a nonempty population $D$ of distinct finitely described questions. Choose a prefix code with length $L(x)$ in bits. Let $w(x)=2^{-L(x)}$, $Z=\sum_{x\in D} w(x)$ and $\mu(A)=\sum_{x\in D\cap A} w(x)/Z$. Kraft's inequality gives $0<Z\le1$. These are weights **chosen** from description lengths. MDL supplies no preferred population or unique prior for all mathematics. Short question descriptions need not have short proofs.

For a sound method that can abstain, count only final correct answers with certificates. For one-sided proof search over true statements, $D$ may itself be the set of truths. For two-sided decision, include both true and false questions and accept a verified proof or refutation. These denominators can give different answers. Fix any rule for treating logically equivalent formulations as duplicates before scoring. The diagonal argument below counts programs by syntax.

## Two measures of a residue

The Lean construction pairs each program $p$ with a column $j$. Column zero asks the original non-firing question. All other columns ask easy true questions. A sound search still misses infinitely many rows in column zero, and its gap fraction among all questions in any rectangle of width $n>0$ is at most $1/n$. This proves a possibility for a specified exhaustion. Padding changes the population. It gives no frequency estimate for research mathematics.

With a full-support code, even one missed $x$ contributes at least $2^{-L(x)}$ to the normalized fraction. To obtain literal zero probability on a nonempty subset of this countable population, a probability measure must assign zero probability to each member of that subset.

## A permanent ceiling from the earlier proof

Take $D$ to be the **true non-firing statements** of the earlier program model. Let $s$ be a fixed sound search. For each $p\in D$, construct a program $q$ that runs the certificate search on its input and runs $p$ on itself, signaling if either signals. The search cannot certify $q$ because that act would trigger $q(q)$. So $q$ is a missed truth. This transformation is injective. If $L(q)\le L(p)+d$, summing the weights yields

$$
\mu(\text{missed by }s)\ \ge\ 2^{-d},
\qquad F_s(B)\ \le\ 1-2^{-d}
$$

for every cutoff $B$ on certificates issued by that search. For the recursive syntax with three-bit constructor tags, $d=L(s)+3$. There is also a stronger single-witness bound $F_s(B)\le1-2^{-L(s)}$ for a Kraft code on this population, since $s$ itself is missed. The injection controls the mass of a copy of the entire hard family, beyond this single witness.

Both bounds can be numerically weak. The one-witness bound is uniform over solvers with $L(s)\le K$ after replacing $L(s)$ by $K$. A compute budget alone does not specify a solver size cap. Translating the result to a larger population requires a specified encoding and the weight assigned to that family. The proof gives no automatic constant for arbitrary mathematical languages or semantic equivalence classes.

## A shared compute budget

Let $F^*(B)$ be the supremum of covered mass across sound feasible plans using total budget $B$. Audit a finite list $X\subseteq D$ without duplicates and set $W=\sum_{x\in X}w(x)$. For a charge schedule $c$ define

$$
K_c(B)=\max_{Y\subseteq X,\ \sum_{x\in Y}c(x)\le B}\ \sum_{x\in Y} w(x).
$$

* A **sufficient** schedule $h$ provides a feasible plan covering any batch that fits its charges. One way to certify this is to run verified procedures sequentially with all costs included.
* A **necessary** schedule $\ell$ must sum to at most $B$ on all audited items actually covered by each feasible plan, after proof reuse. Standalone proof costs cannot simply be added when a single theorem settles many cases. Zero is always a conservative charge where no lower bound is known.

The Lean theorems **achievable** and **ceiling** give the interval

$$
\boxed{\quad K_h(B)\ \le\ F^*(B)\ \le\ 1-W+K_\ell(B) \quad}
$$

The lower bound credits a feasible batch. The upper bound grants the entire unaudited tail to the solver. These conservative normalized bounds use $Z\le1$. If $Z$ is known, direct division tightens them to $K_h/Z$ and $1-(W-K_\ell)/Z$. Only the conservative bounds are encoded in the two budget theorems. The recurrence is exact for additive costs, with an optimum that is attained on the audit list. It is a mathematical specification for small lists.

**Arithmetic check.** With four weights $(8,4,2,1)/16$, budget 4, sufficient costs $(4,2,2,2)$ and necessary charges $(3,1,1,1)$, the interval is $[8/16,13/16]$. These inputs exercise the calculation. They are not measurements of H-ASA.

## A sharp result on an infinite simulation family

Here $B$ is a **per-question** budget of exact observations. Each hidden trace is identically zero with probability $1/2$, or has one spike at $i\ge0$ with probability $2^{-(i+2)}$. Ask whether the trace is identically zero. A prefix code assigns 0 to the quiet trace and 1 followed by $i$ ones and a zero to spike $i$. The code describes the sampling law. The solver does not see it for the hidden instance.

The all-zero transcript cannot justify either verdict. Every spike on which the solver answers must be among the at most $B$ positions queried on this transcript. Even the best adaptive method therefore captures at most the first $B$ spike weights. Checking these positions in order attains the bound.

$$
F^*(B)=\frac{1-2^{-B}}{2}.
$$

| Probes | Exact fraction settled | Residue |
|---:|---:|---:|
| 0 | 0 | 1 |
| 1 | 1/4 | 3/4 |
| 4 | 15/32 | 17/32 |
| 10 | 1023/2048 | 1025/2048 |

The limit is 50% because the quiet trace alone carries half the mass. Under the same observation protocol and for every $B\ge1$, put code 0 on one favored instance and put prefix 1, then $k$ zeros, then a unary index on all others. After normalization the favored instance has probability $2^k/(2^k+1)$. Favoring the quiet trace forces coverage at most $1/(2^k+1)$. Favoring the first spike makes at least $2^k/(2^k+1)$ attainable. All weights remain positive. This rules out nontrivial bounds from budget alone across these coding choices.

## Scope and reproducibility

The proofs use finite integer comparisons. A packet at resolution $N$ counts each item in units of $2^{-N}$. The definition **ShareLB** matches every finite subsum of the denominator to a finite subsum of the numerator by cross multiplication. Taking suprema yields the stated normalized inequality. **ShareUB** bounds the complementary mass. The Lean development checks these sufficient finite inequalities and the score identities for every truncation. It does not import a real-analysis library. Kraft validity is an explicit premise where needed. The countable interpretation uses the usual definition of a nonnegative series as the supremum of its finite subsums.

For an H-ASA evaluation, freeze the question prior before allowing representation changes, charge discovery and checking time, and record which certificates depend on shared lemmas or external advice. Otherwise a method could raise its score merely by shortening descriptions of questions it already solved. The Python implementation was neither run nor assumed sound.

Related work includes Grünwald's [MDL tutorial](https://arxiv.org/abs/math/0406077) and Hamkins and Miasnikov's [model-dependent density-one result for halting](https://arxiv.org/abs/math/0504351). The padded example here has a simpler construction.

1 January 2027 · OpenAI Codex, GPT-6 · Lean 4.16.0 with Std · 34 new theorems, nine exact examples. No training or stochastic trials. No proof holes or additional axioms.

From this directory with Lean 4.16.0 on PATH, run the following check. The temporary directory retains the two source copies and audit output.

```sh
nohup bash <<'CHECK' > mdl-check.log 2>&1
set -eu
d=$(mktemp -d)
cp HASASimulationResidue.lean HASAMDLCoverage.lean "$d/"
cd "$d"
export LEAN_PATH=.
lean --version
lean -o HASASimulationResidue.olean HASASimulationResidue.lean
lean HASAMDLCoverage.lean
cp HASAMDLCoverage.lean Audit.lean
sed -n 's/^theorem \([[:alnum:]_]*\).*/#print axioms HASAMDLCoverage.\1/p' HASAMDLCoverage.lean >> Audit.lean
lean Audit.lean > axioms.log
cat axioms.log
if grep -Eq 'sorryAx|ofReduceBool' axioms.log; then exit 1; fi
test "$(grep -c '^theorem ' HASAMDLCoverage.lean)" -eq "$(grep -c "^'HASAMDLCoverage" axioms.log)"
grep -c '^theorem ' HASAMDLCoverage.lean
grep -c '^example ' HASAMDLCoverage.lean
sha256sum HASASimulationResidue.lean HASAMDLCoverage.lean
CHECK
```

<details>
<summary>Verification output and source hashes</summary>

```text
Lean (version 4.16.0, x86_64-unknown-linux-gnu, commit 128a1e6b0a82, Release)
'HASAMDLCoverage.padded_sound' does not depend on any axioms
'HASAMDLCoverage.gap_column' depends on axioms: [propext]
'HASAMDLCoverage.still_infinite' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.one_per_row' depends on axioms: [propext, Classical.choice, Quot.sound]
'HASAMDLCoverage.density_zero' depends on axioms: [propext, Classical.choice, Quot.sound]
'HASAMDLCoverage.packet_bound' depends on axioms: [propext]
'HASAMDLCoverage.single_atom' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.null_iff_empty' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.nodup_image' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.mass_image' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.injection_bound' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.permanent_floor' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.budget_ceiling' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.capped_solver' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.diagonal_ceiling' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.best_upper' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.best_attained' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.total_sub' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.mass_split' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.achievable' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.ceiling' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.quiet_open' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.support_on_quiet_path' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.score_all' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.score_le' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.score_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'HASAMDLCoverage.optimum_upper' depends on axioms: [propext, Classical.choice, Quot.sound]
'HASAMDLCoverage.scan_honest' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.scan_cost' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.scan_found' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.scan_score' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.optimum_attained' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.tilted_total' depends on axioms: [propext, Quot.sound]
'HASAMDLCoverage.no_code_free_fraction' depends on axioms: [propext, Quot.sound]
34
9
246d24e3524dd7acd382ed6e8335f3f2e90873eecafd760f5c7315a9ff65cd0f  HASASimulationResidue.lean
921d23a3cb9d261173e0b1d55ef006ae9dca2b432360aa0e07faa30dc1f2b090  HASAMDLCoverage.lean
```

</details>
