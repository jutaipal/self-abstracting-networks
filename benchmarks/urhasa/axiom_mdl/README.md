# Choosing axioms when the language also costs bits

**A finite audit determines a best feasible language and axiom set within a specified family.** It identifies a best choice on every possible completion only when its lead covers the maximum advantage a rival could gain from missing data. The example here also has a cheaper solution outside the learned family.

[Lean proof](../../../adversarial_self_abstractor/proofs/UrHASAAxiomSelection.lean) · [urHASA context](../README.md) · [Numerical output](results.txt) · [Verification](verification.txt)

## Objective

Fix the meanings of the questions, their weights and a reference decoder $U$. Let $L$ denote a proposed description language, $A$ a set of starting rules, and $P$ any further hints or programs needed to produce the certificates. Charge

$$
D_U(L,A,P) = L_U(L) + L_U(A\mid L) + L_U(P\mid L,A).
$$

The first term pays for the language, including its syntax, interpretation, or an index in a shared decoder. Changing the decoder also requires describing that change to the original receiver. The joint Kraft theorem proves composition of the first two levels from their conditional Kraft bounds and can be applied again for further levels. A better conditional code wins on length only if it saves more bits than the new header costs.

For fixed budget $B$, select the checked proposal with largest sum of weights of distinct answered questions, subject to

$$
T_{\rm common}+T_{\rm plan}+\rho D_U\le B.
$$

Break ties by shorter total code. The denominator is constant across proposals, so maximizing this sum maximizes the fraction. The measured or stipulated parameter $\rho$ converts bits into compute units. Setting it to zero keeps pure runtime feasibility and uses MDL only for ties. No intrinsic exchange rate between bits and compute is assumed. Shared work is paid once. Search and verification must be included. Solvers cannot improve the metric by recoding the questions themselves.

The executable selector enumerates all supplied languages and all subsets of the candidate axioms, including the empty subset. It declines when none fit. **choose_spec** proves the global finite optimum and infeasibility case. This requires an honest cost model and a trusted validity test. Those are external inputs in the general theorem. In the worked example **learn_spec** also proves the returned rules are valid on every row of the given finite interpretation. **exact_bits** and **roundtrip** verify the bit count and self-delimiting decoding. Multiple sets can tie.

## When does the data identify the answer?

Let $v_i$ be the observed covered mass of feasible proposal $i$. Suppose unseen questions have mass $U_0$ in the same units. Keep the plans and their feasibility fixed and allow each to gain any amount between zero and $U_0$. Then proposal $s$ has regret at most $R$ on **every** completion exactly when

$$
v_s+R\ \ge\ v_j+U_0 \quad\text{for every rival } j\ne s.
$$

The worst completion gives one rival every unseen win and the incumbent none. At $R=0$, a lead of at least $U_0$ guarantees a possibly tied coverage winner. A strictly larger lead guarantees unique coverage. If the lead is smaller, a rival can overtake it. This tests the coverage ranking, independent of the code-length tie-break. The measured winner minimizes worst-case regret among deterministic choices in this uncertainty model. If completions must respect extra logical constraints, the condition stays sufficient but may cease to be necessary. Changes to costs or admissibility on the unseen population require a different model.

Consequently neither charging the language nor fitting more data produces a reference-free choice of foundational axioms for all mathematics. The [simulation limits](https://github.com/jutaipal/self-abstracting-networks/blob/fff005ef12a26c2438f28164d0b4f53d623488c9/adversarial_self_abstractor/proofs/HASAMDLCoverage.md) still apply.

## Exact test on urHASA tables

The [Boolean writer](../results/finite.json) supplies 16 operations on two bits. We chose two small contrasting subsets for exhaustive checks. On each, derive every proper implication true on all four input rows. Each implication has weight one. A starting axiom here means a checked implication used to derive others. It does not change mathematical truth.

* **Diamond** uses AND, first input, second input and OR. There are five true directed implications.
* **Chain** uses AND, first input, OR and constant true. There are six.

The decoder supports literal rules or a selected transposition of two predicate names that preserves every implication. It tests all six possible transpositions and the literal option. A literal header costs one bit. A transposition costs five bits including the two addresses. Each seed implication costs a continuation bit and two two-bit addresses. A final stop bit terminates the message. The receiver checks each expanded rule on every row and closes the graph with two rounds of transitive inference. No proof hints are transmitted.

The abstract cost model reserves 64 cell checks to construct the pool, one audit slot for each of the $7\cdot2^m$ proposals for $m$ true implications, and 128 join slots. It charges four more checks per distinct expanded edge and one unit per bit read. Equal unit prices are an illustrative choice. An audit slot is a bounded whole-candidate operation on this four-predicate machine. These units cannot be read as CPU instructions or time measurements.

| Data | Budget | Winning description | Bits | Settled |
|---|---:|---|---:|---:|
| Diamond | 435 | Swap plus one seed | 11 | 2/5 |
| Diamond | 436 | Two literal seeds | 12 | 3/5 |
| Diamond | 444 | Two literal seeds | 12 | 3/5 |
| Diamond | 447 | Three literal seeds | 17 | 4/5 |
| Diamond | 448 | Swap plus two seeds | 16 | 5/5 |
| Chain | 669 | Three literal seeds | 17 | 6/6 |

At 448 the diamond winner sends AND → second input and second input → OR. Exchanging the inputs supplies two further implications. Transitivity adds AND → OR. Removing the language charge makes the same method appear able to reach 5/5 at 444, where the fully priced optimum is 3/5.

**Falsification control.** If both parties already have the truth tables and the objective is simply to answer these questions once, direct evaluation gets 5/5 or 6/6 for 64 checks and one protocol bit. In this expanded comparison a uniform extra protocol bit on the learner side would only increase its cost. **direct_dominates** proves this control beats or ties the learned family's coverage at lower cost. The audit has already computed the true pool. This tests compact transmission and reconstruction under constraints. It gives no evidence of faster discovery or generalization.

The separate Python checker reconstructs all 16 functions from the stored NAND programs. It uses bit inclusion and Floyd–Warshall reachability, verifies every reported winning code and optimum, and checks the whole score and cost distribution under all 24 renamings in each case. These tests are exhaustive and deterministic. There is no random seed or fitted test split.

## Placement and reproduction

Keep the selector with **urHASA** while it experiments with alternate vocabularies and axiom sets. The current writer prices definitions given known signatures. This experiment prices the language choice as well. It leaves the writer unchanged. A reusable checker or accounting interface could move to main once it has a stable contract and evidence of value under measured costs on independent tasks.

From the repository root with Lean 4.16.0 and Python 3, run

```sh
nohup bash <<'CHECK' > axiom-check.log 2>&1
set -eu
d=$(mktemp -d)
b=benchmarks/urhasa/axiom_mdl
cp adversarial_self_abstractor/proofs/UrHASAAxiomSelection.lean "$b/Run.lean" "$b/check.py" "$b/results.txt" benchmarks/urhasa/results/finite.json "$d/"
cd "$d"
set -eu
export LEAN_PATH=.
lean --version
lean -DwarningAsError=true -o UrHASAAxiomSelection.olean UrHASAAxiomSelection.lean
cp UrHASAAxiomSelection.lean AuditSelection.lean
sed -n -e '1,/^namespace Tables$/s/^theorem \([[:alnum:]_.]*\).*/#print axioms UrHASAAxiomSelection.\1/p' -e '/^namespace Tables$/,$s/^theorem \([[:alnum:]_.]*\).*/#print axioms UrHASAAxiomSelection.Tables.\1/p' UrHASAAxiomSelection.lean >> AuditSelection.lean
lean -DwarningAsError=true AuditSelection.lean >selection-axioms.txt
cat selection-axioms.txt
if grep -Eq 'sorryAx|ofReduceBool' selection-axioms.txt; then exit 1; fi
test "$(grep -c '^theorem ' UrHASAAxiomSelection.lean)" -eq "$(grep -c "^'UrHASAAxiomSelection" selection-axioms.txt)"
grep -c '^theorem ' UrHASAAxiomSelection.lean
grep -c '^example ' UrHASAAxiomSelection.lean
sha256sum UrHASAAxiomSelection.lean
lean --run Run.lean > actual.txt
diff -u results.txt actual.txt
python3 check.py finite.json actual.txt
CHECK
```

1 January 2027 · OpenAI Codex (GPT-6) · Research branch `urHASA-axiom-mdl` from [urHASA 8eb20f49](https://github.com/jutaipal/self-abstracting-networks/tree/8eb20f493f36a691a3a710e5e91e6d9dad12c0e6). The proof has 29 named theorems and six exact examples. The budget table is executable Lean output independently checked in Python. No performance claim depends on elapsed time.
