# What survives when nesting has a price?

**The number of compulsory comparisons survives. The number of systems that contain them can change.** These are finite results about specified languages. The new flat experiment has no per-case router. The paid experiment allows only fully transmitted syntax. The [previous study](../README.md) allowed wrapping a collection into one conditional function.

[Code specification](FORMAT.md) · [Flat proof](Flat.lean) · [Information bound](Channel.lean) · [MDL proof](Budget.lean) · [Individual and total limits](Caps.lean) · [Original example](Previous.lean) · [Checks](verification.txt)

## A question that separates the two counts

Publish every pair of n-bit words. Label the pair positive if the words agree everywhere, negative otherwise. For n = 3 the [data](relation.tsv) have 8 positives and 56 negatives. The task is to transmit an exact classifier given the public input layout. A raw table of labels for this complete ordered design would take 64 bits.

An elementary law compares one specified bit of the left word with one specified bit of the right word. In the strict flat experiment each system is one elementary law. Every law sees the same raw observation. A pair is accepted if all laws accept. This is the fixed evaluation criterion. There is no operator inside an elementary law, no learned selector of laws, no nesting, and no literal exceptions. A free word-equality operation would change the answer by changing the primitives.

For every positive n, **exactly n flat systems are necessary and sufficient**. The n corresponding comparisons suffice. If a left coordinate were never read, flipping it in a matching pair would change the correct answer but leave every test result unchanged. Even in the nested language at least n elementary comparison occurrences are necessary. This proves a family of counterexamples to any universal rule that a binary split forces two systems.

### Allow a much stronger opponent

The lower bound has a second form independent of the chosen syntax. Encode the left word in any k bits. Give an unrestricted reader those bits and the entire right word. Distinct left words with the same signature cannot both have all their answers correct, since their matching right words differ. Thus at least max(0, 2^n − 2^k) left words must each have an error somewhere. For zero errors k ≥ n. This counts rows with a mistake, not the fraction of all cells in error.

[Channel.lean](Channel.lean) verifies this for any functions of the given types. Its unrestricted reader is a stronger opponent for the lower bound only. The actual code comparison has no free learned reader. If each system supplies more than one bit, the bound concerns total transmitted information. It does not require one foundational axiom system per bit.

## Hard limits on nested theories

A nested system may contain Boolean AND, OR and XOR. Each use pays for the connective and both subexpressions. No operation can look up an arbitrary row. Write one or more systems, paying a separator between them. The code must obey both the individual and total limits. The header for each atom is one bit followed by two w-bit indices, where n ≤ 2^w. The public interpreter and input layout are shared. See the three [prefix codes](FORMAT.md), fixed before the comparison.

With m atoms in r systems there are m − r internal connectives and r − 1 separators. If an atom costs A bits, an internal AND costs c and a separator costs s, every exact solution costs at least

$$A m + c(m-r) + s(r-1),\qquad m\ge n.$$

The lower bound is attained by distributing the corresponding comparisons into conjunctions. [Budget.lean](Budget.lean) proves the endpoint optima for all n ≥ 1. With equal prices for connectives and separators, **one nested system and n flat ones tie**. Making AND one bit cheaper makes one system uniquely optimal in count. Swapping only the AND and separator codes makes n systems uniquely optimal in count. The truth table is unchanged.

| Fixed code, n = 3, w = 2 | One system | Two systems | Three systems |
|---|---:|---:|---:|
| Equal prices | 21 bits | 21 bits | 21 bits |
| Short AND | 19 bits | 20 bits | 21 bits |
| Short separator | 21 bits | 20 bits | 19 bits |

These are minima over the corresponding counts with no active individual cap. The bit prices are deliberately varied to test sensitivity. If choosing a code after looking at the data, its identity must also be transmitted.

### Exactly when two are needed

Keep the short-AND code, n = 3 and zero errors. For an individual cap H the least possible total and the unique system count at that total are as follows.

| Maximum bits for each system | Shortest total | Systems at that total |
|---|---:|---:|
| 0–4 | Infeasible | — |
| 5–11 | 21 | 3 |
| 12–18 | 20 | 2 |
| 19 or more | 19 | 1 |

At **H = 12 with a total limit of 20 bits**, a single system needs 19 bits and violates the individual cap. Three separate systems cost 21, exceeding the total. One nested system of 12 bits, one flat system of 5 bits and one 3-bit separator fit exactly. A total budget alone would admit the 19-bit single system. The extra individual cap is an explicit resource assumption. It does not follow from Occam's principle.

The theorem `budget_iff` covers every pair of natural-number limits. The table lists minimal totals. A larger allowed total can admit other counts. See [every pair of limits up to 21](caps.tsv).

## Applying strict limits to the original 15 observations

The original code pays for split nodes, both children, flags and literal corrections. [Previous.lean](Previous.lean) proves its feasibility test at every tolerance and cap. At zero mistakes, allowing no split costs at least 31 bits including the option of a raw table. A single constant with corrections costs 33. Permitting one split but no further nesting reduces the minimum to 29. Allowing the paid two-level tree reduces it to 27. A 26-bit limit excludes every option in that original grammar. The later run-length extension is a separate language and remains outside this comparison. The original literal channel is also outside the new word-matching language.

## Verification and interpretation

[verify.sh](verify.sh) builds from source using Lean 4.16.0 and Python 3. It imports the earlier Split and Economy modules and checks the 34 new declarations in [Audit.lean](Audit.lean). Only propositional extensionality and quotient soundness occur in the dependency lists. No added axioms, proof placeholders or Classical.choice occur in the proofs. Run from this directory with lean and python3 on the path.

```bash
nohup bash verify.sh >check.log 2>&1
```

[check.py](check.py) exhaustively generates all valid descriptions of at most 21 bits on this design. Four comparisons alone need at least 26 bits including three two-bit links. Thus three atoms suffice for the enumeration. Each of the 35,262 code-specific packets is parsed independently, evaluated on all 64 pairs and checked against its generated truth table and system lengths. The [inventory](counts.tsv) records costs and error counts. The [90 exact packets](exact.tsv) record every exact solution within budget across codes. The formal result covers arbitrary expression sizes in the stated cost model. The bit parser is checked computationally on the finite search.

As a dependence-preserving control, relabel the eight right words by each of the 40,320 permutations. Each resulting relation still has one positive per row and per column. For each code only six such relations are attainable within 21 bits. The example was constructed to match the primitives. This is a specificity check, with no evidence about observational physics.

**Scope.** A system here means a separately printed, jointly required entry. A strict flat entry is one primitive comparison. Calling all the entries one set of axioms would count something else. This is exact finite minimum description length conditional on the code. No unrestricted Kolmogorov complexity or preferred foundations are inferred.

### Open question

- **Goal** — Determine whether two independent scientific descriptions remain optimal across reasonable charges for interfaces and nesting.
- **Where I stopped** — A one-bit change in a legal code reverses the preference on this finite family. Individual caps can force a particular count.
- **Clues toward a solution** — A lower bound on the amount of information crossing a fixed interface can survive an arbitrary change of reader.
- **Likely unlock** — Measure the interface and the cost of independent verification outside the model search. Register the competing languages before examining held-out regimes.
- **Smallest discriminating experiment** — Freeze one rule library, give all implementations identical side information and measure the range of interface and nesting prices for which using two entries strictly beats both alternatives.
