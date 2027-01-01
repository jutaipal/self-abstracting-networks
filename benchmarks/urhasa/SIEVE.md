# Finite primitive elimination and bounded iteration

Branch urHASA-primitive-sieve from e6ced156. Opt-in modules only. Existing writer defaults unchanged.
From repository root run with Lean 4.16 and Python

    nohup lean benchmarks/urhasa/theory/Sieve.lean
    nohup python -m benchmarks.urhasa.check_sieve > /tmp/sieve.json
    nohup python -m benchmarks.urhasa.check_iteration > /tmp/iteration.json
    cmp /tmp/sieve.json benchmarks/urhasa/sieve.json
    cmp /tmp/iteration.json benchmarks/urhasa/iteration.json

Sieve.criterion assumes a full optimum exists. The reduced vocabulary preserves
its value iff each feasible program has a retained feasible witness of no greater
length. Necessity uses the retained optimum. Sufficiency applies coverage to the
original optimum. Sieve.replace gives a local certificate for prefix streams
under additive charges and loss determined by signatures. Put malformed streams
above the error cap. Arity and full tables preserve parsing and semantics.
Sieve.repeat_safe handles equal transition functions and a fixed count.
These proofs concern mathematical contracts. Python is tested separately.

Call sieve(language, costs) with a pure finite indexed Language and frozen
(bits, work) per use. Keep the original dictionary for coding and rollback.
Do not equate rotations, label permutations or partial observations. Search
cost, learned sharing, dictionary changes and wall clock require separate
accounting. An outside macro or symmetry needs a costed context witness.

Deterministic exhaustive checks, no fitted data, random sampling or inference.
Full, Pareto and shortest-only grammars generated 24390, 3152 and 1112 trees
up to three applications. All 16 two-input Boolean targets, work 0..12 and
Hamming tolerance 0..4 gave 993 feasible and 47 infeasible cells. Zero Pareto
mismatches as required. Shortest-only lost feasibility in 17 and increased length
in three. XOR at work one requires fast. All 256 axial radius-one rules are distinct
on labelled ports. An extra parity implementation collapsed to rule 90.

Iterate uses a new outer prefix around the original Code.term, conditional on
fixed arity and vocabulary. Single evaluation costs one tag bit. For n>=2 use
one tag plus Elias gamma(n-1), charging the body once and one dispatch per step.
This wrapper has no legacy Writer serialization support. On Z/7, all words of
length 0..6 with counts 1..6 at work <=12 agreed with independent unrolling.
All 14 translations/reflections at budgets 1..12 agreed before and after pruning.
32 strict savings versus count one under the same tag. Offset three at budget
12 costs 9 bits and 6 units versus 14 bits and 4 units. Arithmetic smoke test
iterates squaring three times. Unit prices ignore big integer growth.

Goal — extend to data-dependent recursion and shared definitions.
Where I stopped — fixed counts and supplied execution prices only.
Clues — equal outputs can mask unequal stopping time and sharing costs.
Likely unlock — prove termination or enforce fuel and certify whole-program
prices including predicates, shared bodies and state. No predictive or PWM500
claim follows from this finite solver check.
