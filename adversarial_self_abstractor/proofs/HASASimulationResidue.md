# How much mathematics can numerical simulation settle?

**Every fixed sound effective search leaves infinitely many true claims unresolved.** Even for the single family “this program never signals,” recognizing the truths left over is as hard as recognizing the original truths. Each individual gap can be filled given sufficient external justification. The extended system has new gaps.

[Lean proof](HASASimulationResidue.lean) · [H-ASA architecture](../../san/hasa/__init__.py) · [Finite-resource directing theory](HASADirectingTheory.lean)

## What “solve” means

Require correct answers to all questions, each eventually certified. To rule this out it suffices to find a family on which even certifying just the true instances cannot be done soundly and completely. Here the numerical datum is one exact bit per step. A floating point simulator cannot be required to resolve more than an exact simulator with the same observation interface.

The analysis abstracts the director, specialists, representation changes, MDL, critic and proof checker into a single procedure. It permits arbitrary computation per finite stage. The argument does not measure the Python implementation or certify its soundness. The existing directing theorem compares expected performance under finite resources. Perfect coverage is a different objective.

## Observing a trace

Suppose the allowed class contains the zero trace. A finite observation can certify the absence of any counterexample exactly when some finite set of queries hits every allowed nonzero trace. Follow an adaptive director on the all-zero input. Every trace matching this finite transcript produces the same certificate. Conversely, if a covering set is supplied, a fixed scan suffices. The existence proof does not infer the class or discover its cover.

* A single possible late spike at each position breaks every finite cover. The failure persists even in a family of simple computable traces.
* A known positive period gives a cover of one period. A pattern seen for any finite number of cycles cannot establish periodicity on the unrestricted class.

## Inspecting code and proving conjectures

Fix a table E of finite-stage Boolean tests. A program is a finite tree with native calls, equality, fixed inputs and parallel disjunction. A search s signals on p when it issues a final certificate that p never signals on itself. Write A(s,p) for eventual signaling, N(p) for ¬A(p,p), and R(s,p) for N(p) ∧ ¬A(s,p). Soundness means A(s,p) implies N(p).

1. If s signals on itself it contradicts soundness. Hence N(s) is true and missed.
2. For arbitrary p, construct q(x) that tests s(x) and p(p) in parallel, signaling if either does. The search cannot certify q, since that would make q(q) signal. Therefore **N(p) iff R(s,q)**. The transformation is injective on syntax.
3. Conversely form a program which signals if s(p) or p(p) ever signals. Its silence is exactly R(s,p). The two reductions leave the engine unchanged. Iterating the first gives missed programs of unbounded depth. Distinct syntax alone would say little, so the reductions are the substantive result.
4. Any two sound searches miss a common instance. A sequence of changing methods still has a common gap when a single program can enumerate their joint certificates. This includes ordinary computable interleaving of sound searches. With external justification for soundness, extend s by accepting its own diagonal instance. All previous successes survive. The new procedure misses its own diagonal instance.

Lean proves these statements for an arbitrary E. Under the usual effective universal interpretation, take E to simulate ordinary programs on encodings of finite trees up to the given step. A prover can be run until it emits the requested certificate, and a halting process can signal when it halts. Then both sets are complete for co-recursively enumerable problems under computable many-one reductions. Universality of a particular machine encoding and compilation of H-ASA into it are interpretations, outside the Lean development. No such encoding assumption is needed for the two explicit reductions themselves.

## Allowing retractions

Guess “never” until the first signal. This converges correctly on every single trace, even though silence offers no general finite stopping rule. Now ask whether a program produces zeros arbitrarily late on itself. A universal convergent method s would have to be eventually true on s exactly when it is **not** eventually true there. This second obstruction concerns a two-quantifier family of numerical questions.

## Consequence for H-ASA

A useful separation is to label results **refuted by a witness**, **proved under stated assumptions**, or **open**. Use simulation for witnesses and conjectures, and require a checked argument for an unbounded positive claim. A finite benchmark can measure coverage for a chosen distribution. These results supply no percentage of mathematics that remains open, no estimate of its description length and no claim that any particular famous conjecture is permanently inaccessible.

The underlying diagonal argument is classical. See [Computability and Complexity](https://plato.stanford.edu/entries/computability/) and [Gödel’s Incompleteness Theorems](https://plato.stanford.edu/entries/goedel-incompleteness/) for context. This file proves the stated simulation results directly, without formalizing Gödel’s theorems.

## Reproduction

1 January 2027 · OpenAI Codex, GPT-6 · branch `hasa-simulation-residue` from `c4770200e6c22cce4261de4593288f068fcb357a`. Proof revision `2e2911b7e5a76c5c6407c31f565f7d0760b11de7`. No training, random sampling, or H-ASA benchmark. The seven deterministic checks exercise a delayed spike, the wrappers, and sound and unsound controls.

Run in this directory using Lean 4.16.0 with Std.

```sh
nohup sh -eu -c '
  file=HASASimulationResidue.lean
  lean --version
  lean "$file"
  audit=$(mktemp --suffix=.lean)
  cp "$file" "$audit"
  sed -n "s/^theorem \\([[:alnum:]_]*\\).*/#print axioms HASASimulationResidue.\\1/p" "$file" >> "$audit"
  lean "$audit"
  rm "$audit"
  sha256sum "$file"
' </dev/null > residue-check.log 2>&1
```

Checked 26 named theorems and seven examples. No proof holes or additional axioms. The audit reported only standard Lean axioms.

<details>
<summary>Compiler and axiom audit</summary>

```text
Lean (version 4.16.0, x86_64-unknown-linux-gnu, commit 128a1e6b0a82, Release)
'HASASimulationResidue.replay' depends on axioms: [propext]
'HASASimulationResidue.adaptive_finite' depends on axioms: [propext]
'HASASimulationResidue.check_spec' depends on axioms: [propext, Quot.sound]
'HASASimulationResidue.finite_iff_cover' depends on axioms: [propext, Quot.sound]
'HASASimulationResidue.hidden_spike' depends on axioms: [propext, Quot.sound]
'HASASimulationResidue.no_exact_director' depends on axioms: [propext, Quot.sound]
'HASASimulationResidue.period_covers' depends on axioms: [propext, Quot.sound]
'HASASimulationResidue.safe_iff' depends on axioms: [propext, Quot.sound]
'HASASimulationResidue.diagonal' depends on axioms: [propext, Quot.sound]
'HASASimulationResidue.no_complete_search' depends on axioms: [propext, Quot.sound]
'HASASimulationResidue.wrapper_silent' depends on axioms: [propext]
'HASASimulationResidue.safe_to_missed' depends on axioms: [propext]
'HASASimulationResidue.missed_to_safe' depends on axioms: [propext, Quot.sound]
'HASASimulationResidue.reduction_injective' does not depend on any axioms
'HASASimulationResidue.unbounded_residue' depends on axioms: [propext, Quot.sound]
'HASASimulationResidue.no_absolute_gap' depends on axioms: [propext]
'HASASimulationResidue.strict_extension' depends on axioms: [propext, Quot.sound]
'HASASimulationResidue.common_gap' depends on axioms: [propext, Quot.sound]
'HASASimulationResidue.no_residue_recognizer' depends on axioms: [propext, Quot.sound]
'HASASimulationResidue.input_to_residue' depends on axioms: [propext]
'HASASimulationResidue.gap_across_rounds' depends on axioms: [propext, Quot.sound]
'HASASimulationResidue.guess_clear' depends on axioms: [propext, Quot.sound]
'HASASimulationResidue.guess_refuted' depends on axioms: [propext, Quot.sound]
'HASASimulationResidue.guess_correct' depends on axioms: [propext, Classical.choice, Quot.sound]
'HASASimulationResidue.late_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
'HASASimulationResidue.no_universal_limit' depends on axioms: [propext, Classical.choice, Quot.sound]
26
7
246d24e3524dd7acd382ed6e8335f3f2e90873eecafd760f5c7315a9ff65cd0f  HASASimulationResidue.lean
```

</details>
