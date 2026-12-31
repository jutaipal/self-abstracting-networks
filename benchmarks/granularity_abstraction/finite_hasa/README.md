# Finite guarantees for H-ASA
31 December 2026

[Six-page proof note](FiniteHASA.pdf) · [Lean source](FiniteHASA.lean) · [Numerical checks](check_finite.py) · [Verification log](verification.txt)

The note addresses four questions in H-ASA v0.5.1 under explicit finite assumptions. The source is [FiniteHASA.tex](FiniteHASA.tex). The files here are standalone. They change no predictor or benchmark.

## Promising direction

[Resource-dependent geometry of abstraction](resource_geometry/README.md) connects reversible state merges, transformation costs and the dimension of action advantages. Includes a finite regret bound, a four-state counterexample and a small polygon-length pilot. Predictive benefit remains open.

## What this gives SAN

For a proposed state merge in a fixed context, suppose a scalar decoder must predict each audited change by subtracting its two state scores. Keep the original endpoints when mapping each comparison onto code labels. Include reverse constraints, self-loops and any uncertainty in the required differences. At tolerance e, subtract e from each directed upper endpoint. A positive cycle in that graph rules out **every** such decoder. With bounded two-way demands and no positive cycle, maximum incoming walk scores give a feasible decoder.

A cycle identifies a set of conflicting constraints. With fixed evidence and tolerance, a successful split must break at least one identification along it. The cycle need not identify a unique edit. Check the unmerged graph first. If that already fails, splitting cannot fix the requested guarantee. Check uncertainty, conflicting observations and the assumption of a scalar state potential. If evidence components are disconnected, seek an informative comparison between them.

For a general SAN task, first specify which scores, transitions, contexts and decoder restrictions are scientifically justified. A generic computational graph does not automatically have this structure. The certificate concerns attainable prediction error for a fixed encoding. A proof of optimal macro size, minimum program length or real-world performance would require additional evidence.

## Next discriminating experiment

- **Goal.** Test whether the witness improves reversible editing and data acquisition over a residual-only strategy.
- **Where the evidence ends.** The small checks verify algebra and feasibility. No downstream benefit has been measured.
- **Clues.** Compare three cases that can produce similar residuals. Use a wrong merge, missing links and a genuinely inconsistent cycle. Include an uninformative control.
- **Candidate intervention.** Preserve rival edits. Compare splits at witness junctions and measurements that distinguish rival predictions. Keep discovery separate from confirmation.
- **Smallest test.** On synthetic difference tasks compare with residual-guided and random edits, a no-edit baseline and exhaustive tiny solutions. Match the edit, query and compute budgets. Report held-out errors, false splits, missed distinctions, costs and negative results across fresh seeds.

## Reproduce in a scratch directory

Lean 4.37.1 with the standard library, Python 3.12.16 with NumPy 2.3.5, and pdfLaTeX with Latin Modern and AMS fonts were used. From this directory with the tools on PATH, run

```bash
nohup bash -eu -c '
lean --version
lean -DwarningAsError=true -o FiniteHASA.olean FiniteHASA.lean
LEAN_PATH=. lean Audit.lean
python3 check_finite.py > replay.txt
diff -u checks.txt replay.txt
pdflatex -interaction=nonstopmode -halt-on-error FiniteHASA.tex
' > replay.log 2>&1
```

The verification.txt file records the compiler version and the dependencies of all 16 public Lean theorems including helper lemmas. There is also one private lemma. Axioms are limited to propext, Classical.choice and Quot.sound. No sorry, custom axioms or native decision tactics. The formal proof of compression establishes feasibility at a given tolerance. Taking the maximum cycle mean to obtain the critical real-valued tolerance, the statistical inequalities, the smooth calculus result and several other corollaries are proved on paper. See page 6.

## Reproducible checks

check_finite.py is deterministic. It uses direct decoder enumeration on a grid justified by the integrality of the feasibility problem and cycle lengths at most three. It checks two edge sets, five partitions and 45 pairs of possible worlds, including identical pairs. This tests the formula and implementation on finite examples. It is not a benchmark of the SAN code. Random overlap tests use seed 20261231. Two runs gave identical checks.txt output.

## SAN context in jutaipal/self-abstracting-networks

- https://github.com/jutaipal/self-abstracting-networks/blob/275e8d15/san/hasa/state_potential.py#L626-L637
- https://github.com/jutaipal/self-abstracting-networks/blob/275e8d15/adversarial_self_abstractor/proofs/HASADirectingTheory.lean#L211-L234
- https://github.com/jutaipal/self-abstracting-networks/blob/7903bc2/san/hasa/soviet_planning.py#L166-L202

## Request

> OK, can you prove what is unproven here?

The supplied image lists non-convex neural state-potential bounds, beyond-support OOD tail certification, smooth continuous feedback pricing, and multi-discipline director transfer as open. The image is not included.
