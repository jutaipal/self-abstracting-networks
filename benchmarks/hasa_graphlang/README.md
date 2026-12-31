# SAN-GraphLang: A Typed Incidence Graph Programming Language Built via HASA Recursion

Branch: `hasa-graphlang` (branched from `reversible-subspace-graph-programs@fdd4c0da`; `main` untouched)

## Overview

`SAN-GraphLang` generalizes programming-language primitives to graphs $G = (V, E)$ via a **typed permutation-equivariant incidence algebra** (`Node`, `Edge`, `Pair`, `Scalar`, plus certified per-graph `fix` / `repeat` and reversible parameterized subroutines `def`), and builds its subroutine library recursively across abstraction levels (`L0 -> L1 -> L2`) using a 4-tier **Hierarchical Adversarial Self-Abstraction (HASA)** loop.

### Architecture
- **[graphlang_core.py](graphlang_core.py):** Immutable AST, static type checker, exact reversible macro expander & disaggregator, Plotkin/canonical anti-unification subroutine extractor, and concrete surface syntax parser/pretty-printer.
- **[graphlang_runtime.py](graphlang_runtime.py):** Hybrid CPU / NVIDIA RTX 3060 batched DAG runtime executing arbitrary `GraphLang` ASTs via structural template grouping, with strict per-graph independent step caps (`n_nodes[g] + 4`), explicit termination status (`CONVERGED | TRUNCATED | OSCILLATED | DIVERGED`), and exact batch independence.
- **[hasa_recursive_synthesizer.py](hasa_recursive_synthesizer.py):** 4-Tier HASA recursive language builder:
  - **Tier 0 (Gatekeeper):** Untouched `val_confirm` split, fixpoint health filter, and Kraft-MDL multiple-testing tax.
  - **Tier 1 (Adversarial Critics):** Multi-probe observational-equivalence counterexample critic (1 active query on max-variance probe) + reversible disaggregation critic.
  - **Tier 2 (Explorers & Refactorer):** Purely type-driven compositional AST frontier synthesizer + autonomous anti-unification extractor.
  - **Tier 3 (Crystal-Fluid Consolidator):** Recursive level promotion (`L0 -> L1 -> L2`) + Red Plenty distractor pruning auditor.
- **[proofs/GraphLangSoundness.lean](proofs/GraphLangSoundness.lean):** 10 machine-verified Lean 4.16.0 theorems (`-DwarningAsError=true`, `0 sorry`, standard axioms only).
- **[benchmark_hasa_graphlang.py](benchmark_hasa_graphlang.py):** 5-arm matched-budget benchmark across 12 held-out tasks × 5 fresh seeds (`60` episodes/arm), spanning classic transfer/hard walls (`G1`, `G3`, `G7`, `G9`, `G11`, `G12`), 5 brand-new unfamiliar graph algorithm families (`U1` weighted Bellman-Ford, `U2` odd-cycle bipartiteness detector, `U3` edge potential curl witness, `U4` 4-hop triple-dark chain, `U5` Kirchoff flux divergence), null noise (`N1`), oscillation safety (`N2`), and RTX 3060 arbitrary-AST DAG scaling.

## Key Artifacts
- 4-page visually verified report: [SAN_HASA_GraphLang_Report.pdf](SAN_HASA_GraphLang_Report.pdf)
- Honest negative findings & open walls: [OPEN_WALLS.md](OPEN_WALLS.md)
- Leaderboard & raw JSON: [LEADERBOARD.tsv](LEADERBOARD.tsv), [results/hasa_graphlang_results.json](results/hasa_graphlang_results.json)
- Verbatim prompt: [MISSION.md](MISSION.md)
- Unit tests: [test_hasa_graphlang.py](test_hasa_graphlang.py)
- Replay: `bash benchmarks/hasa_graphlang/replay.sh`
