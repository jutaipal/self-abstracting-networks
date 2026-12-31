# SAN-GraphLang: A Typed Incidence Graph Programming Language Built via HASA Recursion

Branch: `hasa-graphlang` (branched from `reversible-subspace-graph-programs@fdd4c0da`; `main` untouched)

## Overview

`SAN-GraphLang` generalizes programming-language primitives to graphs $G = (V, E)$ via a **typed permutation-equivariant incidence algebra** (`Node`, `Edge`, `Pair`, `Triple`, `Scalar`, plus certified per-graph `fix` / `repeat` with $O(1)$-memory Floyd period-$k$ detection and reversible parameterized subroutines `def`), and builds its subroutine library recursively across abstraction levels (`L0 -> L1 -> L2`) using a 4-tier **Hierarchical Adversarial Self-Abstraction (HASA)** loop.

### Architecture
- **[graphlang_core.py](graphlang_core.py):** Immutable AST, static type checker (`Node`, `Edge`, `Pair`, `Triple`, `Scalar`), exact reversible macro expander & disaggregator, pure CSE repeated-subexpression anti-unification extractor (zero hand-coded lift rules), `step_mod3`, `neg_cycle_witness`, and concrete surface syntax parser/pretty-printer.
- **[graphlang_runtime.py](graphlang_runtime.py):** Hybrid CPU / NVIDIA RTX 3060 batched DAG runtime executing arbitrary `GraphLang` ASTs with strict per-graph independent step caps (`n_nodes[g] + 4`), Floyd's tortoise-and-hare period-$k$ oscillation detection, explicit termination status (`CONVERGED | TRUNCATED | OSCILLATED | DIVERGED`), and exact batch independence.
- **[graphlang_bytecode_vm.py](graphlang_bytecode_vm.py):** Level-aligned, op-fused GPU Bytecode VM that compiles heterogeneous AST frontiers into a CSE-deduplicated register tape, achieving **`11.23x` speedup over CPU (`7.72x` over v1 GPU)** at `K = 2048` on RTX 3060 with FP64 error `1.7e-13`.
- **[hasa_recursive_synthesizer.py](hasa_recursive_synthesizer.py):** 4-Tier HASA recursive language builder:
  - **Tier 0 (Gatekeeper):** Untouched `val_confirm` split, fixpoint health filter (including Floyd period-$k$), and Kraft-MDL multiple-testing tax.
  - **Tier 1 (Adversarial Critics):** Multi-probe observational-equivalence counterexample critic (1 active query on max-variance probe) + reversible disaggregation critic.
  - **Tier 2 (Explorers & Refactorer):** Purely type-driven compositional AST frontier synthesizer + pure CSE anti-unification extractor.
  - **Tier 3 (Crystal-Fluid Consolidator):** Recursive level promotion (`L0 -> L1 -> L2`) + Red Plenty distractor pruning auditor.
- **[proofs/GraphLangSoundness.lean](proofs/GraphLangSoundness.lean) & [proofs/GraphLangV2Theorems.lean](proofs/GraphLangV2Theorems.lean):** **21 machine-verified Lean 4.16.0 theorems** (`-DwarningAsError=true`, `0 sorry`, standard axioms only; verified in [proofs/verification.txt](proofs/verification.txt) and [proofs/verification_v2.txt](proofs/verification_v2.txt)), proving semantic macro preservation, shortcut vs. unclosed composition, Floyd period-$k$ detection, negative-cycle witness soundness, exact anti-unification, VM/AST equivalence, and 3-channel monotonicity.
- **[benchmark_hasa_graphlang.py](benchmark_hasa_graphlang.py) & [benchmark_v2_walls.py](benchmark_v2_walls.py):** Full v1 5-arm × 12-task × 5-seed benchmark (`60/60` for `HASA_L2_Recursive_Full`) plus v2 wall-breaking suite covering the op-fused Bytecode VM (`K = 32..2589`), `N3` period-3 Floyd audit, pure anti-unification, `U6` 3-channel mod-3 distance (`209` ops), `U7` negative-cycle detector, `U8` 2-seed Voronoi territory (`37` ops), and `G1+TriProbe`.

## Key Artifacts
- 4-page visually verified report: [SAN_HASA_GraphLang_Report.pdf](SAN_HASA_GraphLang_Report.pdf)
- Honest negative findings & open walls: [OPEN_WALLS.md](OPEN_WALLS.md)
- Leaderboard & raw JSON: [LEADERBOARD.tsv](LEADERBOARD.tsv), [results/hasa_graphlang_results.json](results/hasa_graphlang_results.json), [results/hasa_graphlang_v2_walls.json](results/hasa_graphlang_v2_walls.json)
- Verbatim prompts: [MISSION.md](MISSION.md)
- Unit tests (`8/8` passing): [test_hasa_graphlang.py](test_hasa_graphlang.py)
- Replay: `bash benchmarks/hasa_graphlang/replay.sh`
