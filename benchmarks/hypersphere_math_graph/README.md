# HSS-GraphLang: Signed Hypersphere-Subtraction Graph Algebra for Noisy Finite Math ⇄ Graph Round-Trips

Branch: `hypersphere-math-graph` (branched from `hasa-graphlang@62cbe0b6`; `main` untouched)

## Overview

`HSS-GraphLang` extends `SAN-GraphLang` + 4-Tier HASA recursion to transform **interpretable mathematical models to finite typed graphs and back** under real-world sensor noise and finite structure — using **Signed Hypersphere Subtraction** across three unified mechanisms:
1. **Geometry (`Math ⇄ Signed Nerve Graph`):** Non-convex shells, cavities, crescents, and multi-lobe regions compile to finite signed overlap graphs with exact Red Plenty nerve pruning (Lean Theorem 6) and decompile deterministically back to radial inequalities & LaTeX.
2. **Noise & Residual Peeling (`Noise Hypersphere Gate`):** Empirical-Bayes mutual-information MDL + finite resolution floor (`0/5` null false positives vs `5/5` un-gated) plus **Cycle-Witness Hodge gating** (Lean Theorems 9–10) separating pure scalar potentials from non-conservative curl fields.
3. **Falsification & Multi-Lobe Carving:** Subtracting an exclusion ball from a prior ball breaks convexity (Lean Theorem 11); HASA tracks surviving lobes and synthesizes 1 active probe (`21×–33×` lower error than greedy averaging, `0%` vs `100%` landing inside the excluded hole), and performs reversible multi-scale node coarse-graining + symmetry-breaking splits (`48 -> 3.2 -> 4.2` nodes, `9.2×` OOD RMSE drop).

## Architecture & Key Artifacts
- **[proofs/HypersphereSubtraction.lean](proofs/HypersphereSubtraction.lean) & [proofs/verification.txt](proofs/verification.txt):** **13 machine-verified Lean 4.16.0 theorems** (`-DwarningAsError=true`, `0 sorry`, standard axioms only), including exact nerve-pruning round-trip, cycle-curl noise exclusion, constructive two-lobe non-convexity, finite-graph mass conservation, and constructive finite-resolution decidability.
- **[hss_core.py](hss_core.py):** Physical-dimensional unit typechecker (`PhysDim`), signed nerve-graph compiler/evaluator (CPU + RTX 3060 `25.2×` FP32 / `17.9×` FP64), conserved diffusion incidence graph, bipartite multi-body reaction hypergraph (`SIR`), Hodge cycle-curl decomposition, and deterministic symbolic decompiler.
- **[hasa_hss_discovery.py](hasa_hss_discovery.py):** 4-Tier HASA noisy discovery engine (residual-shell peeling, Red Plenty edge & reaction pruning, cycle-witness gate, multi-lobe active probe synthesis, and reversible coarse-graining/split).
- **[benchmark_hss_roundtrip.py](benchmark_hss_roundtrip.py):** 6-experiment × 5-fresh-seed benchmark suite (`results/hss_roundtrip_results.json`, `LEADERBOARD.tsv`).
- **[test_hss_math_graph.py](test_hss_math_graph.py):** `7/7` passing unit tests (+ `8/8` `hasa_graphlang` regression tests = `15/15` green).
- **4-Page Visually Verified Report:** [HSS_Math_Graph_Report.pdf](HSS_Math_Graph_Report.pdf)
- **Honest Limits & Open Walls:** [OPEN_WALLS.md](OPEN_WALLS.md)
- **Verbatim Prompts:** [MISSION.md](MISSION.md)
- **Replay:** `bash benchmarks/hypersphere_math_graph/replay.sh`
