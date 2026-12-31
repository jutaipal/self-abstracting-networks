# Reversible Subspace Block Reopening & GPU-Batched Graph Program Synthesis

**Continuation of Astra's `c5880e20`, `357766bc`, `GRAPH_PROGRAM_SYNTHESIS.md`, and `ef88986a`**  
Branch: `reversible-subspace-graph-programs` (branched from `origin/finite-hasa-certificates@357766bc`; `main` untouched)

## Overview

This study directly executes both proposed follow-ups from `357766bc`:

1. **Part A — Reversible Subspace Block Reopening, Partial-Overlap Geometry & Active Rare Recovery** ([subspace_reopening.py](subspace_reopening.py)):
   - Verifies exact bit-for-bit reproduction of Astra's `residual_pilot/checks.py` (7/7 lines match).
   - Tests Hadamard-gated recursive reversible block reopening (`Reopen_SAN`) against `Astra_Prefix`, `Astra_Reuse`, `MPPCA_EM`, and an ungated ablation (`Reopen_NoGate`) on 8 fresh seeds across all 9 original `residual_pilot` cases (**Suite A1**, seeds `84001–84008`).
   - Runs Astra's proposed discriminating geometry test (**Suite A2**, seeds `85001–85008`): two hidden 8D equal-dimension subspaces (zero internal spectral gap), matched-covariance 16D control, shared-axis partial overlaps ($k=2, 4$), and oblique rotations ($45^\circ, 20^\circ$).
   - Runs Astra's rare-component rank sweep (**Suite A3**, seeds `86001–86008`): passive uniform draws vs. residual-directed active acquisition through the missing rank (`24`) on the 3% rare 32D component.

2. **Part B — First Real GPU-Batched Graph Program Synthesis Benchmark on NVIDIA RTX 3060** ([gpu_graph_synthesis.py](gpu_graph_synthesis.py)):
   - Fixes the batch-coupled fixpoint cap flagged in `ir.py#L511-L523` with strict per-graph independent step caps (`n_nodes[g] + 4`) and convergence masks, verified to `0.0` CPU diff / `<= 1e-12` GPU FP64 diff.
   - **Experiment B1 (Exact Replay & Cost Crossover):** Replays identical $K \in \{16, 64, 256, 1024, 4096\}$ candidate lists across `ScalarCPU`, `VectorizedCPU`, `GPU FP32`, and `GPU FP64`, charging packing, H2D, warmup, execution, and D2H wall times to measure Astra's exact breakeven $h + \lceil K/P \rceil t < Kc$.
   - **Experiment B2 (Paired 2×2 + Controls & Counterexamples):** Tests `(Fixed vs. Learned Language) × (Scalar CPU vs. Batched RTX 3060 GPU)` plus `Distractor_Batched_GPU` (+3 unused routines) and `AblateTop_Batched_GPU` (removing `SUB_hop`) across 5 fresh seeds (`[7070, 18071, 22072, 31415, 27182]`) on 7 real held-out tasks (`G1`, `G3`, `G7`, `G9`, `G10` null noise, `G11` odd-cycle triangles, `G12` 3-hop double-dark), with Kraft-MDL multiple-testing control and unseen counterexample survival checks.

3. **Machine-Verified Lean 4.16.0 Formalization** ([proofs/SubspaceAndBatchBounds.lean](proofs/SubspaceAndBatchBounds.lean)):
   - 10 theorems compiled with `-DwarningAsError=true`, 0 `sorry`, constructive/standard axioms `[propext, Quot.sound]` only (audit log in [proofs/verification.txt](proofs/verification.txt)).

## Key Artifacts

- 4-page visually verified PDF report: [SAN_Reversible_Subspace_and_GPU_Graph_Synthesis_Report.pdf](SAN_Reversible_Subspace_and_GPU_Graph_Synthesis_Report.pdf)
- Honest negative findings & open walls: [OPEN_WALLS.md](OPEN_WALLS.md)
- Verbatim prompts: [MISSION.md](MISSION.md)
- Raw JSON results: [results/part_a_subspace_reopening.json](results/part_a_subspace_reopening.json), [results/part_b_gpu_graph_synthesis.json](results/part_b_gpu_graph_synthesis.json)
- Unit tests: [test_reversible_and_gpu.py](test_reversible_and_gpu.py)
- Full replay script: `bash benchmarks/reversible_subspace_graph_programs/replay.sh`
