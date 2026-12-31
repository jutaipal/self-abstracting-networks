# Iterated `Math ⇄ Graph` Writer–Reader Loop Debugger, Blind Weak-Form v3, Autonomous `T²` Self-Auditor & Wolfram Multiway Confluence

Branch: `writer-reader-math-graph-loops` (branched from `hypersphere-math-graph@d93e9c2f`; `main` untouched)

## Overview
Investigates the iterated dynamical system $T^k = (R \circ W)^k$ (`Math_0 -> G_1 -> Math_1 -> ... -> Math_8`) across a **16-model diverse mathematical zoo** (12 core models `M01`–`M12` + 4 unseen OOD frontier models `M13`–`M16`: Van der Pol limit cycle, bistable Hill cooperativity $n=2$, Wolfram confluent vs. non-confluent multiway hypergraphs, and coupled HSS annulus + Hodge $H_1$ harmonic circulation).

### Key Findings (5 Fresh Seeds `[7070, 18071, 22072, 31415, 27182]`)
- **v1 → v2 → v3 Clean 8-Hop Fixed Points:** `v1` (`1/12`, `9/12` divergent) $\to$ `v2` (`11/12` at 100% FP) $\to$ **`v3` (`15/16` at 100% FP including all 4 unseen OOD models `M13`–`M16`)**; on Wall 1 (`M12`), active F47 straddling pairs + exact $O(N \log N)$ cumsum radius optimization cut Hop-8 $L_2$ error **`3.5×`** (`0.1442 → 0.0408`, `60%` FP) and Hop-8 `q99` tail error **`1.124 → 1.6e-13`** under the same `N = 1000` budget.
- **Wall 2 Broken by Blind Weak-Form Reading (Zero Oracle $\sigma$):** Blind 3rd-difference noise estimation (`MAE = 0.00053`) + Galerkin integration-by-parts beats `v2` (Oracle $\sigma$, SavGol) by **`52.2×` on `M01`**, **`29.4×` on `M09` Lorenz chaos** (12s traj RMSE `0.839 → 0.090`), **`17.0×` on `M05`**, **`14.1×` on `M02`**, and **`7.1×` on `M06` SIR at `σ = 0.01`** (`0.361 → 0.051`; `15.3×` at `σ = 0.005`), while honestly recording the noisy `M03` rational ridge trade-off (`0.088` vs `0.125`; same traj RMSE `0.026`) and high-noise SIR (`σ ≥ 0.02`) & `M12` (`σ = 0.70`) cliffs.
- **Autonomous Unsupervised `(T² + Hop-1 Residual)` Self-Debugger:** Pure `T²` idempotence misses lossy subspace projections (`P² = P` yet `P ≠ I`, proved in Lean Thm 17). Pairing `T²` with Hop-1 internal residual achieves **`45/45` (`100%`)** bug-detection recall across 9 single & compound bugs, **`41/45` (`91.1%`)** post-repair 8-hop fixed-point recovery, and **`0/20` (`0.0%`)** false positives on clean canonical null controls.
- **Wolfram Multiway Causal Invariance & Coupled $H_1$ Topology:** Confluent diamond rewrites collapse all 12 random evaluation orders to **`1.0` isomorphism class (`0.000` divergence)** at depths 2–4 (Lean Thm 14), whereas overlapping non-confluent rewrites splinter into **`12.0/12` distinct non-isomorphic graphs (`1.000` divergence)**. On `M16`, destroying the HSS cavity destroys $H_1$ harmonic circulation (`h1_curl_err = 1.000`, Lean Thm 16); `v3` preserves both (`h8 = 0.0176`, `h1_curl_err = 0.0000`, `100%` FP).

### Key Artifacts
- **Lean 4.16.0 Proofs (18 new theorems across `WriterReaderLoops.lean` + `WriterReaderV3.lean`; 60 total in branch, `0 sorry`):** [proofs/WriterReaderLoops.lean](proofs/WriterReaderLoops.lean), [proofs/WriterReaderV3.lean](proofs/WriterReaderV3.lean), [proofs/verification_v3.txt](proofs/verification_v3.txt)
- **Core Code:** [math_graph_ir.py](math_graph_ir.py), [writer_reader_v1_v2.py](writer_reader_v1_v2.py), [writer_reader_v3.py](writer_reader_v3.py)
- **5-Seed Benchmarks & Results:** [benchmark_writer_reader_loops.py](benchmark_writer_reader_loops.py), [benchmark_writer_reader_v3.py](benchmark_writer_reader_v3.py), [results/writer_reader_v3_results.json](results/writer_reader_v3_results.json), [LEADERBOARD_V3.tsv](LEADERBOARD_V3.tsv)
- **Unit & Regression Tests (`32/32` green):** [test_writer_reader_loops.py](test_writer_reader_loops.py), [test_writer_reader_v3.py](test_writer_reader_v3.py)
- **4-Page Visually Verified PDF Reports:** [Writer_Reader_Loops_Report.pdf](Writer_Reader_Loops_Report.pdf) (v1/v2) & [Writer_Reader_V3_Report.pdf](Writer_Reader_V3_Report.pdf) (v3)
- **Honest Taxonomy of Losses & Negatives:** [OPEN_WALLS.md](OPEN_WALLS.md)
- **One-Command Replay:** `bash benchmarks/writer_reader_loops/replay.sh`
