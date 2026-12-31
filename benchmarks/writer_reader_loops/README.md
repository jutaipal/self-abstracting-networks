# Iterated `Math ⇄ Graph` Writer–Reader Loop Debugger & Canonical Fixed-Point Theory

Branch: `writer-reader-math-graph-loops` (branched from `hypersphere-math-graph@d93e9c2f`; `main` untouched)

## Overview
Investigates the dynamical system $T^k = (R \circ W)^k$ (`Math_0 -> G_1 -> Math_1 -> ... -> Math_8`) across a **12-model diverse mathematical zoo** (Hamiltonian oscillator, nonlinear pendulum, rational Michaelis–Menten, asymmetric Lotka–Volterra, weighted graph diffusion, bipartite SIR, Hodge potential+curl, signed hypersphere shell, Lorenz chaos, bloated algebraic twins, Wolfram local hypergraph rewrite rule, and hybrid F06 rare pocket).

### Key Findings (5 Fresh Seeds `[7070, 18071, 22072, 31415, 27182]`)
- **Loop Debugging (`v1` Naive vs `v2` Debugged Canonical):** `v1` collapsed/diverged on **`9/12` models** (`1/12` fixed points); fixing the 5 loop-exposed bugs lifted `v2` to **`11/12` exact 8-hop fixed points (`0/12` divergent)** — leaving only `M12` with honest finite-sample boundary-attenuation drift (`0.054 → 0.144`).
- **Wolfram-Style Gauge Confluence:** Syntactically distinct gauge twins (`M10` bloated algebra, `M07` shifted potential gauge, `M08` extra disconnected negative balls) collapse to **`0.000000` twin distance on Hop 1** while cutting graph size **`48.1%–57.1%`**.
- **Does the Fixed-Point Pattern Help the Writer?** Controlled same-reader (`ReaderV2`) ablation across 5 seeds proves **YES on all 6 tested models**: Yoshida/RK4 canonical writing cuts 8-hop error **`1400×–1900×`** on ODEs (`M01`: `0.382 → 0.0002`, `M09`: `1.000 → 0.0007`), and F47 boundary-aware writing cuts 8-hop error on finite-sample geometry/pockets (`M08`: `0.0576 → 0.0311`, `M12`: `0.1704 → 0.1442`).
- **Honest Negative & Irreversible Findings:** Preserves Wolfram micro-history loss (`M11`, proved irreversible in Lean Thm 9), Lorenz chaotic trajectory divergence vs. law preservation (`M09`), `M12` boundary-attenuation shrinkage, and `M06` low-SNR SIR collapse at `σ = 0.01`.

### Key Artifacts
- **Lean 4.16.0 Proofs (10 new theorems, 52 total in branch, `0 sorry`):** [proofs/WriterReaderLoops.lean](proofs/WriterReaderLoops.lean), [proofs/verification.txt](proofs/verification.txt)
- **Unified Math-Graph IR & 12-Model Zoo:** [math_graph_ir.py](math_graph_ir.py)
- **v1 & v2 Writer/Reader + Loop Debugger:** [writer_reader_v1_v2.py](writer_reader_v1_v2.py)
- **5-Seed Benchmark & Raw Results:** [benchmark_writer_reader_loops.py](benchmark_writer_reader_loops.py), [results/writer_reader_loops_results.json](results/writer_reader_loops_results.json), [LEADERBOARD.tsv](LEADERBOARD.tsv)
- **Unit & Regression Tests (`25/25` green):** [test_writer_reader_loops.py](test_writer_reader_loops.py)
- **4-Page Visually Verified Report:** [Writer_Reader_Loops_Report.pdf](Writer_Reader_Loops_Report.pdf)
- **Honest Taxonomy of Losses & Negatives:** [OPEN_WALLS.md](OPEN_WALLS.md)
- **Replay:** `bash benchmarks/writer_reader_loops/replay.sh`
