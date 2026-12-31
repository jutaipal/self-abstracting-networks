# Open Walls, Honest Negative Results & Deferred Paths (`reversible-subspace-graph-programs`)

Preserving every measured failure mode, counterexample, and open boundary discovered while continuing Astra's `c5880e20`, `357766bc`, `GRAPH_PROGRAM_SYNTHESIS.md`, and `ef88986a`.

---

## Wall 1: Small-Angle Oblique Subspace Resolution (`Suite A2: oblique_angle_20deg`)

- **Measured result:** On two 8D subspaces tilted by only $\theta = 20^\circ$ across all 8 principal angles, `Reopen_SAN` (using Astra's 95% squared-norm cutoff `FRACTION = 0.95`) recovers `100.0%` exact dimension (`8D`) yet merges both subspaces into their single 8D bisector (`50.0%` membership accuracy, `27.2°` principal angle error), whereas log-residual `MPPCA_EM` separates them (`100.0%` membership, `0.0°` error).
- **Exact mathematical cause:** The midpoint 8D subspace captures $\cos^2(\theta/2) = \cos^2(10^\circ) = 0.9698 > 0.95$ of the squared norm of *both* subspaces, so the 95%-energy trigger never sees a residual deficit (unlike $\theta = 45^\circ$, where $\cos^2(22.5^\circ) = 0.8536 < 0.95$ and `Reopen_SAN` gets `100.0%` membership and `0.0°` angle error).
- **Next discriminating step:** Replace the fixed 95% energy cutoff with a log-residual Hadamard excess test on the orthogonal remainder (testing whether 2-subspace log-residual variance improves over the Hadamard row-mixed control even when total explained energy exceeds 95%) while verifying `0/8` false splits on `single` and `matched` controls.

---

## Wall 2: Weak-Axis Thin Objects (`thin`) & Additive Noise Ceiling (`jitter`)

- **Measured result:** On `thin` (15% relative axis SD after the first two axes), `Reopen_SAN` stays at `66.3%` exact (missing the 8D group, identical to `Astra_Reuse`), because weak axes contribute $(0.15)^2 = 2.25\%$ variance—below the 95% squared-norm threshold. On `jitter` (additive Gaussian noise of RMS 0.15 in 1,024D), exact pre-noise recovery remains `80.9%` (`15.0%` unresolved).
- **Exact cause:** A fixed isotropic 95% energy cutoff cannot separate very thin axes from isotropic noise without task-conditioned supervision or a noise-model likelihood.
- **Next discriminating step:** Pair reversible subspace archives with action-advantage / downstream residual weighting so weak axes that change downstream decisions are preserved regardless of low unsupervised variance.

---

## Wall 3: Small-Frontier GPU Latency Floor (`Exp. B1: K <= 256`)

- **Measured result:** On our NVIDIA GeForce RTX 3060 (12 GB, PyTorch 2.8.0+cu128), GPU batching is strictly **slower** than CPU for small candidate frontiers ($K \in \{16, 64, 256\}$): e.g., at $K = 16$, Scalar CPU takes `5.7 ms` vs GPU FP32 `141.1 ms` (plus `465.9 ms` one-time CUDA warmup). GPU only crosses over near $K \approx 1024$ and wins decisively at $K = 4096$ (`~5.7×` vs Vectorized CPU, with `max_abs_err <= 1e-6` in FP32 and `<= 2e-15` in FP64).
- **Root cause:** Per-iteration PyTorch kernel launch + host-to-device sparse transfer latency ($h \approx 80\text{–}100\text{ ms}$) dominates small $K$ (formalized in Lean 4 as `small_frontier_cpu_wins`).
- **Engineering decision (per `GRAPH_PROGRAM_SYNTHESIS.md`):** Keep a hybrid dispatcher: route frontiers with $K < 512$ to CPU and only dispatch $K \ge 1024$ (or persistent device-resident multi-round frontiers) to CUDA.

---

## Wall 4: Tree-Only Observational Equivalence vs. Triangle Counterexamples (`G1`)

- **Measured result:** On `G1_tree_z2_parity_weighted` (trees only), both 2-hop scalar parity (`fix_or[eq(1)->eq(1)]`) and the 2-channel wave (`pair_wave[eq(1)]`) achieve `0.0000` tree RMSE, and MDL/search picks the simpler scalar program—resulting in **0% survival** when probed on an unseen triangle counterexample, unless the learner actively queries an odd-cycle graph or trains on non-bipartite `G11`.
- **Takeaway:** Counterexample survival strictly requires either (a) non-bipartite counterexample synthesis in the query domain (`FiniteHASA` Theorem 4) or (b) retaining observationally equivalent rival specifications until an admissible distinguishing probe is executed.

---

## Wall 5: Typed Graph Language vs. Unrestricted Open-Ended AST Compilation

- **Scope limit:** Experiment B2 validates GPU frontier batching, per-graph batch independence, Kraft-MDL multiple-testing control, distractor branching drag, and reusable subroutine depth compression (`SUB_hop`, `SUB_frontier`, `SUB_lap`) on a typed 5-family executable graph language. Compiling arbitrary dynamically nested multi-branch ASTs with heterogeneous loop structures into fused Triton/CUDA kernels without Python loop overhead remains an open engineering wall.
