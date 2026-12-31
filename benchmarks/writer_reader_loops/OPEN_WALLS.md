# Taxonomy of Losses, Negative Results & Open Frontier Walls (`writer-reader-math-graph-loops`)

Every bug, loss mechanism, and negative finding discovered by iterating $T^k = (R \circ W)^k$ ($k = 1 \dots 8$) across 12 diverse models × 5 fresh seeds `[7070, 18071, 22072, 31415, 27182]` is recorded honestly below.

## Four-Class Taxonomy of What Gets Lost in `Math ⇄ Graph` Loops

### Class I — Fixable Writer/Reader Bugs (All Diagnosed via Loops & Fixed in v2!)
1. **Forward-Euler Energy Drift (`M01` Harmonic Oscillator, `M04`, `M05`, `M06`, `M09`):** Naive Euler writing amplifies harmonic energy by $(1 + h^2)$ every step (proved in Lean Thm 6), causing `v1` to blow up (`h8 = 0.376`, energy error `> 999` on `M01`, `22.9` on `M04`, `5.01` on `M09`). Fixed by **4th-order Yoshida symplectic / RK4 integration** matched to 4th-order central differences (`h8 = 0.0000–0.0007`).
2. **Adjoint Order Mismatch (Caught in Mid-Sprint Debugging!):** Pairing 2nd-order Störmer-Verlet with 4th-order central differences produced a hidden `0.0015/hop` phase-shift drift (`h8 = 0.0118`); upgrading to 4th-order Yoshida symplectic collapsed it `60×` to `0.0002`.
3. **Missing Elementary Factor Primitives (`M02` Pendulum, `M03` Michaelis–Menten):** A polynomial-only basis explodes over loops (`h8 = 99.0` on Pendulum, `6.29` on Michaelis–Menten). Adding typed `sin`/`cos` and profiled rational `mm_sat` nodes yielded exact fixed points (`0.0000` and `0.0001`).
4. **Collinear Basis Hallucination (Caught on `M09` Lorenz!):** Adding `sin(X)` alongside `X` caused BIC to hallucinate a spurious `-0.181*sin(X)` on Lorenz `dY/dt` to soak up `O(dt^4)` dust; adding a `min_rel_var_gain` guard eliminated it completely.
5. **Structural Feature Dropping (`M07` Curl, `M08` Cavity, `M12` Rare Pocket):** `v1` silently dropped Hodge curl (`curl_err = 1.0`), concentric cavities (`h8 = 0.560`), and localized rare pockets (`q99 = 4.79`). Fixed via Cycle-Witness Hodge, Signed HSS subtraction, and F06 carved-pocket reading.

### Class II — Irrelevant Gauge / Syntactic Loss (Beneficial Canonicalization!)
- Algebraic cancelling terms (`M10`: `27 → 14` graph size, `48.1%` smaller), additive potential shifts (`M07`: `+7.5` vs `-12.0` → `0.0` canonical diff), and disconnected negative hyperspheres (`M08`: `7 → 3` graph size, `57.1%` smaller) are **lost on Hop 1**, producing exact **Wolfram-style gauge confluence** (`0.000000` twin distance) and exact idempotence ($T^k = T$, Lean Thms 2 & 4–5).

### Class III — Finite-Resolution & Noise-Ball RG Contraction (Scale-Dependent Loss!)
1. **Boundary-Attenuation Shrinkage on Sharp Discontinuities (`M12_HybridRarePocket_F06` — Honest Negative!):** Even in `v2`, `M12` is the ONLY 1 of 12 clean models that does not reach an exact `0.00` fixed point (`h1 = 0.054 → h8 = 0.144`, `inv = 1.124`): tiny finite-sample circle boundary jitter attenuates the sharp step discontinuity slightly on every hop. Boundary-aware writing (`W2_Bound`) cuts 8-hop drift (`0.170 → 0.144`) but does not eliminate it completely without passing exact structural pocket coordinates.
2. **Low-SNR Small-Species Collapse in Noisy SIR (`M06_BipartiteSIR` at `σ = 0.01` — Honest Negative!):** Because infected fraction $I(t)$ peaks near `~0.10–0.25`, additive noise `σ = 0.01` is ~10% of peak signal and Savitzky–Golay differentiation yields `h1 = 0.358 → h8 = 0.361` (collapsing to a simpler RG attractor on Hop 1).
3. **Sub-Noise Hodge Curl Contraction (`Exp. 2A` at `σ = 0.08`):** Sub-noise curl (`γ ≤ 0.35`) RG-contracts to pure potential (`80%` of seeds; `20%` occasional 8-hop noise exceedance), while supra-noise curl (`γ = 1.20`) survives `100%` across all 8 hops.

### Class IV — Genuine Mathematically Irreversible Losses (NOT Bugs!)
1. **Wolfram Microscopic Rewrite History (`M11_WolframHypergraphRule`):** Compressing a discrete local rewrite graph to its macroscopic growth law (`|E_t| ~ 3 * 3^t`, `avg_deg = 3.951`) preserves the continuum law to `0.0000`, while **irreversibly destroying microscopic vertex-creation ordering** (`micro_history_hash` loss `= 1.0`, proved impossible to invert in Lean Theorem 9).
2. **Chaotic Trajectory Point-Identity vs. Governing Law (`M09_LorenzChaos` at `σ = 0.015`):** Over 8 noisy hops, the governing ODE RHS drifts mildly (`0.281`), whereas 12-second (~11 Lyapunov times) trajectory point-identity diverges severely (`traj_rmse = 0.839`) — proving that chaotic point trajectories are lost even when the governing graph hyperedge law remains qualitatively intact.
