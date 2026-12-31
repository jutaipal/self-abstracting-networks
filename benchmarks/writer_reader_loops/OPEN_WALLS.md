# Taxonomy of Losses, Negative Results & Open Frontier Walls (`writer-reader-math-graph-loops`, v1–v3)

Every bug, loss mechanism, and negative finding discovered by iterating $T^k = (R \circ W)^k$ ($k = 1 \dots 8$) across **16 diverse models** (12 core + 4 unseen OOD `M13`–`M16`) × 5 fresh seeds `[7070, 18071, 22072, 31415, 27182]` is recorded honestly below.

---

## Four-Class Taxonomy of What Gets Lost in `Math ⇄ Graph` Loops

### Class I — Fixable Writer/Reader Bugs (Diagnosed via Loops & Fixed in v2/v3!)
1. **Forward-Euler Energy Drift (`M01`, `M04`, `M05`, `M06`, `M09`):** Naive Euler writing amplifies harmonic energy by $(1 + h^2)$ every step (Lean Thm 6), blowing up `v1` (`M01 > 999` energy err, `M04 = 22.9`, `M09 = 5.01`). Fixed by **4th-order Yoshida symplectic / RK4 integration** (`h8 = 0.0000–0.0007`).
2. **Adjoint Order Mismatch (Mid-Sprint Bug):** Pairing 2nd-order Störmer-Verlet with 4th-order central diff gave `0.0015/hop` phase drift (`h8 = 0.0118`); upgrading to 4th-order Yoshida cut it `60×` to `0.0002`.
3. **Missing Elementary Factor Primitives (`M02` Pendulum, `M03` Michaelis–Menten, `M13` Van der Pol, `M14` Hill):** Adding `sin`/`cos`, `mul_pow2`, vectorized BIC-profiled `mm_sat` / `hill_sat`, and **2-term opposing-pair seeding** (fixing greedy forward myopia on bistable Hill `M14`!) yielded `100%` clean fixed points (`0.0000–0.0012`).
4. **Collinear Basis Hallucination (`M09` Lorenz, `M06` SIR):** `sin(X)` on Lorenz `dY/dt` and `sin(I) ≈ I` on small-amplitude `[0, 0.25]` SIR species were eliminated by `min_rel_var_gain`, MDL complexity weights, and angular span gating (`ptp > 1.2`).
5. **Structural Feature Dropping (`M07` Curl, `M08` Cavity, `M12` Rare Pocket, `M16` Coupled $H_1$):** Fixed via Cycle-Witness Hodge, Kadane exact-radius Signed HSS subtraction, and F06+F47 carved pocket reading.

### Class II — Irrelevant Gauge / Syntactic Loss (Beneficial Wolfram Confluence!)
- Algebraic cancelling terms (`M10`: `27 → 14` size, `-48.1%`), additive potential shifts (`M07`/`M16`: `+7.5/+5.0 → 0.0`), and disconnected negative balls (`M08`/`M16`: `-57.1%` size) vanish on Hop 1, producing exact **`0.000000` Hop-1 twin confluence** and $T^k = T$ idempotence (Lean Thms 2 & 4–5).

### Class III — Finite-Resolution, Noise-Ball & SNR Walls (Pushed Back in v3, Honest Boundaries Mapped!)
1. **Wall 1 (`M12_HybridRarePocket_F06`) — Substantially Broken in v3, With Honest $\sqrt{\Delta r}$ & High-Noise Boundaries:**
   - Clean `v2 → v3`: Hop-1 error `0.054 → 2.1e-15`, Hop-8 `q99` tail error **`1.124 → 1.6e-13`**, Hop-8 $L_2$ error **`0.1442 → 0.0408` (`3.5×` lower)**, FP rate **`0% → 60%`**.
   - **Honest residual mechanism:** On `2/5` clean seeds, a single boundary probe flips across the `±0.004` straddling ring, illustrating the fundamental $L_2 \propto \sqrt{\Delta r}$ scaling of step discontinuities even when `q99 = 1.6e-13`. Under output noise, `v3` stays `~3×` below `v2` through `σ = 0.35` (`0.056` vs `0.144`), then both hit the 4-MAD jump-detection cliff at `σ = 0.70` (`0.530`, `q99 = 4.90`).
2. **Wall 2 (Noisy Dynamical Reading) — Broken Across 5/6 Core Models by Blind Weak-Form v3, With Honest `M03` & High-SNR Walls:**
   - Blind 3rd-diff noise estimation achieves **`0.00053` MAE** (zero oracle `σ`). Weak-Form Galerkin IBP (Lean Thms 11–12) beats `v2` SavGol by **`52.2×` on `M01`**, **`29.4×` on `M09` Lorenz** (cutting 12s chaotic traj RMSE `0.839 → 0.090`!), **`17.0×` on `M05`**, **`14.1×` on `M02`**, and **`7.1×` on `M06` SIR at `σ = 0.01`** (`0.361 → 0.051`; `15.3×` at `σ = 0.005`: `0.423 → 0.028`).
   - **Honest Negative #1 — Noisy `M03_MichaelisMenten` (`σ = 0.01`):** `v3` gets `0.1247` vs `v2`'s `0.0879` (`0.7×`), even though trajectory RMSE is essentially identical (`0.0257` vs `0.0244`). Adding `hill_sat (n=2)` competition + 8-hop `K_m` grid drift moves `(V_max, K_m)` along the classic Michaelis–Menten hyperbola ridge (`EIV` state-smoothing reduces `0.1413 → 0.1247`, but does not eliminate ridge drift).
   - **Honest Negative #2 — High-Noise SIR SNR Wall (`σ ≥ 0.020`):** While `v2` collapses already at `σ = 0.005` (`0.423`), `v3` survives through `σ = 0.010` (`0.051`) and hits its own sharp SNR cliff at `σ = 0.020` (`0.407 ± 0.249`) → `σ = 0.060` (`1.195`) as noise exceeds 20–40% of peak `I`.
3. **Lossy-Idempotent Blind-Spot of Pure `T²` (Lean Thm 17 — Major Discovery!):**
   - Pure unsupervised `T²` idempotence ($\delta_{12} = d(M_1, M_2)$) returned `0.0000` on missing-basis bugs (`M02` `h8 = 1.64`, `M03` `h8 = 1.02`) because a subspace projection satisfies $P^2 = P$ even when $P \neq I$. Pairing `T²` with Hop-1 internal residual (`1 - R²`, curl residual, HSS cavity FP, F06 MAD tail) raised detection recall to **`45/45` (`100%`)**, post-repair FP recovery to **`41/45` (`91.1%`)**, with **`0/20` (`0.0%`)** false positives on clean canonical null controls.

### Class IV — Genuine Mathematically Irreversible & Topological Walls (NOT Bugs!)
1. **Wolfram Microscopic Rewrite History (`M11`):** Macro growth `3^t` is exact (`0.0000`), while discrete vertex-creation ordering is irreversibly destroyed (Lean Thm 9).
2. **Wolfram Non-Confluent Multiway Branching (`M15`):** Disjoint diamond rewrites satisfy causal invariance (`0.000` divergence, `1.0` unique isomorphism class across 12 random orders at depths 2–4; Lean Thm 14), whereas overlapping pair rewrites splinter into **`12.0/12` distinct non-isomorphic graphs** (`divergence = 1.000`, degree SD `0.251`), proving canonical continuum confluence requires causal invariance.
3. **Coupled HSS–Hodge $H_1$ Topological Obstruction (`M16`):** Destroying the subtracted HSS annulus cavity (`PosOnly_NoHSS`) destroys $H_1$ homology and invalidates harmonic circulation (`h8 = 0.959`, `h1_curl_err = 1.000`; Lean Thm 16), whereas `v3` preserves both (`h8 = 0.0176`, `h1_curl_err = 0.0000`, `100%` FP).
4. **Chaotic Trajectory Point-Identity vs. Governing Law (`M09` Lorenz):** Even with Weak-Form cutting noisy RHS error `29.4×` (`0.281 → 0.0095`), long-horizon chaotic trajectory RMSE (`0.090`) still exceeds governing-law error by `~10×` due to positive Lyapunov exponent $\lambda > 0$.
