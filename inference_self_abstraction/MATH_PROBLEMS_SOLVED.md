# Solved Theory: Optimal Ping-Pong Stopping & The Fluid-vs-Crystal Routing Law

**Branch:** `inference-time-self-abstraction` (`self-abstracting-networks`)  
**Formal Verification:** 18 additional pure **Lean 4.37.1** theorems (**42 total** with `InferenceSelfAbstraction.lean`), zero external dependencies, zero `sorry`, zero warnings, standard axioms only: [`proofs/PingPongAndFluidCrystal.lean`](proofs/PingPongAndFluidCrystal.lean).  
**Numerical & Empirical Verification:** [`verify_fluid_crystal_phase.py`](verify_fluid_crystal_phase.py) → [`results/fluid_crystal_phase_verification.json`](results/fluid_crystal_phase_verification.json) & [`figures/fluid_crystal_and_pingpong_theory.png`](figures/fluid_crystal_and_pingpong_theory.png).

> **Scope & honesty notice:** All underlying primitives—Kraft prefix codes, anytime union/Bonferroni allocation, Bayesian marginal likelihood / Gaussian log-determinant stochastic complexity (Rissanen 1996; Barron, Rissanen & Yu 1998; Grünwald 2007), and Watanabe's Singular Learning Theory (RLCT)—are established prior art. Below we separate **what is cleanly solved and machine-checked** (Sections 1–2) from **the two genuinely hard open sub-problems we did NOT solve in closed form** (Section 3, with explicit guidance for future work).

---

## 1. Problem 1 — Optimal Ping-Pong Stopping & Switching Theorem

### Setup
On a fixed dataset $D = (D_{\text{tr}}, D_{\text{val}})$ with irreducible replicate noise floor $R_{\text{noise}} = \frac{n_{\text{val}}}{2}\log_2(2\pi e \sigma^2)$ (in bits), ping-pong alternates between the structured crystal $G_t$ and the flexible continuous fluid scout $f_{\text{AI}}$ (extracting $\Delta_{\text{AI-win}}$, FQW directions, or direct signed `Autoseed` residuals, followed by downward MDL contraction).

### Exact Solution A — Anytime Selection-Bit Surcharge (Exact Identity Between Gaussian FWER & Kraft Code Length)
Suppose round $t \in \{1, 2, \dots\}$ tests $M_t$ candidate edits against the **same** validation split $D_{\text{val}}$. Assign each round the universal telescoping Kraft weight
$$w_t = \frac{1}{t(t+1)}, \qquad \sum_{t=1}^{T} w_t = \frac{T}{T+1} < 1 \quad \forall T \ge 1$$
(proved exactly in Lean 4: `telescoping_kraft_sum_strict_lt_one`, `pingpong_kraft_fwer_bound`).

Under a 1-DOF orthonormal Gaussian null residual ($Z \sim \mathcal{N}(0,1)$), the held-out NLL bit gain is $G_{\text{bits}} = \frac{Z^2}{2\ln 2}$, and Mill's/Chernoff's Gaussian tail bound gives:
$$\Pr\big(G_{\text{bits}} \ge s_t\big) = \Pr\!\big(|Z| \ge \sqrt{2 s_t \ln 2}\big) \le 2 e^{-s_t \ln 2} = 2 \cdot 2^{-s_t}.$$
Setting $2 \cdot 2^{-s_t} \le \frac{\alpha w_t}{M_t}$ yields the **exact zero-constant-gap selection-bit surcharge**:
$$\boxed{s_t = \log_2\!\left(\frac{2 M_t}{\alpha\, w_t}\right) = \log_2(2 M_t) + \log_2\!\left(\frac{1}{\alpha}\right) + \log_2\big(t(t+1)\big) \text{ bits}}$$
Summing over all $M_t$ candidates and all rounds $t \ge 1$ guarantees anytime false-acceptance FWER $\le \alpha \sum_{t=1}^\infty w_t = \alpha$ across an **unbounded** ping-pong trajectory!

### Exact Solution B — Four-Way Stopping & Switching Controller
Let $E_t = R(G_t) - R_{\text{noise}} \ge 0$ be excess risk above the replicate noise floor, $\Gamma_t^{\text{same}} = \Delta_{\text{ping}}(t) - \Delta L_t - s_t$ be the best guarded same-$D$ net bit gain, $c_{\text{comp}}$ be one round's compute cost (in bit-equivalents), and $\Gamma_t^{\text{innov}} = \text{EIG}(X_{\text{new}} \mid D) - c_{\text{exp}}$ be the best active innovation (Visionary Taboo-PMI / Wide Batch EIG) net gain.

The optimal controller partitions every state into **four mutually exclusive, exhaustive regimes** (`pingpong_four_way_controller_partition`):

1. **`CERTIFIED_DONE`:** $E_t \le \delta_{\text{tol}}$ $\implies$ halt & consolidate (`noise_floor_blocks_further_reduction`).
2. **`CONTINUE_PINGPONG`:** $E_t > \delta_{\text{tol}}$ and $\Gamma_t^{\text{same}} > c_{\text{comp}}$ $\implies$ accept the best guarded edit, contract bloat, and continue ping-ponging (capped at $\le \frac{J(G_0) - R_{\text{noise}}}{s_0 + 1}$ rounds by `pingpong_guarded_round_cap`).
3. **`EXIT_TO_INNOVATE`:** $E_t > \delta_{\text{tol}}$, $\Gamma_t^{\text{same}} \le c_{\text{comp}}$, and $\text{EIG} > c_{\text{exp}}$ $\implies$ same-$D$ is exhausted; immediately exit ping-pong and run active Taboo-PMI / Wide Batch EIG (`pingpong_exhaustion_exit_to_innovate`).
4. **`ARCHIVE_DORMANT`:** $E_t > \delta_{\text{tol}}$, $\Gamma_t^{\text{same}} \le c_{\text{comp}}$, and $\text{EIG} \le c_{\text{exp}}$ $\implies$ surrender within current budget and log unresolved residuals to the dormant ick ledger.

Furthermore, `pingpong_beats_pure_crystal_and_fluid_iff`, `pingpong_loses_when_unmasked`, and `pingpong_loses_when_purely_dense` prove that Ping-Pong strictly beats both pure strategies **iff** mutual un-masking beats the selection + compute tax—and strictly loses to 1-shot Crystal on unmasked data or to Pure Fluid on dense unstructured shifts.

---

## 2. Problem 2 — Exact Fluid-vs-Crystal Routing Law (Closed-Form MDL Phase Diagram)

### Setup
Consider a test episode of $m$ observations in ambient feature dimension $d$, noise variance $\sigma^2$, and an $s$-sparse shift $\Delta\theta \in \mathbb{R}^d$ ($1 \le s \le d$) with isotropic per-sample shift energy $\mu^2 = \frac{1}{m}\mathbb{E}[\|X\Delta\theta\|_2^2]$. Define the single dimensionless **total episode Signal-to-Noise Energy**:
$$S \;:=\; \frac{m \mu^2}{\sigma^2}.$$

### Exact Cumulative Excess MDL of the Three Routing Modes (Isotropic Gaussian / Laplace Regime)
Measuring excess bits above the irreducible noise floor $\frac{m}{2}\log_2(2\pi e \sigma^2)$:

1. **Static (Stay Frozen):**
   $$C_{\text{static}}(S) = \frac{S}{2\ln 2}$$
2. **Sparse Crystal (Crystallize an $s$-subset of unknown size $s \in \{1,\dots,d\}$):** switch bit $b_{\text{sw}}$ + sparsity-count code $\log_2 d$ + exact combinatorial support index $\log_2\binom{d}{s}$ + $s$-dim Gaussian log-det stochastic complexity:
   $$C_{\text{crys}}(S;\, s, d) = b_{\text{sw}} + \log_2 d + \log_2\binom{d}{s} + \frac{s}{2}\log_2\!\left(1 + \frac{S}{s}\right)$$
3. **Dense Fluid (Unlock isotropic continuous shrinkage / TTT adapter via $b_{\text{sw}}$-bit switch, zero coordinate/subset index bits):**
   $$C_{\text{fluid}}(S;\, d) = b_{\text{sw}} + \frac{d}{2}\log_2\!\left(1 + \frac{S}{d}\right)$$

### The Exact Phase-Transition Theorem
Define the **continuous log-det volume saving of sparsity**:
$$\Delta_{\text{vol}}(S;\, s, d) \;:=\; \frac{d}{2}\log_2\!\left(1 + \frac{S}{d}\right) - \frac{s}{2}\log_2\!\left(1 + \frac{S}{s}\right).$$

**Theorem (Fluid-vs-Crystal Phase Transition):**
1. **Strict Monotonicity ($1 \le s < d$):**
   $$\frac{\partial}{\partial S}\,\Delta_{\text{vol}}(S;\, s, d) = \frac{S\,(d - s)}{2\ln 2\cdot(d + S)(s + S)} > 0 \quad \forall S > 0,$$
   with $\Delta_{\text{vol}}(0) = 0$ and $\lim_{S\to\infty}\Delta_{\text{vol}}(S) = +\infty$.
2. **Unique Critical Phase Boundary $S^*(s, d)$:** For every $1 \le s < d$, the discrete subset header $\Delta_{\text{idx}}(s, d) := \log_2 d + \log_2\binom{d}{s} > 0$ is strictly positive, so there exists a **unique finite critical episode SNR $S^*(s, d) > 0$** solving
   $$\boxed{\frac{d}{2}\log_2\!\left(1 + \frac{S^*}{d}\right) - \frac{s}{2}\log_2\!\left(1 + \frac{S^*}{s}\right) = \log_2 d + \log_2\binom{d}{s}}$$
   such that:
   - **$S < S^*(s, d) \implies$ FLUID STRICTLY BEATS CRYSTAL** (short episodes, low SNR, dense shifts),
   - **$S > S^*(s, d) \implies$ CRYSTAL STRICTLY BEATS FLUID** (high SNR, sparse shifts, long episodes).
   *(Exact cleared-denominator `Nat` existence & strictness proofs machine-checked in Lean 4: `pow_sum_quadratic_lower_bound`, `crystal_logdet_beats_fluid_power_witness`, `fluid_beats_crystal_at_low_snr`, `crystal_strictly_beats_fluid_at_high_snr`.)*
3. **Dense-Limit Dominance ($s = d$):** $\Delta_{\text{vol}}(S;\, d, d) \equiv 0$ identically for all $S \ge 0$, while Crystal still pays $\log_2 d > 0$ extra header bits (`fluid_dominates_crystal_when_fully_dense`), so **Fluid strictly beats Crystal across all $S \ge 0$ when $s = d$**!
4. **Static-vs-Fluid Wake Boundary:** Fluid beats Static iff $\frac{S}{2\ln 2} - \frac{d}{2}\log_2(1 + S/d) > b_{\text{sw}}$, which for small $S/d$ scales as $S > 2\sqrt{d\cdot b_{\text{sw}}\ln 2}$ — growing only as $\sqrt{d}$ (not $d$), explaining why Fluid wakes cleanly on polygenic / dense low-SNR episodes where every individual coordinate is far below the Bonferroni wall $2\ln d$!
5. **1-Bit Hybrid Dominance:** A 1-bit MDL router paying $+1$ bit to select $\arg\min\{\text{Static}, \text{Fluid}, \text{Crystal}\}$ strictly beats both pure modes across mixed regimes (`hybrid_router_dominates_both_pure_modes`).

### Why This Single Equation Explains All Four Earlier Benchmarks
- **Track 1C (`d = 78`–`924`, `s = 2`, `S ≈ 5,000`):** $S \gg S^* \implies$ **Crystal crushes Fluid** (`0.875` vs `0.519`).
- **Real `GRB2-SH3` (`m = 62,189`, `s = 4` Boltzmann + sparse pairs, `S ~ 10^6`):** $S \gg S^* \implies$ **Crystal crushes Fluid** (`0.855` vs `0.714`).
- **Real `Domainome PF00096` (`d = 22`, dense `s ≈ 15`, `S ≈ 80`):** $S < S^* \implies$ **Fluid beats pure sparse Crystal** (`0.445–0.449` vs `0.376`).
- **Real Mozart/Haydn Quartets (`d = 9`, `m ≈ 50` bars, `S ≈ 20`):** $S < S^* \implies$ **1-bit gated Fluid (`ITSA_Hybrid`) beats pure sparse Crystal** (`2.756b` vs `2.775b`, `+0.000b` null penalty).

---

## 3. What Remains Genuinely Unsolved (Left to Later with Explicit Guidance)

We did **not** solve the following two deeper generalizations in closed form (logged formally as Walls 5 & 6 in [`OPEN_WALLS.md`](OPEN_WALLS.md)):

1. **Correlated Trajectory-Dependent Adaptive Bounds (beyond Kraft/Union-Bound in Problem 1):**
   - *Where we stopped:* The telescoping Kraft surcharge $s_t = \log_2(2 M_t / (\alpha w_t))$ is exact and valid under arbitrary adaptivity, but conservative when proposals across rounds are highly correlated (e.g., overlapping motifs or nested splits).
   - *Guidance / likely unlock:* Replace the union bound over $M_t$ with a **Gaussian-width / Dudley entropy integral** or **stability/mutual-information bound** $I(G_T; D_{\text{val}})$ (Russo & Zou 2016; Thresholdout / differential privacy) that tightens effective candidate count $M_{\text{eff}} \ll M_t$ while preserving non-asymptotic FWER.
2. **Non-Isotropic & Singular (Watanabe RLCT) Fluid-vs-Crystal Crossover (beyond isotropic Gaussian in Problem 2):**
   - *Where we stopped:* Our exact closed-form phase boundary assumes an isotropic, non-singular Fisher matrix ($X^\top X \approx m I_d$) so stochastic complexity is $\frac{s}{2}\log_2(1 + S/s)$.
   - *Guidance / likely unlock:* For correlated covariates (spectrum $\{\lambda_j\}$), replace $\frac{d}{2}\log_2(1+S/d)$ by $\frac{1}{2}\sum_{j=1}^d \log_2(1 + \tau^2 \lambda_j / \sigma^2)$ (effective dimension $d_{\text{eff}}(\tau)$). For **singular nonlinear models** (neural networks, multi-state Boltzmann mixtures, low-rank $UV^\top$), the $\frac{s}{2}\log_2 m$ term must be replaced by **Watanabe's Real Log Canonical Threshold $\lambda_{\text{RLCT}} \log_2 m - (m_{\text{mult}}-1)\log_2\log_2 m$**, which requires algebraic-geometric resolution of singularities or WBIC/sMCMC estimation.
