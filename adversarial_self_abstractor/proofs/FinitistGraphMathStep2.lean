/-
  FinitistGraphMathStep2.lean
  ==============================================================================
  Step-2 Machine-Verified Lean 4.16.0 Proof Suite for the
  **Finitist Graph <-> Math Equivalence Hypothesis** (10 theorems, 0 sorry, 0 custom axioms!):

    Part I — Compositional Multi-Stage Nonlinear Error Scaling (Exact 3-Regime Trichotomy!)
      Thm 1: `unitary_pipeline_linear_scaling` — Lipschitz `K = 1` (symplectic/unitary): `e_L ≤ L * ε_r`.
      Thm 2: `contractive_pipeline_uniform_bound` — Lipschitz `K < D` (contractive):
             `(D - K) * e_L ≤ D * ε_r` for ALL system sizes `L ≥ 0` (uniform bound independent of `L`!).
      Thm 3: `expanding_pipeline_geometric_envelope` — Lipschitz `M ≥ 2` (chaotic/expanding):
             `(M - 1) * e_L ≤ (M^L - 1) * ε_r` (exact finite geometric blow-up envelope!).

    Part II — Validated Finite Interval Analysis & Finite Tarski Fixed-Point Theorem
      Thm 4: `interval_monotone_preserves_inclusion` — inclusion-monotone finite graph operators preserve nesting.
      Thm 5: `finite_tarski_interval_fixed_point` — any nesting refinement `F(I) ⊆ I` on a finite interval
             of width `W_0` MUST hit an exact fixed point `F(I*) = I*` within `≤ W_0` steps!

    Part III — Discrete Exterior Calculus (`d₁ ∘ d₀ = 0`) & Surface-Code Edge-Glitch Decoding
      Thm 6: `discrete_curl_of_gradient_zero` — exact finite-integer gauge invariance `d₁(d₀(φ)) = 0`.
      Thm 7: `single_edge_glitch_dipole` — any impulsive edge outlier `g` on a shared edge creates an
             exact opposite-sign dipole `(+g, -g)` whose sum across the two adjacent faces is `0`.
      Thm 8: `surface_code_dipole_cancels_glitch` — adjacent-face sum cancels arbitrary edge outlier `g`
             identically to `0`, preserving the true underlying monopole curl sum `c_L + c_R`!

    Part IV — Exact Finite-Integer Symplectic Rotation (Zero `π`, Zero Energy Drift!)
      Thm 9: `symplectic_hex_energy_conserved` — the 2-node finite integer map `(q, p) ↦ (q + p, -q)`
             strictly conserves the discrete quadratic energy `E(q, p) = q^2 + q*p + p^2`!
      Thm 10: `symplectic_hex_exact_period6` — exact finite period-6 closure `S^6(q, p) = (q, p)`
              with ZERO `π`, ZERO `sin/cos`, and ZERO Euler energy blow-up!

  Compile check: `/home/agy/.elan/bin/lean -DwarningAsError=true FinitistGraphMathStep2.lean`
-/

namespace FinitistGraphMathStep2

-- ==============================================================================
-- PART I: COMPOSITIONAL NONLINEAR PIPELINE ERROR SCALING (3-REGIME TRICHOTOMY)
-- ==============================================================================

/-- Theorem 1 (Symplectic / Non-Expansive Regime, `K = 1`):
    If a multi-stage pipeline satisfies `e(t + 1) ≤ e(t) + er` with `e(0) = 0`,
    then after `L` stages, `e(L) ≤ L * er` (linear scaling, zero exponential blow-up!). -/
theorem unitary_pipeline_linear_scaling (e : Nat → Nat) (er : Nat)
    (h0 : e 0 = 0)
    (hstep : ∀ t, e (t + 1) ≤ e t + er) :
    ∀ L : Nat, e L ≤ L * er := by
  intro L
  induction L with
  | zero => simp [h0]
  | succ k ih =>
    have hs := hstep k
    have hmul : (k + 1) * er = k * er + er := Nat.succ_mul k er
    omega

/-- Theorem 2 (Contractive Regime, `K < D` — System-Size-Independent Uniform Bound!):
    If every nonlinear stage contracts error with ratio `K / D < 1` (`D * e(t+1) ≤ K * e(t) + D * er`),
    then for ALL system sizes `L ≥ 0`, `(D - K) * e(L) ≤ D * er`!
    Error NEVER grows with system size `L`! -/
theorem contractive_pipeline_uniform_bound (K D er : Nat) (hKD : K < D)
    (e : Nat → Nat) (h0 : e 0 = 0)
    (hstep : ∀ t, D * e (t + 1) ≤ K * e t + D * er) :
    ∀ L : Nat, (D - K) * e L ≤ D * er := by
  intro L
  induction L with
  | zero =>
    rw [h0, Nat.mul_zero]
    exact Nat.zero_le _
  | succ k ih =>
    have hDpos : 0 < D := Nat.lt_of_le_of_lt (Nat.zero_le K) hKD
    have hs := hstep k
    -- Multiply `D * e(k+1) ≤ K * e(k) + D * er` by `(D - K)`:
    have h1 : (D - K) * (D * e (k + 1)) ≤ (D - K) * (K * e k + D * er) :=
      Nat.mul_le_mul_left (D - K) hs
    -- Simplify RHS: `(D - K) * (K * e k) + (D - K) * (D * er) ≤ K * (D * er) + (D - K) * (D * er) = D * (D * er)`
    have h2 : (D - K) * (K * e k) = K * ((D - K) * e k) := by
      rw [← Nat.mul_assoc, Nat.mul_comm (D - K) K, Nat.mul_assoc]
    have h3 : K * ((D - K) * e k) ≤ K * (D * er) := Nat.mul_le_mul_left K ih
    have h4 : K * (D * er) + (D - K) * (D * er) = D * (D * er) := by
      rw [← Nat.add_mul, Nat.add_sub_of_le (Nat.le_of_lt hKD)]
    have h5 : (D - K) * (D * e (k + 1)) = D * ((D - K) * e (k + 1)) := by
      rw [← Nat.mul_assoc, Nat.mul_comm (D - K) D, Nat.mul_assoc]
    have h6 : D * ((D - K) * e (k + 1)) ≤ D * (D * er) := by
      rw [← h5]
      calc (D - K) * (D * e (k + 1))
          ≤ (D - K) * (K * e k + D * er) := h1
        _ = (D - K) * (K * e k) + (D - K) * (D * er) := Nat.mul_add _ _ _
        _ = K * ((D - K) * e k) + (D - K) * (D * er) := by rw [h2]
        _ ≤ K * (D * er) + (D - K) * (D * er) := Nat.add_le_add_right h3 _
        _ = D * (D * er) := h4
    exact Nat.le_of_mul_le_mul_left h6 hDpos

/-- Theorem 3 (Expanding / Chaotic Regime, `M ≥ 2` — Exact Finite Geometric Blow-Up Envelope):
    If `e(t+1) ≤ M * e(t) + er` with `e(0) = 0`, then `(M - 1) * e(L) ≤ (M^L - 1) * er`. -/
theorem expanding_pipeline_geometric_envelope (M er : Nat) (hM : M ≥ 2)
    (e : Nat → Nat) (h0 : e 0 = 0)
    (hstep : ∀ t, e (t + 1) ≤ M * e t + er) :
    ∀ L : Nat, (M - 1) * e L ≤ (M ^ L - 1) * er := by
  intro L
  induction L with
  | zero =>
    rw [h0, Nat.mul_zero]
    exact Nat.zero_le _
  | succ k ih =>
    have hs := hstep k
    have hpow_ge : 1 ≤ M ^ k := Nat.pos_pow_of_pos k (by omega)
    have h1 : (M - 1) * e (k + 1) ≤ (M - 1) * (M * e k + er) :=
      Nat.mul_le_mul_left (M - 1) hs
    have h2 : (M - 1) * (M * e k) = M * ((M - 1) * e k) := by
      rw [← Nat.mul_assoc, Nat.mul_comm (M - 1) M, Nat.mul_assoc]
    have h3 : M * ((M - 1) * e k) ≤ M * ((M ^ k - 1) * er) :=
      Nat.mul_le_mul_left M ih
    have h4 : M * (M ^ k - 1) + (M - 1) = M ^ (k + 1) - 1 := by
      rw [Nat.pow_succ, Nat.mul_comm (M ^ k) M]
      rw [Nat.mul_sub_left_distrib, Nat.mul_one]
      have hge : M ≤ M * M ^ k := by
        calc M = M * 1 := (Nat.mul_one M).symm
          _ ≤ M * M ^ k := Nat.mul_le_mul_left M hpow_ge
      omega
    calc (M - 1) * e (k + 1)
        ≤ (M - 1) * (M * e k + er) := h1
      _ = (M - 1) * (M * e k) + (M - 1) * er := Nat.mul_add _ _ _
      _ = M * ((M - 1) * e k) + (M - 1) * er := by rw [h2]
      _ ≤ M * ((M ^ k - 1) * er) + (M - 1) * er := Nat.add_le_add_right h3 _
      _ = (M * (M ^ k - 1)) * er + (M - 1) * er := by rw [← Nat.mul_assoc]
      _ = (M * (M ^ k - 1) + (M - 1)) * er := (Nat.add_mul _ _ _).symm
      _ = (M ^ (k + 1) - 1) * er := by rw [h4]

-- ==============================================================================
-- PART II: VALIDATED FINITE INTERVAL ANALYSIS & FINITE TARSKI FIXED POINT
-- ==============================================================================

structure FinInterval where
  lo : Int
  hi : Int
  valid : lo ≤ hi

def FinInterval.width (I : FinInterval) : Nat :=
  (I.hi - I.lo).toNat

def FinInterval.sub (I J : FinInterval) : Prop :=
  J.lo ≤ I.lo ∧ I.hi ≤ J.hi

theorem FinInterval.width_le_of_sub {I J : FinInterval} (h : I.sub J) :
    I.width ≤ J.width := by
  unfold FinInterval.width
  have h1 := I.valid
  have h2 := J.valid
  have hlo := h.1
  have hhi := h.2
  omega

theorem FinInterval.eq_of_sub_and_width_eq {I J : FinInterval}
    (h : I.sub J) (hw : I.width = J.width) : I = J := by
  cases I with | mk lo1 hi1 v1 =>
  cases J with | mk lo2 hi2 v2 =>
  simp only [FinInterval.sub, FinInterval.width] at h hw
  have hlo : lo1 = lo2 := by omega
  have hhi : hi1 = hi2 := by omega
  subst hlo
  subst hhi
  rfl

def iterInt (F : FinInterval → FinInterval) : Nat → FinInterval → FinInterval
  | 0, I => I
  | k + 1, I => F (iterInt F k I)

/-- Theorem 4 (Monotone Interval Preservation): Any inclusion-monotone finite operator `F`
    preserves nesting across arbitrary iteration counts. -/
theorem interval_monotone_preserves_inclusion (F : FinInterval → FinInterval)
    (hmono : ∀ A B, A.sub B → (F A).sub (F B))
    (I J : FinInterval) (hIJ : I.sub J) :
    ∀ k : Nat, (iterInt F k I).sub (iterInt F k J) := by
  intro k
  induction k with
  | zero => exact hIJ
  | succ n ih => exact hmono _ _ ih

/-- Theorem 5 (Finite Tarski Fixed-Point Theorem — Zero Infinite Self-Recursion!):
    If `F` is nesting (`F(I) ⊆ I` for all `I`), then starting from ANY finite interval `I_0`
    of width `W_0`, iterating `F` MUST hit an exact fixed point `F(I*) = I*` in `≤ W_0` steps! -/
theorem finite_tarski_interval_fixed_point (F : FinInterval → FinInterval)
    (hnest : ∀ I, (F I).sub I) :
    ∀ (W : Nat) (I0 : FinInterval), I0.width ≤ W →
      ∃ k ≤ W, F (iterInt F k I0) = iterInt F k I0 := by
  intro W
  induction W with
  | zero =>
    intro I0 hw
    have hsub := hnest I0
    have hle := FinInterval.width_le_of_sub hsub
    have heq_w : (F I0).width = I0.width := by omega
    exact ⟨0, Nat.le_refl 0, FinInterval.eq_of_sub_and_width_eq hsub heq_w⟩
  | succ m ih =>
    intro I0 hw
    have hsub := hnest I0
    have hle := FinInterval.width_le_of_sub hsub
    by_cases hsame : (F I0).width = I0.width
    · exact ⟨0, Nat.zero_le _, FinInterval.eq_of_sub_and_width_eq hsub hsame⟩
    · have hstrict : (F I0).width ≤ m := by omega
      obtain ⟨k, hkm, hfp⟩ := ih (F I0) hstrict
      -- Note `iterInt F k (F I0) = iterInt F (k + 1) I0`
      have hshift : ∀ t J, iterInt F t (F J) = iterInt F (t + 1) J := by
        intro t J
        induction t with
        | zero => rfl
        | succ r ihr =>
          change F (iterInt F r (F J)) = F (iterInt F (r + 1) J)
          rw [ihr]
      rw [hshift k I0] at hfp
      exact ⟨k + 1, Nat.succ_le_succ hkm, hfp⟩

-- ==============================================================================
-- PART III: DISCRETE EXTERIOR CALCULUS (`d₁ ∘ d₀ = 0`) & SURFACE-CODE DECODING
-- ==============================================================================

/-- Oriented 4-cycle plaquette curl `d₁(ω)` on bottom, right, top, left edges. -/
def plaquetteCurl (eBot eRight eTop eLeft : Int) : Int :=
  eBot + eRight - eTop - eLeft

/-- Theorem 6 (Exact Discrete Poincaré / Hodge Identity `d₁ ∘ d₀ = 0`):
    For ANY node potential `(φ00, φ10, φ11, φ01)` on a 4-cycle, the discrete curl of its
    discrete gradient vanishes identically (`0`) in exact finite integers! -/
theorem discrete_curl_of_gradient_zero (φ00 φ10 φ11 φ01 : Int) :
    plaquetteCurl (φ10 - φ00) (φ11 - φ10) (φ11 - φ01) (φ01 - φ00) = 0 := by
  unfold plaquetteCurl
  omega

/-- Theorem 7 (Single-Edge Glitch Dipole Theorem — Solves `v4` Open Wall #3!):
    Two adjacent plaquettes `F_L`, `F_R` share an interior vertical edge `eMid` (right edge of `F_L`,
    left edge of `F_R`). Adding ANY impulsive outlier `g` to `eMid` induces an exact opposite-sign
    dipole `(+g, -g)` on `(F_L, F_R)` whose net divergence is `0`! -/
theorem single_edge_glitch_dipole
    (bL tL lL bR rR tR eMid g : Int) :
    plaquetteCurl bL (eMid + g) tL lL - plaquetteCurl bL eMid tL lL = g ∧
    plaquetteCurl bR rR tR (eMid + g) - plaquetteCurl bR rR tR eMid = -g := by
  unfold plaquetteCurl
  omega

/-- Theorem 8 (Surface-Code Dipole Cancellation):
    Summing the two adjacent plaquettes cancels ANY impulsive shared-edge outlier `g`
    identically to `0`, preserving the exact underlying harmonic monopole curl sum! -/
theorem surface_code_dipole_cancels_glitch
    (bL tL lL bR rR tR eMid g : Int) :
    plaquetteCurl bL (eMid + g) tL lL + plaquetteCurl bR rR tR (eMid + g) =
    plaquetteCurl bL eMid tL lL + plaquetteCurl bR rR tR eMid := by
  unfold plaquetteCurl
  omega

-- ==============================================================================
-- PART IV: EXACT FINITE-INTEGER SYMPLECTIC ROTATION (ZERO `π`, ZERO ENERGY DRIFT)
-- ==============================================================================

/-- Exact 2-node finite integer symplectic rotation (hexagonal lattice shear, zero `π`, zero `sin/cos`!). -/
def sympHex (qp : Int × Int) : Int × Int :=
  (qp.1 + qp.2, -qp.1)

def sympEnergy (qp : Int × Int) : Int :=
  qp.1 * qp.1 + qp.1 * qp.2 + qp.2 * qp.2

/-- Theorem 9 (Exact Finite Quadratic Energy Conservation — Zero Euler Drift!):
    `E(S(q, p)) = E(q, p)` identically for ALL `(q, p) ∈ ℤ × ℤ`! -/
theorem symplectic_hex_energy_conserved (q p : Int) :
    sympEnergy (sympHex (q, p)) = sympEnergy (q, p) := by
  unfold sympEnergy sympHex
  dsimp only
  have h1 : (q + p) * (q + p) = q * q + 2 * (q * p) + p * p := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have hc : p * q = q * p := Int.mul_comm p q
    omega
  have h2 : (q + p) * (-q) = -(q * q) - q * p := by
    rw [Int.add_mul, Int.mul_neg, Int.mul_neg]
    have hc : p * q = q * p := Int.mul_comm p q
    omega
  have h3 : (-q) * (-q) = q * q := Int.neg_mul_neg q q
  omega

def iterPair (f : Int × Int → Int × Int) : Nat → Int × Int → Int × Int
  | 0, x => x
  | k + 1, x => f (iterPair f k x)

/-- Theorem 10 (Exact Finite Period-6 Closure — Rotational Periodicity With Zero `π`!):
    `S^6(q, p) = (q, p)` identically for ALL `(q, p) ∈ ℤ × ℤ`! -/
theorem symplectic_hex_exact_period6 (q p : Int) :
    iterPair sympHex 6 (q, p) = (q, p) := by
  simp only [iterPair, sympHex]
  apply Prod.ext <;> omega

end FinitistGraphMathStep2

#print axioms FinitistGraphMathStep2.unitary_pipeline_linear_scaling
#print axioms FinitistGraphMathStep2.contractive_pipeline_uniform_bound
#print axioms FinitistGraphMathStep2.expanding_pipeline_geometric_envelope
#print axioms FinitistGraphMathStep2.interval_monotone_preserves_inclusion
#print axioms FinitistGraphMathStep2.finite_tarski_interval_fixed_point
#print axioms FinitistGraphMathStep2.discrete_curl_of_gradient_zero
#print axioms FinitistGraphMathStep2.single_edge_glitch_dipole
#print axioms FinitistGraphMathStep2.surface_code_dipole_cancels_glitch
#print axioms FinitistGraphMathStep2.symplectic_hex_energy_conserved
#print axioms FinitistGraphMathStep2.symplectic_hex_exact_period6
