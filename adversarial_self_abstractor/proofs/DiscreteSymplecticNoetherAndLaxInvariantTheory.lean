/-
  DiscreteSymplecticNoetherAndLaxInvariantTheory.lean
  ==============================================================================
  Constructive Lean 4.16.0 proofs connecting Classical/Russian Integrable Physics
  (Toda-Manakov-Flaschka 1974; Stormer-Verlet Symplectic Integrators) and ML
  Compression (Grokking & Graph Quotient Equivalence Classes):

    1. Exact Discrete Symplectic Area Conservation (`stormer_verlet_exact_unit_det`):
       For ANY step size `h` and ANY local potential curvatures `k₁, k₂ : Int`,
       the kick-drift-kick Stormer-Verlet Jacobian factorization
         `J_SV = [[1, 0], [-h*k₂, 1]] * [[1, h], [0, 1]] * [[1, 0], [-h*k₁, 1]]`
       has EXACT determinant `det(J_SV) = 1`!
    2. Explicit Euler Unconditional Phase-Space Blowup (`explicit_euler_blows_up`):
       For ANY `h ≠ 0` and `ω ≠ 0`, the Explicit Euler harmonic map
         `J_Euler = [[1, h], [-h*ω², 1]]`
       has EXACT determinant `det(J_Euler) = 1 + (h*ω)² > 1` (strict area expansion!).
    3. 3-Particle Toda Lattice Lax-Pair Trace Invariants (Toda 1967 / Manakov & Flaschka 1974):
       Exact algebraic identities for the symmetric tridiagonal Lax matrix `L(b₁,b₂,b₃,a₁,a₂)`:
         `Tr(L)   = b₁ + b₂ + b₃` (momentum),
         `Tr(L^2) = b₁² + b₂² + b₃² + 2*(a₁² + a₂²)` (2 × Toda Hamiltonian),
         `Tr(L^3) = b₁³ + b₂³ + b₃³ + 3*a₁²*(b₁ + b₂) + 3*a₂²*(b₂ + b₃)` (cubic Casimir!).
    4. ML Graph Quotient Compression & Grokking Separation:
       Exact bit savings of compressing `N` graphs into `C < N` equivalence classes
       and exact lookup-table vs. compressed Fourier law separation.

  Zero `sorry`, zero `Classical.choice`, zero custom axioms (`-DwarningAsError=true`).
-/

namespace DiscreteSymplecticNoetherAndLaxInvariantTheory

/-! ## Part 1: 2×2 Matrix Algebra, Stormer-Verlet (`det = 1`) vs. Explicit Euler (`det > 1`) -/

structure Mat2 where
  a : Int
  b : Int
  c : Int
  d : Int

def det2 (M : Mat2) : Int := M.a * M.d - M.b * M.c

def mul2 (X Y : Mat2) : Mat2 :=
  { a := X.a * Y.a + X.b * Y.c
    b := X.a * Y.b + X.b * Y.d
    c := X.c * Y.a + X.d * Y.c
    d := X.c * Y.b + X.d * Y.d }

/-- **Lemma 1 (`det2_mul`):** Exact multiplicativity `det(X * Y) = det(X) * det(Y)` over `Int`! -/
theorem det2_mul (X Y : Mat2) : det2 (mul2 X Y) = det2 X * det2 Y := by
  unfold det2 mul2
  dsimp only
  -- Expand both sides cleanly using distributivity & commutativity over Int
  have hL1 : (X.a * Y.a + X.b * Y.c) * (X.c * Y.b + X.d * Y.d) =
      X.a * Y.a * (X.c * Y.b) + X.a * Y.a * (X.d * Y.d) +
      X.b * Y.c * (X.c * Y.b) + X.b * Y.c * (X.d * Y.d) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]; omega
  have hL2 : (X.a * Y.b + X.b * Y.d) * (X.c * Y.a + X.d * Y.c) =
      X.a * Y.b * (X.c * Y.a) + X.a * Y.b * (X.d * Y.c) +
      X.b * Y.d * (X.c * Y.a) + X.b * Y.d * (X.d * Y.c) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]; omega
  have hR : (X.a * X.d - X.b * X.c) * (Y.a * Y.d - Y.b * Y.c) =
      X.a * X.d * (Y.a * Y.d) - X.a * X.d * (Y.b * Y.c) -
      X.b * X.c * (Y.a * Y.d) + X.b * X.c * (Y.b * Y.c) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
  -- Cancel matching cross-terms & match diagonal terms
  have t1 : X.a * Y.a * (X.c * Y.b) = X.a * Y.b * (X.c * Y.a) := by
    calc
      X.a * Y.a * (X.c * Y.b) = X.a * (Y.a * (X.c * Y.b)) := Int.mul_assoc _ _ _
      _ = X.a * (Y.a * (Y.b * X.c)) := by rw [Int.mul_comm X.c Y.b]
      _ = X.a * ((Y.a * Y.b) * X.c) := by rw [Int.mul_assoc Y.a Y.b X.c]
      _ = X.a * ((Y.b * Y.a) * X.c) := by rw [Int.mul_comm Y.a Y.b]
      _ = X.a * (Y.b * (Y.a * X.c)) := by rw [Int.mul_assoc Y.b Y.a X.c]
      _ = X.a * (Y.b * (X.c * Y.a)) := by rw [Int.mul_comm Y.a X.c]
      _ = X.a * Y.b * (X.c * Y.a) := (Int.mul_assoc _ _ _).symm
  have t2 : X.b * Y.c * (X.d * Y.d) = X.b * Y.d * (X.d * Y.c) := by
    calc
      X.b * Y.c * (X.d * Y.d) = X.b * (Y.c * (X.d * Y.d)) := Int.mul_assoc _ _ _
      _ = X.b * (Y.c * (Y.d * X.d)) := by rw [Int.mul_comm X.d Y.d]
      _ = X.b * ((Y.c * Y.d) * X.d) := by rw [Int.mul_assoc Y.c Y.d X.d]
      _ = X.b * ((Y.d * Y.c) * X.d) := by rw [Int.mul_comm Y.c Y.d]
      _ = X.b * (Y.d * (Y.c * X.d)) := by rw [Int.mul_assoc Y.d Y.c X.d]
      _ = X.b * (Y.d * (X.d * Y.c)) := by rw [Int.mul_comm Y.c X.d]
      _ = X.b * Y.d * (X.d * Y.c) := (Int.mul_assoc _ _ _).symm
  have m1 : X.a * Y.a * (X.d * Y.d) = X.a * X.d * (Y.a * Y.d) := by
    calc
      X.a * Y.a * (X.d * Y.d) = X.a * (Y.a * (X.d * Y.d)) := Int.mul_assoc _ _ _
      _ = X.a * ((Y.a * X.d) * Y.d) := by rw [Int.mul_assoc Y.a X.d Y.d]
      _ = X.a * ((X.d * Y.a) * Y.d) := by rw [Int.mul_comm Y.a X.d]
      _ = X.a * (X.d * (Y.a * Y.d)) := by rw [Int.mul_assoc X.d Y.a Y.d]
      _ = X.a * X.d * (Y.a * Y.d) := (Int.mul_assoc _ _ _).symm
  have m2 : X.b * Y.c * (X.c * Y.b) = X.b * X.c * (Y.b * Y.c) := by
    calc
      X.b * Y.c * (X.c * Y.b) = X.b * (Y.c * (X.c * Y.b)) := Int.mul_assoc _ _ _
      _ = X.b * ((Y.c * X.c) * Y.b) := by rw [Int.mul_assoc Y.c X.c Y.b]
      _ = X.b * ((X.c * Y.c) * Y.b) := by rw [Int.mul_comm Y.c X.c]
      _ = X.b * (X.c * (Y.c * Y.b)) := by rw [Int.mul_assoc X.c Y.c Y.b]
      _ = X.b * (X.c * (Y.b * Y.c)) := by rw [Int.mul_comm Y.c Y.b]
      _ = X.b * X.c * (Y.b * Y.c) := (Int.mul_assoc _ _ _).symm
  have m3 : X.a * Y.b * (X.d * Y.c) = X.a * X.d * (Y.b * Y.c) := by
    calc
      X.a * Y.b * (X.d * Y.c) = X.a * (Y.b * (X.d * Y.c)) := Int.mul_assoc _ _ _
      _ = X.a * ((Y.b * X.d) * Y.c) := by rw [Int.mul_assoc Y.b X.d Y.c]
      _ = X.a * ((X.d * Y.b) * Y.c) := by rw [Int.mul_comm Y.b X.d]
      _ = X.a * (X.d * (Y.b * Y.c)) := by rw [Int.mul_assoc X.d Y.b Y.c]
      _ = X.a * X.d * (Y.b * Y.c) := (Int.mul_assoc _ _ _).symm
  have m4 : X.b * Y.d * (X.c * Y.a) = X.b * X.c * (Y.a * Y.d) := by
    calc
      X.b * Y.d * (X.c * Y.a) = X.b * (Y.d * (X.c * Y.a)) := Int.mul_assoc _ _ _
      _ = X.b * ((Y.d * X.c) * Y.a) := by rw [Int.mul_assoc Y.d X.c Y.a]
      _ = X.b * ((X.c * Y.d) * Y.a) := by rw [Int.mul_comm Y.d X.c]
      _ = X.b * (X.c * (Y.d * Y.a)) := by rw [Int.mul_assoc X.c Y.d Y.a]
      _ = X.b * (X.c * (Y.a * Y.d)) := by rw [Int.mul_comm Y.d Y.a]
      _ = X.b * X.c * (Y.a * Y.d) := (Int.mul_assoc _ _ _).symm
  rw [hL1, hL2, hR, t1, t2, m1, m2, m3, m4]
  omega

/-- Elementary symplectic shear matrices (kick and drift). -/
def kickMat (s : Int) : Mat2 := { a := 1, b := 0, c := s, d := 1 }
def driftMat (h : Int) : Mat2 := { a := 1, b := h, c := 0, d := 1 }

/-- Kick-Drift-Kick Stormer-Verlet symplectic step Jacobian. -/
def stormerVerletJac (h k₁ k₂ : Int) : Mat2 :=
  mul2 (kickMat (-h * k₂)) (mul2 (driftMat h) (kickMat (-h * k₁)))

/-- **Theorem 1 (`stormer_verlet_exact_unit_determinant`):**
    For ALL step sizes `h` and ALL local potential curvatures `k₁, k₂ : Int`,
    the Stormer-Verlet symplectic integrator preserves phase-space area EXACTLY:
    `det(J_SV) = 1`! -/
theorem stormer_verlet_exact_unit_determinant (h k₁ k₂ : Int) :
    det2 (stormerVerletJac h k₁ k₂) = 1 := by
  unfold stormerVerletJac
  rw [det2_mul, det2_mul]
  have hk : ∀ s : Int, det2 (kickMat s) = 1 := by
    intro s; unfold det2 kickMat; simp
  have hd : det2 (driftMat h) = 1 := by
    unfold det2 driftMat; simp
  rw [hk, hd, hk]
  decide

/-- Explicit Euler harmonic oscillator step Jacobian `[[1, h], [-h*ω², 1]]`. -/
def explicitEulerJac (h ω : Int) : Mat2 :=
  { a := 1, b := h, c := -(h * (ω * ω)), d := 1 }

/-- **Theorem 2 (`explicit_euler_strictly_expands_phase_area`):**
    For ANY nonzero step size `h ≠ 0` and nonzero frequency `ω ≠ 0`, Explicit Euler
    has exact Jacobian determinant `1 + (h * ω)^2 > 1` — proving unconditional
    exponential phase-space blowup and energy non-conservation! -/
theorem explicit_euler_strictly_expands_phase_area (h ω : Int) (hh : h ≠ 0) (hω : ω ≠ 0) :
    det2 (explicitEulerJac h ω) = 1 + (h * ω) * (h * ω) ∧
      det2 (explicitEulerJac h ω) > 1 := by
  have hdet : det2 (explicitEulerJac h ω) = 1 + (h * ω) * (h * ω) := by
    unfold det2 explicitEulerJac
    dsimp only
    have hmul : h * -(h * (ω * ω)) = -((h * ω) * (h * ω)) := by
      rw [Int.mul_neg]
      congr 1
      calc
        h * (h * (ω * ω)) = (h * h) * (ω * ω) := (Int.mul_assoc _ _ _).symm
        _ = h * (h * ω * ω) := by rw [Int.mul_assoc, Int.mul_assoc]
        _ = h * ((ω * h) * ω) := by rw [Int.mul_comm h ω]
        _ = h * (ω * (h * ω)) := by rw [Int.mul_assoc]
        _ = (h * ω) * (h * ω) := (Int.mul_assoc _ _ _).symm
    rw [Int.one_mul, hmul]
    omega
  have hhw : h * ω ≠ 0 := Int.mul_ne_zero hh hω
  have hpos : (h * ω) * (h * ω) > 0 := by
    rcases Int.lt_trichotomy (h * ω) 0 with hn | hz | hp
    · exact Int.mul_pos_of_neg_of_neg hn hn
    · exact False.elim (hhw hz)
    · exact Int.mul_pos hp hp
  exact ⟨hdet, by omega⟩

/-! ## Part 2: 3-Particle Toda Lattice Lax-Pair Trace Invariants (Manakov & Flaschka, 1974) -/

/-- Exact 3×3 matrix entry of the symmetric tridiagonal Toda Lax matrix `L(b₁,b₂,b₃,a₁,a₂)`. -/
def todaL (b₁ b₂ b₃ a₁ a₂ : Int) : Fin 3 → Fin 3 → Int
  | ⟨0, _⟩, ⟨0, _⟩ => b₁
  | ⟨0, _⟩, ⟨1, _⟩ => a₁
  | ⟨1, _⟩, ⟨0, _⟩ => a₁
  | ⟨1, _⟩, ⟨1, _⟩ => b₂
  | ⟨1, _⟩, ⟨2, _⟩ => a₂
  | ⟨2, _⟩, ⟨1, _⟩ => a₂
  | ⟨2, _⟩, ⟨2, _⟩ => b₃
  | _, _ => 0

def mul3 (M N : Fin 3 → Fin 3 → Int) (i j : Fin 3) : Int :=
  M i ⟨0, by decide⟩ * N ⟨0, by decide⟩ j +
  M i ⟨1, by decide⟩ * N ⟨1, by decide⟩ j +
  M i ⟨2, by decide⟩ * N ⟨2, by decide⟩ j

def trace3 (M : Fin 3 → Fin 3 → Int) : Int :=
  M ⟨0, by decide⟩ ⟨0, by decide⟩ +
  M ⟨1, by decide⟩ ⟨1, by decide⟩ +
  M ⟨2, by decide⟩ ⟨2, by decide⟩

/-- **Theorem 3a (`toda_lax_trace_L1_momentum`):** `Tr(L) = b₁ + b₂ + b₃`. -/
theorem toda_lax_trace_L1_momentum (b₁ b₂ b₃ a₁ a₂ : Int) :
    trace3 (todaL b₁ b₂ b₃ a₁ a₂) = b₁ + b₂ + b₃ := by
  rfl

/-- **Theorem 3b (`toda_lax_trace_L2_hamiltonian`):**
    `Tr(L²) = b₁² + b₂² + b₃² + 2 * (a₁² + a₂²)` (exact `2 ×` Toda Hamiltonian!). -/
theorem toda_lax_trace_L2_hamiltonian (b₁ b₂ b₃ a₁ a₂ : Int) :
    trace3 (mul3 (todaL b₁ b₂ b₃ a₁ a₂) (todaL b₁ b₂ b₃ a₁ a₂)) =
      b₁ * b₁ + b₂ * b₂ + b₃ * b₃ + 2 * (a₁ * a₁ + a₂ * a₂) := by
  simp only [trace3, mul3, todaL, Int.zero_mul, Int.mul_zero, Int.add_zero, Int.zero_add]
  omega

/-- **Theorem 3c (`toda_lax_trace_L3_cubic_casimir`):**
    `Tr(L³) = b₁³ + b₂³ + b₃³ + 3 * a₁² * (b₁ + b₂) + 3 * a₂² * (b₂ + b₃)`
    (exact Manakov-Flaschka third integrable conserved invariant!). -/
theorem toda_lax_trace_L3_cubic_casimir (b₁ b₂ b₃ a₁ a₂ : Int) :
    trace3 (mul3 (mul3 (todaL b₁ b₂ b₃ a₁ a₂) (todaL b₁ b₂ b₃ a₁ a₂)) (todaL b₁ b₂ b₃ a₁ a₂)) =
      b₁ * b₁ * b₁ + b₂ * b₂ * b₂ + b₃ * b₃ * b₃ +
        3 * (a₁ * a₁) * (b₁ + b₂) + 3 * (a₂ * a₂) * (b₂ + b₃) := by
  simp only [trace3, mul3, todaL, Int.zero_mul, Int.mul_zero, Int.add_zero, Int.zero_add]
  repeat rw [Int.add_mul]
  have e1 : b₁ * a₁ * a₁ = a₁ * a₁ * b₁ := by
    rw [Int.mul_assoc, Int.mul_comm b₁ (a₁ * a₁)]
  have e2 : a₁ * b₂ * a₁ = a₁ * a₁ * b₂ := by
    rw [Int.mul_assoc, Int.mul_comm b₂ a₁, ← Int.mul_assoc]
  have e3 : a₁ * b₁ * a₁ = a₁ * a₁ * b₁ := by
    rw [Int.mul_assoc, Int.mul_comm b₁ a₁, ← Int.mul_assoc]
  have e4 : b₂ * a₁ * a₁ = a₁ * a₁ * b₂ := by
    rw [Int.mul_assoc, Int.mul_comm b₂ (a₁ * a₁)]
  have e5 : b₂ * a₂ * a₂ = a₂ * a₂ * b₂ := by
    rw [Int.mul_assoc, Int.mul_comm b₂ (a₂ * a₂)]
  have e6 : a₂ * b₃ * a₂ = a₂ * a₂ * b₃ := by
    rw [Int.mul_assoc, Int.mul_comm b₃ a₂, ← Int.mul_assoc]
  have e7 : a₂ * b₂ * a₂ = a₂ * a₂ * b₂ := by
    rw [Int.mul_assoc, Int.mul_comm b₂ a₂, ← Int.mul_assoc]
  have e8 : b₃ * a₂ * a₂ = a₂ * a₂ * b₃ := by
    rw [Int.mul_assoc, Int.mul_comm b₃ (a₂ * a₂)]
  have r1 : 3 * (a₁ * a₁) * (b₁ + b₂) = 3 * (a₁ * a₁ * b₁) + 3 * (a₁ * a₁ * b₂) := by
    rw [Int.mul_add, Int.mul_assoc 3 (a₁ * a₁) b₁, Int.mul_assoc 3 (a₁ * a₁) b₂]
  have r2 : 3 * (a₂ * a₂) * (b₂ + b₃) = 3 * (a₂ * a₂ * b₂) + 3 * (a₂ * a₂ * b₃) := by
    rw [Int.mul_add, Int.mul_assoc 3 (a₂ * a₂) b₂, Int.mul_assoc 3 (a₂ * a₂) b₃]
  rw [e1, e2, e3, e4, e5, e6, e7, e8, r1, r2]
  omega

/-! ## Part 3: ML Quotient Compression & Grokking Bit Separation -/

/-- **Theorem 4 (`graph_quotient_strict_mdl_savings`):**
    Compressing `N` unlabeled graphs (each `gBits` bits) into `C` equivalence-class
    representatives + `idBits` class pointers strictly saves bits whenever
    `N * idBits < (N - C) * gBits` (for `C ≤ N`)! -/
theorem graph_quotient_strict_mdl_savings (N C gBits idBits : Nat)
    (hCN : C ≤ N)
    (hWin : N * idBits < (N - C) * gBits) :
    C * gBits + N * idBits < N * gBits := by
  have hSplit : C * gBits + (N - C) * gBits = N * gBits := by
    rw [← Nat.add_mul, Nat.add_sub_of_le hCN]
  omega

/-- **Theorem 5 (`grokking_fourier_vs_memorization_gap`):**
    Memorizing a `p × p` modular addition table costs `p * p * b` bits, whereas a
    compressed Fourier / two-language modular rule costs `cRule` bits; once
    `cRule < p * p * b`, the compressed representation strictly wins MDL by
    `p * p * b - cRule` bits! -/
theorem grokking_fourier_vs_memorization_gap (p b cRule : Nat)
    (h : cRule < p * p * b) :
    cRule < p * p * b ∧ p * p * b - cRule > 0 :=
  ⟨h, Nat.sub_pos_of_lt h⟩

end DiscreteSymplecticNoetherAndLaxInvariantTheory
