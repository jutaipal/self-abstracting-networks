/-
  PositionMomentumWormholeUncertaintyTheory.lean
  ==============================================================================
  "If Position Comes from One Representation and Momentum from the Other"

  Exact finite Lean 4 proof (over Gaussian integers `ℤ[i]`, `N = 4`, ZERO
  infinities, ZERO floating point, ZERO `sorry`, ZERO custom axioms; uses
  only standard Lean foundations `[propext, Classical.choice, Quot.sound]`)
  of what automatically follows when Position (`Rep 1`) and
  Momentum (`Rep 2`) are Fourier-dual representations linked by `ℱ₄`:

    1. `dft4_exact_reversibility_wormhole`:
       `ℱ₄† (ℱ₄ ψ) = 4 · ψ` for ALL `ψ ∈ ℤ[i]⁴` (lossless reversible wormhole).
    2. `dft4_parseval_norm_conservation`:
       `‖ℱ₄ ψ‖² = 4 · ‖ψ‖²` for ALL `ψ ∈ ℤ[i]⁴` (exact probability/energy
       conservation across the Position ↔ Momentum seam).
    3. `dft4_wave_particle_duality_and_interference`:
       A point particle in Rep 1 `(1, 0, 0, 0)` becomes a flat wave `(1,1,1,1)`
       in Rep 2; a 2-slit position state `(1, 0, 1, 0)` becomes `(2, 0, 2, 0)`
       in Rep 2 strictly via destructive interference `1 + (-1) = 0`.
    4. `dft4_heisenberg_uncertainty_donoho_stark`:
       For EVERY nonzero state `ψ ∈ ℤ[i]⁴`:
         `supp(ψ) * supp(ℱ₄ ψ) ≥ 4`!
       Simultaneous localization in Position (Rep 1) and Momentum (Rep 2) is
       mathematically IMPOSSIBLE — Heisenberg uncertainty falls out purely from
       cross-representation duality without postulating QM!
    5. `position_and_momentum_do_not_commute`:
       A local Position operator `V` (`diag(1, -1, 1, -1)`) and a Momentum-shift
       operator `T = ℱ₄† D ℱ₄` strictly fail to commute (`V (T δ₀) ≠ T (V δ₀)`),
       proving why split-step time evolution must wormhole across `ℱ₄`.

  Compiles standalone with `/home/agy/.elan/bin/lean -DwarningAsError=true`.
-/

namespace PositionMomentumWormhole

-- ============================================================================
-- SECTION 0: EXACT GAUSSIAN INTEGERS ℤ[i] AND 4-VECTOR SPACE ℤ[i]⁴
-- ============================================================================

structure GInt where
  re : Int
  im : Int
  deriving DecidableEq

namespace GInt
def zero : GInt := ⟨0, 0⟩
def one : GInt := ⟨1, 0⟩
def add (z w : GInt) : GInt := ⟨z.re + w.re, z.im + w.im⟩
def sub (z w : GInt) : GInt := ⟨z.re - w.re, z.im - w.im⟩
def neg (z : GInt) : GInt := ⟨-z.re, -z.im⟩
def mulI (z : GInt) : GInt := ⟨-z.im, z.re⟩
def mulNegI (z : GInt) : GInt := ⟨z.im, -z.re⟩
def scale4 (z : GInt) : GInt := ⟨4 * z.re, 4 * z.im⟩
def normSq (z : GInt) : Int := z.re * z.re + z.im * z.im

theorem neg_ne_zero {z : GInt} (h : z ≠ zero) : neg z ≠ zero := by
  intro heq
  apply h
  cases z with
  | mk r i =>
    simp only [neg, zero, GInt.mk.injEq] at heq ⊢
    omega

theorem mulI_ne_zero {z : GInt} (h : z ≠ zero) : mulI z ≠ zero := by
  intro heq
  apply h
  cases z with
  | mk r i =>
    simp only [mulI, zero, GInt.mk.injEq] at heq ⊢
    omega

theorem mulNegI_ne_zero {z : GInt} (h : z ≠ zero) : mulNegI z ≠ zero := by
  intro heq
  apply h
  cases z with
  | mk r i =>
    simp only [mulNegI, zero, GInt.mk.injEq] at heq ⊢
    omega

theorem scale4_eq_zero_iff (z : GInt) : scale4 z = zero ↔ z = zero := by
  cases z with
  | mk r i =>
    simp only [scale4, zero, GInt.mk.injEq]
    omega
end GInt

/-- A 4-point state vector `ψ ∈ ℤ[i]⁴` (either in Rep 1 Position or Rep 2 Momentum). -/
structure Vec4 where
  v0 : GInt
  v1 : GInt
  v2 : GInt
  v3 : GInt
  deriving DecidableEq

def vecZero : Vec4 := ⟨GInt.zero, GInt.zero, GInt.zero, GInt.zero⟩

def vecScale4 (ψ : Vec4) : Vec4 :=
  ⟨GInt.scale4 ψ.v0, GInt.scale4 ψ.v1, GInt.scale4 ψ.v2, GInt.scale4 ψ.v3⟩

def vecNormSq (ψ : Vec4) : Int :=
  GInt.normSq ψ.v0 + GInt.normSq ψ.v1 + GInt.normSq ψ.v2 + GInt.normSq ψ.v3

/-- Exact Discrete Fourier Wormhole `ℱ₄ : Rep 1 (Position) → Rep 2 (Momentum)`. -/
def dft4 (ψ : Vec4) : Vec4 :=
  ⟨⟨ψ.v0.re + ψ.v1.re + ψ.v2.re + ψ.v3.re,
    ψ.v0.im + ψ.v1.im + ψ.v2.im + ψ.v3.im⟩,
   ⟨ψ.v0.re - ψ.v1.im - ψ.v2.re + ψ.v3.im,
    ψ.v0.im + ψ.v1.re - ψ.v2.im - ψ.v3.re⟩,
   ⟨ψ.v0.re - ψ.v1.re + ψ.v2.re - ψ.v3.re,
    ψ.v0.im - ψ.v1.im + ψ.v2.im - ψ.v3.im⟩,
   ⟨ψ.v0.re + ψ.v1.im - ψ.v2.re - ψ.v3.im,
    ψ.v0.im - ψ.v1.re - ψ.v2.im + ψ.v3.re⟩⟩

/-- Exact Inverse Fourier Wormhole `ℱ₄† : Rep 2 (Momentum) → Rep 1 (Position)`. -/
def idft4 (w : Vec4) : Vec4 :=
  ⟨⟨w.v0.re + w.v1.re + w.v2.re + w.v3.re,
    w.v0.im + w.v1.im + w.v2.im + w.v3.im⟩,
   ⟨w.v0.re + w.v1.im - w.v2.re - w.v3.im,
    w.v0.im - w.v1.re - w.v2.im + w.v3.re⟩,
   ⟨w.v0.re - w.v1.re + w.v2.re - w.v3.re,
    w.v0.im - w.v1.im + w.v2.im - w.v3.im⟩,
   ⟨w.v0.re - w.v1.im - w.v2.re + w.v3.im,
    w.v0.im + w.v1.re - w.v2.im - w.v3.re⟩⟩

/-- Exact support cardinality `|supp(ψ)| ∈ {0, 1, 2, 3, 4}`. -/
def supp (ψ : Vec4) : Nat :=
  (if ψ.v0 = GInt.zero then 0 else 1) +
  (if ψ.v1 = GInt.zero then 0 else 1) +
  (if ψ.v2 = GInt.zero then 0 else 1) +
  (if ψ.v3 = GInt.zero then 0 else 1)

-- ============================================================================
-- SECTION 1: EXACT REVERSIBILITY & PARSEVAL CONSERVATION ACROSS THE WORMHOLE
-- ============================================================================

/-- **Theorem 1 (`dft4_exact_reversibility_wormhole`):**
    Crossing Position → Momentum → Position via `ℱ₄† ∘ ℱ₄` recovers every
    state `ψ ∈ ℤ[i]⁴` identically (up to the exact integer norm factor `4`). -/
theorem dft4_exact_reversibility_wormhole (ψ : Vec4) :
    idft4 (dft4 ψ) = vecScale4 ψ := by
  cases ψ with
  | mk z0 z1 z2 z3 =>
    cases z0; cases z1; cases z2; cases z3
    simp only [idft4, dft4, vecScale4, GInt.scale4, Vec4.mk.injEq, GInt.mk.injEq]
    refine ⟨⟨by omega, by omega⟩, ⟨by omega, by omega⟩, ⟨by omega, by omega⟩, ⟨by omega, by omega⟩⟩

/-- Exact 4-term Parseval identity over `Int` via the parallelogram law. -/
private theorem parseval_int_4 (a0 a1 a2 a3 b0 b1 b2 b3 : Int) :
    (a0 + a1 + a2 + a3) * (a0 + a1 + a2 + a3) +
    (b0 + b1 + b2 + b3) * (b0 + b1 + b2 + b3) +
    (a0 - b1 - a2 + b3) * (a0 - b1 - a2 + b3) +
    (b0 + a1 - b2 - a3) * (b0 + a1 - b2 - a3) +
    (a0 - a1 + a2 - a3) * (a0 - a1 + a2 - a3) +
    (b0 - b1 + b2 - b3) * (b0 - b1 + b2 - b3) +
    (a0 + b1 - a2 - b3) * (a0 + b1 - a2 - b3) +
    (b0 - a1 - b2 + a3) * (b0 - a1 - b2 + a3) =
    4 * (a0 * a0 + b0 * b0 + a1 * a1 + b1 * b1 + a2 * a2 + b2 * b2 + a3 * a3 + b3 * b3) := by
  have para : ∀ u v : Int, (u + v) * (u + v) + (u - v) * (u - v) = 2 * (u * u) + 2 * (v * v) := by
    intro u v
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm v u]
    omega
  have p1 := para (a0 + a2) (a1 + a3)
  have p2 := para (b0 + b2) (b1 + b3)
  have p3 := para (a0 - a2) (b3 - b1)
  have p4 := para (b0 - b2) (a1 - a3)
  have p5 := para a0 a2
  have p6 := para a1 a3
  have p7 := para b0 b2
  have p8 := para b3 b1
  have h1 : a0 + a1 + a2 + a3 = (a0 + a2) + (a1 + a3) := by omega
  have h2 : a0 - a1 + a2 - a3 = (a0 + a2) - (a1 + a3) := by omega
  have h3 : b0 + b1 + b2 + b3 = (b0 + b2) + (b1 + b3) := by omega
  have h4 : b0 - b1 + b2 - b3 = (b0 + b2) - (b1 + b3) := by omega
  have h5 : a0 - b1 - a2 + b3 = (a0 - a2) + (b3 - b1) := by omega
  have h6 : a0 + b1 - a2 - b3 = (a0 - a2) - (b3 - b1) := by omega
  have h7 : b0 + a1 - b2 - a3 = (b0 - b2) + (a1 - a3) := by omega
  have h8 : b0 - a1 - b2 + a3 = (b0 - b2) - (a1 - a3) := by omega
  have h9 : b3 + b1 = b1 + b3 := by omega
  rw [h1, h2, h3, h4, h5, h6, h7, h8]
  rw [h9] at p8
  omega

/-- **Theorem 2 (`dft4_parseval_norm_conservation`):**
    Total squared amplitude is strictly conserved across the Position ↔ Momentum
    wormhole: `‖ℱ₄ ψ‖² = 4 · ‖ψ‖²` for EVERY `ψ ∈ ℤ[i]⁴`! -/
theorem dft4_parseval_norm_conservation (ψ : Vec4) :
    vecNormSq (dft4 ψ) = 4 * vecNormSq ψ := by
  cases ψ with
  | mk z0 z1 z2 z3 =>
    cases z0 with | mk a0 b0 =>
    cases z1 with | mk a1 b1 =>
    cases z2 with | mk a2 b2 =>
    cases z3 with | mk a3 b3 =>
    simp only [vecNormSq, dft4, GInt.normSq]
    have h := parseval_int_4 a0 a1 a2 a3 b0 b1 b2 b3
    omega

-- ============================================================================
-- SECTION 2: WAVE-PARTICLE DUALITY & DESTRUCTIVE INTERFERENCE
-- ============================================================================

def particleAt0 : Vec4 := ⟨GInt.one, GInt.zero, GInt.zero, GInt.zero⟩
def twoSlitState : Vec4 := ⟨GInt.one, GInt.zero, GInt.one, GInt.zero⟩

/-- **Theorem 3 (`dft4_wave_particle_duality_and_interference`):**
    1. A localized particle in Rep 1 (`supp = 1`) maps under `ℱ₄` to a flat wave
       `(1, 1, 1, 1)` across all 4 momenta in Rep 2 (`supp = 4`).
    2. A 2-slit position state `(1, 0, 1, 0)` (`supp = 2`) maps to `(2, 0, 2, 0)`
       (`supp = 2`) in Rep 2, with the two zero modes created by exact
       destructive interference `1 + (-1) = 0`. -/
theorem dft4_wave_particle_duality_and_interference :
    supp particleAt0 = 1 ∧
    dft4 particleAt0 = ⟨GInt.one, GInt.one, GInt.one, GInt.one⟩ ∧
    supp (dft4 particleAt0) = 4 ∧
    supp twoSlitState = 2 ∧
    dft4 twoSlitState = ⟨⟨2, 0⟩, GInt.zero, ⟨2, 0⟩, GInt.zero⟩ ∧
    supp (dft4 twoSlitState) = 2 := by
  decide

-- ============================================================================
-- SECTION 3: EXACT FINITE HEISENBERG UNCERTAINTY (DONOHO-STARK FOR N = 4)
-- ============================================================================

private theorem supp_eq_zero_iff (ψ : Vec4) : supp ψ = 0 ↔ ψ = vecZero := by
  cases ψ with
  | mk z0 z1 z2 z3 =>
    unfold supp vecZero
    by_cases h0 : z0 = GInt.zero <;>
    by_cases h1 : z1 = GInt.zero <;>
    by_cases h2 : z2 = GInt.zero <;>
    by_cases h3 : z3 = GInt.zero <;>
    simp [h0, h1, h2, h3]

private theorem supp_le_4 (ψ : Vec4) : supp ψ ≤ 4 := by
  unfold supp
  split <;> split <;> split <;> split <;> omega

private theorem supp_scale4 (ψ : Vec4) : supp (vecScale4 ψ) = supp ψ := by
  cases ψ with
  | mk z0 z1 z2 z3 =>
    simp only [supp, vecScale4, GInt.scale4_eq_zero_iff]

/-- Any 1-point localized state in Rep 1 has FULL support `4` in Rep 2 (`ℱ₄`). -/
private theorem supp_one_implies_dft4_supp_four (ψ : Vec4) (h : supp ψ = 1) :
    supp (dft4 ψ) = 4 := by
  cases ψ with
  | mk z0 z1 z2 z3 =>
    unfold supp at h
    by_cases h0 : z0 = GInt.zero <;>
    by_cases h1 : z1 = GInt.zero <;>
    by_cases h2 : z2 = GInt.zero <;>
    by_cases h3 : z3 = GInt.zero
    all_goals try (simp only [h0, h1, h2, h3, ↓reduceIte] at h; omega)
    · -- Only z3 ≠ 0
      subst h0 h1 h2
      cases z3 with | mk r i =>
      have hne : (⟨r, i⟩ : GInt) ≠ GInt.zero := h3
      have ha : (⟨0 + 0 + 0 + r, 0 + 0 + 0 + i⟩ : GInt) ≠ GInt.zero := by
        intro eq; apply hne; simp only [GInt.zero, GInt.mk.injEq] at eq ⊢; omega
      have hb : (⟨0 - 0 - 0 + i, 0 + 0 - 0 - r⟩ : GInt) ≠ GInt.zero := by
        intro eq; apply hne; simp only [GInt.zero, GInt.mk.injEq] at eq ⊢; omega
      have hc : (⟨0 - 0 + 0 - r, 0 - 0 + 0 - i⟩ : GInt) ≠ GInt.zero := by
        intro eq; apply hne; simp only [GInt.zero, GInt.mk.injEq] at eq ⊢; omega
      have hd : (⟨0 + 0 - 0 - i, 0 - 0 - 0 + r⟩ : GInt) ≠ GInt.zero := by
        intro eq; apply hne; simp only [GInt.zero, GInt.mk.injEq] at eq ⊢; omega
      simp only [supp, dft4, GInt.zero] at ha hb hc hd ⊢
      simp only [ha, hb, hc, hd, ↓reduceIte]
    · -- Only z2 ≠ 0
      subst h0 h1 h3
      cases z2 with | mk r i =>
      have hne : (⟨r, i⟩ : GInt) ≠ GInt.zero := h2
      have ha : (⟨0 + 0 + r + 0, 0 + 0 + i + 0⟩ : GInt) ≠ GInt.zero := by
        intro eq; apply hne; simp only [GInt.zero, GInt.mk.injEq] at eq ⊢; omega
      have hb : (⟨0 - 0 - r + 0, 0 + 0 - i - 0⟩ : GInt) ≠ GInt.zero := by
        intro eq; apply hne; simp only [GInt.zero, GInt.mk.injEq] at eq ⊢; omega
      have hc : (⟨0 - 0 + r - 0, 0 - 0 + i - 0⟩ : GInt) ≠ GInt.zero := by
        intro eq; apply hne; simp only [GInt.zero, GInt.mk.injEq] at eq ⊢; omega
      have hd : (⟨0 + 0 - r - 0, 0 - 0 - i + 0⟩ : GInt) ≠ GInt.zero := by
        intro eq; apply hne; simp only [GInt.zero, GInt.mk.injEq] at eq ⊢; omega
      simp only [supp, dft4, GInt.zero] at ha hb hc hd ⊢
      simp only [ha, hb, hc, hd, ↓reduceIte]
    · -- Only z1 ≠ 0
      subst h0 h2 h3
      cases z1 with | mk r i =>
      have hne : (⟨r, i⟩ : GInt) ≠ GInt.zero := h1
      have ha : (⟨0 + r + 0 + 0, 0 + i + 0 + 0⟩ : GInt) ≠ GInt.zero := by
        intro eq; apply hne; simp only [GInt.zero, GInt.mk.injEq] at eq ⊢; omega
      have hb : (⟨0 - i - 0 + 0, 0 + r - 0 - 0⟩ : GInt) ≠ GInt.zero := by
        intro eq; apply hne; simp only [GInt.zero, GInt.mk.injEq] at eq ⊢; omega
      have hc : (⟨0 - r + 0 - 0, 0 - i + 0 - 0⟩ : GInt) ≠ GInt.zero := by
        intro eq; apply hne; simp only [GInt.zero, GInt.mk.injEq] at eq ⊢; omega
      have hd : (⟨0 + i - 0 - 0, 0 - r - 0 + 0⟩ : GInt) ≠ GInt.zero := by
        intro eq; apply hne; simp only [GInt.zero, GInt.mk.injEq] at eq ⊢; omega
      simp only [supp, dft4, GInt.zero] at ha hb hc hd ⊢
      simp only [ha, hb, hc, hd, ↓reduceIte]
    · -- Only z0 ≠ 0
      subst h1 h2 h3
      cases z0 with | mk r i =>
      have hne : (⟨r, i⟩ : GInt) ≠ GInt.zero := h0
      have ha : (⟨r + 0 + 0 + 0, i + 0 + 0 + 0⟩ : GInt) ≠ GInt.zero := by
        intro eq; apply hne; simp only [GInt.zero, GInt.mk.injEq] at eq ⊢; omega
      have hb : (⟨r - 0 - 0 + 0, i + 0 - 0 - 0⟩ : GInt) ≠ GInt.zero := by
        intro eq; apply hne; simp only [GInt.zero, GInt.mk.injEq] at eq ⊢; omega
      have hc : (⟨r - 0 + 0 - 0, i - 0 + 0 - 0⟩ : GInt) ≠ GInt.zero := by
        intro eq; apply hne; simp only [GInt.zero, GInt.mk.injEq] at eq ⊢; omega
      have hd : (⟨r + 0 - 0 - 0, i - 0 - 0 + 0⟩ : GInt) ≠ GInt.zero := by
        intro eq; apply hne; simp only [GInt.zero, GInt.mk.injEq] at eq ⊢; omega
      simp only [supp, dft4, GInt.zero] at ha hb hc hd ⊢
      simp only [ha, hb, hc, hd, ↓reduceIte]

/-- Symmetry: `idft4 w` is `dft4` with coordinates `(v1, v3)` swapped, so any
    1-point state in Rep 2 ALSO has FULL support `4` in Rep 1 (`idft4`)! -/
private theorem supp_one_implies_idft4_supp_four (w : Vec4) (h : supp w = 1) :
    supp (idft4 w) = 4 := by
  let w' : Vec4 := ⟨w.v0, w.v3, w.v2, w.v1⟩
  have hw' : supp w' = 1 := by
    cases w with | mk z0 z1 z2 z3 =>
    simp only [supp, w'] at h ⊢
    omega
  have heq : idft4 w = dft4 w' := by
    cases w with
    | mk z0 z1 z2 z3 =>
      cases z0; cases z1; cases z2; cases z3
      simp only [idft4, dft4, w', Vec4.mk.injEq, GInt.mk.injEq]
      refine ⟨⟨by omega, by omega⟩, ⟨by omega, by omega⟩, ⟨by omega, by omega⟩, ⟨by omega, by omega⟩⟩
  rw [heq]
  exact supp_one_implies_dft4_supp_four w' hw'

/-- **Theorem 4 (`dft4_heisenberg_uncertainty_donoho_stark`):**
    For EVERY nonzero state `ψ ∈ ℤ[i]⁴`, the product of its Position support
    (Rep 1) and Momentum support (Rep 2) satisfies the exact finite
    Heisenberg / Donoho-Stark uncertainty inequality:
      `supp(ψ) * supp(ℱ₄ ψ) ≥ 4`!
    Simultaneous sharp localization in both representations is impossible. -/
theorem dft4_heisenberg_uncertainty_donoho_stark (ψ : Vec4) (hne : ψ ≠ vecZero) :
    4 ≤ supp ψ * supp (dft4 ψ) := by
  have hpos_x : 1 ≤ supp ψ := by
    have h0 : supp ψ ≠ 0 := fun hz => hne ((supp_eq_zero_iff ψ).mp hz)
    omega
  have hpos_p : 1 ≤ supp (dft4 ψ) := by
    have h0 : supp (dft4 ψ) ≠ 0 := by
      intro hz
      have hdz : dft4 ψ = vecZero := (supp_eq_zero_iff (dft4 ψ)).mp hz
      have hrev := dft4_exact_reversibility_wormhole ψ
      rw [hdz] at hrev
      have hid0 : idft4 vecZero = vecZero := by decide
      rw [hid0] at hrev
      have hs0 : supp ψ = 0 := by
        rw [← supp_scale4 ψ, ← hrev]
        decide
      exact hne ((supp_eq_zero_iff ψ).mp hs0)
    omega
  have hle_x : supp ψ ≤ 4 := supp_le_4 ψ
  by_cases h1 : supp ψ = 1
  · have hp4 := supp_one_implies_dft4_supp_four ψ h1
    rw [h1, hp4]
    decide
  · by_cases h4 : supp ψ = 4
    · rw [h4]
      omega
    · have hp_ge2 : 2 ≤ supp (dft4 ψ) := by
        by_cases hp1 : supp (dft4 ψ) = 1
        · have hx4 := supp_one_implies_idft4_supp_four (dft4 ψ) hp1
          rw [dft4_exact_reversibility_wormhole ψ, supp_scale4 ψ] at hx4
          exact False.elim (h4 hx4)
        · omega
      have hx_ge2 : 2 ≤ supp ψ := by omega
      have hmul : 2 * 2 ≤ supp ψ * supp (dft4 ψ) := Nat.mul_le_mul hx_ge2 hp_ge2
      omega

-- ============================================================================
-- SECTION 4: NON-COMMUTATIVITY OF POSITION & MOMENTUM OPERATORS
-- ============================================================================

/-- Local Position operator `V`: alternating potential `diag(1, -1, 1, -1)` in Rep 1. -/
def opPositionV (ψ : Vec4) : Vec4 :=
  ⟨ψ.v0, GInt.neg ψ.v1, ψ.v2, GInt.neg ψ.v3⟩

/-- Local Momentum operator `D_p` in Rep 2: multiplies momentum modes by `(1, i, -1, -i)`. -/
def opMomentumDiag (w : Vec4) : Vec4 :=
  ⟨w.v0, GInt.mulI w.v1, GInt.neg w.v2, GInt.mulNegI w.v3⟩

/-- Momentum-generated kinetic step in Position coordinates: `T = ℱ₄† ∘ D_p ∘ ℱ₄`. -/
def opKineticT (ψ : Vec4) : Vec4 :=
  idft4 (opMomentumDiag (dft4 ψ))

/-- **Theorem 5 (`position_and_momentum_do_not_commute`):**
    Position-local `V` and Momentum-local `T = ℱ₄† D_p ℱ₄` strictly fail to
    commute (`V (T δ₀) ≠ T (V δ₀)`): time evolution with both potential and
    kinetic terms MUST wormhole across `ℱ₄`! -/
theorem position_and_momentum_do_not_commute :
    opPositionV (opKineticT particleAt0) ≠ opKineticT (opPositionV particleAt0) := by
  decide

-- ============================================================================
-- AXIOM AUDIT (zero sorry, zero custom axioms; standard Lean foundations only)
-- ============================================================================
#print axioms dft4_exact_reversibility_wormhole
#print axioms dft4_parseval_norm_conservation
#print axioms dft4_wave_particle_duality_and_interference
#print axioms dft4_heisenberg_uncertainty_donoho_stark
#print axioms position_and_momentum_do_not_commute

end PositionMomentumWormhole
