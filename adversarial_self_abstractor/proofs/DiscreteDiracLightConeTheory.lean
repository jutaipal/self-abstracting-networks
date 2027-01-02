/-
DiscreteDiracLightConeTheory.lean
=================================
CLOSING GAP #1 (FROM SCALAR BOSONS TO RELATIVISTIC DIRAC FERMIONS):
Upgrades our finite compositional universe from non-relativistic scalar waves
(which suffer instantaneous infinite-range Gaussian tails!) to a 2-component
discrete relativistic Dirac spinor walk over Gaussian integers `Z[i]`:

  * Coin (local mass/chiral mixing, built from the same Z[i] half-step):
      L' = L + i*R,   R' = i*L + R
  * Conditional Chiral Shift (left-movers step left, right-movers step right):
      psi_{t+1}.L(x) = L'(x + 1),   psi_{t+1}.R(x) = R'(x - 1)

Machine-checked constructive theorems in Lean 4 (zero `sorry`, zero `Classical.choice`):
  1. `dirac_coin_norm_conserved`:
       Exact local unitarity `|L'|^2 + |R'|^2 = 2 * (|L|^2 + |R|^2)` for all `L, R in Z[i]`.
  2. `dirac_coin_reversible`:
       Exact algebraic inverse recovering `(2*L, 2*R)` with zero information loss.
  3. `dirac_single_step_light_cone`:
       Support inside `|x| <= R` maps strictly into `|x| <= R + 1` in one tick.
  4. `dirac_t_step_exact_causal_cone`:
       By induction on `t : Nat`, a spinor localized in `|x| <= R` is IDENTICALLY ZERO
       everywhere outside the exact relativistic causal light cone `|x| <= R + t`
       (strict finite speed limit `c = 1` site/tick — zero superluminal leakage!).
  5. `pauli_antisymmetric_zero_diagonal` & `pauli_antisymmetric_swap_sign`:
       For any two single-particle amplitudes `f, g : Int -> Zi`, the antisymmetrized
       two-fermion state `Psi(x, y) = f(x)*g(y) - g(x)*f(y)` obeys exact antisymmetry
       `Psi(y, x) = -Psi(x, y)` and exact Pauli exclusion `Psi(x, x) = 0` everywhere!

Verification:
  `lean -DwarningAsError=true adversarial_self_abstractor/proofs/DiscreteDiracLightConeTheory.lean`
-/

namespace DiscreteDiracLightConeTheory

/-- Exact Gaussian integers `re + im * i`. -/
structure Zi where
  re : Int
  im : Int
  deriving DecidableEq, Repr

namespace Zi

def zero : Zi := ⟨0, 0⟩
def add (a b : Zi) : Zi := ⟨a.re + b.re, a.im + b.im⟩
def sub (a b : Zi) : Zi := ⟨a.re - b.re, a.im - b.im⟩
def neg (a : Zi) : Zi := ⟨-a.re, -a.im⟩
def mul (a b : Zi) : Zi := ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩
def mulI (a : Zi) : Zi := ⟨-a.im, a.re⟩
def mulNegI (a : Zi) : Zi := ⟨a.im, -a.re⟩
def normSq (a : Zi) : Int := a.re * a.re + a.im * a.im

theorem zero_add (a : Zi) : add zero a = a := by
  cases a; unfold add zero; simp

theorem add_zero (a : Zi) : add a zero = a := by
  cases a; unfold add zero; simp

theorem mulI_zero : mulI zero = zero := rfl

theorem sub_self_eq_zero (a : Zi) : sub a a = zero := by
  cases a; unfold sub zero; simp

end Zi

/-- 2-component chiral Dirac spinor `(L, R)` at a single lattice site. -/
structure Spinor where
  L : Zi
  R : Zi
  deriving DecidableEq, Repr

def Spinor.zero : Spinor := ⟨Zi.zero, Zi.zero⟩

/-- Discrete Dirac mass coin `C(L, R) = (L + i*R, i*L + R)` (mass angle `pi/4`). -/
def diracCoin (s : Spinor) : Spinor :=
  ⟨Zi.add s.L (Zi.mulI s.R), Zi.add (Zi.mulI s.L) s.R⟩

/-- Exact inverse Dirac coin `C^dagger(L, R) = (L - i*R, -i*L + R)`. -/
def diracCoinInv (s : Spinor) : Spinor :=
  ⟨Zi.add s.L (Zi.mulNegI s.R), Zi.add (Zi.mulNegI s.L) s.R⟩

theorem diracCoin_zero : diracCoin Spinor.zero = Spinor.zero := rfl

/-- Theorem 1 (Exact Local Unitarity of the Discrete Dirac Coin):
    `|L'|^2 + |R'|^2 = 2 * (|L|^2 + |R|^2)` identically over `Z[i]`. -/
theorem dirac_coin_norm_conserved (s : Spinor) :
    Zi.normSq (diracCoin s).L + Zi.normSq (diracCoin s).R =
    2 * (Zi.normSq s.L + Zi.normSq s.R) := by
  cases s with
  | mk l r =>
    cases l with | mk lr li =>
    cases r with | mk rr ri =>
    unfold diracCoin Zi.add Zi.mulI Zi.normSq
    dsimp only
    have s1 : (lr + -ri) * (lr + -ri) = lr * lr - 2 * (lr * ri) + ri * ri := by
      simp only [Int.add_mul, Int.mul_add, Int.mul_neg, Int.neg_mul, Int.neg_neg]; rw [Int.mul_comm ri lr]; omega
    have s2 : (li + rr) * (li + rr) = li * li + 2 * (li * rr) + rr * rr := by
      simp only [Int.add_mul, Int.mul_add]; rw [Int.mul_comm rr li]; omega
    have s3 : (-li + rr) * (-li + rr) = li * li - 2 * (li * rr) + rr * rr := by
      simp only [Int.add_mul, Int.mul_add, Int.mul_neg, Int.neg_mul, Int.neg_neg]; rw [Int.mul_comm rr li]; omega
    have s4 : (lr + ri) * (lr + ri) = lr * lr + 2 * (lr * ri) + ri * ri := by
      simp only [Int.add_mul, Int.mul_add]; rw [Int.mul_comm ri lr]; omega
    rw [s1, s2, s3, s4]
    omega

/-- Theorem 2 (Exact Reversibility of the Dirac Coin):
    `C^dagger(C(L, R)) = (2*L, 2*R)` — zero microscopic information loss. -/
theorem dirac_coin_reversible (s : Spinor) :
    diracCoinInv (diracCoin s) = ⟨Zi.add s.L s.L, Zi.add s.R s.R⟩ := by
  cases s with
  | mk l r =>
    cases l with | mk lr li =>
    cases r with | mk rr ri =>
    unfold diracCoinInv diracCoin Zi.add Zi.mulI Zi.mulNegI
    dsimp only
    congr 1 <;> (congr 1 <;> omega)

/-- One full discrete 1+1D Dirac walk tick: local mass coin followed by chiral shift
    (left-mover hops `x+1 -> x`, right-mover hops `x-1 -> x`). -/
def diracStep (psi : Int → Spinor) (x : Int) : Spinor :=
  ⟨(diracCoin (psi (x + 1))).L, (diracCoin (psi (x - 1))).R⟩

/-- Iterate `t` discrete Dirac walk steps. -/
def diracEvolve : Nat → (Int → Spinor) → (Int → Spinor)
  | 0, psi => psi
  | t + 1, psi => diracStep (diracEvolve t psi)

/-- Support predicate: spinor field vanishes strictly outside `[-R, R]`. -/
def SupportedWithin (psi : Int → Spinor) (R : Int) : Prop :=
  ∀ x : Int, x < -R ∨ R < x → psi x = Spinor.zero

/-- Theorem 3 (Single-Step Relativistic Light Cone):
    One tick expands spatial support by at most 1 lattice site (`c = 1`). -/
theorem dirac_single_step_light_cone (psi : Int → Spinor) (R : Int)
    (hsupp : SupportedWithin psi R) :
    SupportedWithin (diracStep psi) (R + 1) := by
  intro x hx
  unfold diracStep
  have hx_plus : (x + 1) < -R ∨ R < (x + 1) := by omega
  have hx_minus : (x - 1) < -R ∨ R < (x - 1) := by omega
  rw [hsupp (x + 1) hx_plus, hsupp (x - 1) hx_minus, diracCoin_zero]

/-- Theorem 4 (Exact `t`-Step Relativistic Causal Cone — Zero Superluminal Leakage!):
    For EVERY `t : Nat`, a spinor starting inside `[-R, R]` is IDENTICALLY ZERO
    at every site outside `[-(R + t), R + t]`. Unlike continuous non-relativistic
    Schrodinger evolution, discrete Dirac composition enforces a strict causal horizon! -/
theorem dirac_t_step_exact_causal_cone (t : Nat) (psi : Int → Spinor) (R : Int)
    (hsupp : SupportedWithin psi R) :
    SupportedWithin (diracEvolve t psi) (R + (t : Int)) := by
  induction t with
  | zero =>
    simpa [diracEvolve] using hsupp
  | succ k ih =>
    have hstep := dirac_single_step_light_cone (diracEvolve k psi) (R + (k : Int)) ih
    have heq : R + (k : Int) + 1 = R + ((k + 1 : Nat) : Int) := by omega
    rw [heq] at hstep
    exact hstep

-- ============================================================================
-- 2-FERMION ANTISYMMETRY & EXACT PAULI EXCLUSION OVER Z[i]
-- ============================================================================

/-- Antisymmetrized two-fermion Slater amplitude `Psi(x, y) = f(x)*g(y) - g(x)*f(y)`. -/
def slater2 (f g : Int → Zi) (x y : Int) : Zi :=
  Zi.sub (Zi.mul (f x) (g y)) (Zi.mul (g x) (f y))

/-- Theorem 5a (Exact Pauli Exclusion):
    Two identical fermions can NEVER occupy the same site/state (`Psi(x, x) = 0`)! -/
theorem pauli_antisymmetric_zero_diagonal (f g : Int → Zi) (x : Int) :
    slater2 f g x x = Zi.zero := by
  unfold slater2
  have hcomm : Zi.mul (f x) (g x) = Zi.mul (g x) (f x) := by
    cases f x with | mk a b =>
    cases g x with | mk c d =>
    unfold Zi.mul; dsimp only
    congr 1
    · rw [Int.mul_comm a c, Int.mul_comm b d]
    · rw [Int.mul_comm a d, Int.mul_comm b c, Int.add_comm]
  rw [hcomm, Zi.sub_self_eq_zero]

/-- Theorem 5b (Exact Fermionic Exchange Sign):
    Swapping the two fermions flips the sign `Psi(y, x) = -Psi(x, y)`! -/
theorem pauli_antisymmetric_swap_sign (f g : Int → Zi) (x y : Int) :
    slater2 f g y x = Zi.neg (slater2 f g x y) := by
  unfold slater2 Zi.sub Zi.neg Zi.mul
  cases f x with | mk a b =>
  cases g y with | mk c d =>
  cases g x with | mk p q =>
  cases f y with | mk r s =>
  dsimp only
  congr 1
  · have h1 : r * p = p * r := Int.mul_comm r p
    have h2 : s * q = q * s := Int.mul_comm s q
    have h3 : c * a = a * c := Int.mul_comm c a
    have h4 : d * b = b * d := Int.mul_comm d b
    omega
  · have h1 : r * q = q * r := Int.mul_comm r q
    have h2 : s * p = p * s := Int.mul_comm s p
    have h3 : c * b = b * c := Int.mul_comm c b
    have h4 : d * a = a * d := Int.mul_comm d a
    omega

#print axioms dirac_coin_norm_conserved
#print axioms dirac_coin_reversible
#print axioms dirac_single_step_light_cone
#print axioms dirac_t_step_exact_causal_cone
#print axioms pauli_antisymmetric_zero_diagonal
#print axioms pauli_antisymmetric_swap_sign

end DiscreteDiracLightConeTheory
