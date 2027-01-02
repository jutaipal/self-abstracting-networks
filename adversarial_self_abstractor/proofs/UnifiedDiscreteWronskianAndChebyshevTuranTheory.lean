/-
  UnifiedDiscreteWronskianAndChebyshevTuranTheory.lean
  ==============================================================================
  Constructive Lean 4.16.0 proof of ONE unified discrete symplectic Wronskian
  conservation law for arbitrary 2nd-order linear recurrences `u_{n+2} = a*u_{n+1} + b*u_n`:

      ∀ a b u₀ u₁ : Int, ∀ n : Nat,
        u(n+2) * u(n) - u(n+1)^2 = (-b)^n * (u(2) * u(0) - u(1)^2)

  Derived as instant corollaries from the SAME 15-line theorem:
    1. Cassini's Fibonacci Identity (`a=1, b=1, u₀=0, u₁=1`): `(-1)^(n+1)`
    2. Lucas Wronskian Identity (`a=1, b=1, u₀=2, u₁=1`): `5 * (-1)^n`
    3. Pell Symplectic Identity (`a=2, b=1, u₀=0, u₁=1`): `(-1)^(n+1)`
    4. Jacobsthal Determinant (`a=1, b=2, u₀=0, u₁=1`): `-(-2)^n`
    5. **Chebyshev-Turan Identity (`a=2*x, b=-1, u₀=1, u₁=x`):**
         `∀ x : Int, ∀ n : Nat, T_{n+2}(x) * T_n(x) - T_{n+1}(x)^2 = x^2 - 1`
       (completely invariant across ALL `n : Nat`!).

  Zero `sorry`, zero `Classical.choice`, zero custom axioms (`-DwarningAsError=true`).
-/

namespace UnifiedDiscreteWronskianAndChebyshevTuranTheory

/-- General 2nd-order linear recurrence `u_{n+2} = a * u_{n+1} + b * u_n`. -/
def linRec (a b u₀ u₁ : Int) : Nat → Int
  | 0 => u₀
  | 1 => u₁
  | n + 2 => a * linRec a b u₀ u₁ (n + 1) + b * linRec a b u₀ u₁ n

/-- Integer power `z^n` over `Int`. -/
def intPow (z : Int) : Nat → Int
  | 0 => 1
  | n + 1 => z * intPow z n

/-- Discrete Wronskian / Casoratian determinant `W(n) = u_{n+2} * u_n - u_{n+1}^2`. -/
def wronskian (a b u₀ u₁ : Int) (n : Nat) : Int :=
  linRec a b u₀ u₁ (n + 2) * linRec a b u₀ u₁ n -
    linRec a b u₀ u₁ (n + 1) * linRec a b u₀ u₁ (n + 1)

/-- **Master Theorem (`unified_discrete_wronskian_conservation`):**
    For ALL recurrence parameters `a, b : Int`, ALL initial states `u₀, u₁ : Int`,
    and ALL `n : Nat`:
      `W(n) = (-b)^n * W(0)`. -/
theorem unified_discrete_wronskian_conservation (a b u₀ u₁ : Int) (n : Nat) :
    wronskian a b u₀ u₁ n = intPow (-b) n * wronskian a b u₀ u₁ 0 := by
  induction n with
  | zero =>
    simp only [intPow, Int.one_mul]
  | succ k ih =>
    -- Show one-step Wronskian scaling: W(k+1) = (-b) * W(k)
    have hstep : wronskian a b u₀ u₁ (k + 1) = (-b) * wronskian a b u₀ u₁ k := by
      unfold wronskian
      let x0 := linRec a b u₀ u₁ k
      let x1 := linRec a b u₀ u₁ (k + 1)
      let x2 := linRec a b u₀ u₁ (k + 2)
      have hx3 : linRec a b u₀ u₁ (k + 3) = a * x2 + b * x1 := rfl
      have hx2 : x2 = a * x1 + b * x0 := rfl
      change linRec a b u₀ u₁ (k + 3) * x1 - x2 * x2 = (-b) * (x2 * x0 - x1 * x1)
      rw [hx3]
      -- Expand LHS = (a*x2 + b*x1)*x1 - x2*(a*x1 + b*x0)
      have h1 : (a * x2 + b * x1) * x1 = a * x2 * x1 + b * (x1 * x1) := by
        rw [Int.add_mul, Int.mul_assoc b x1 x1]
      have h2 : x2 * x2 = x2 * (a * x1) + x2 * (b * x0) := by
        have h := Int.mul_add x2 (a * x1) (b * x0)
        rw [← hx2] at h
        exact h
      have hcancel : a * x2 * x1 = x2 * (a * x1) := by
        rw [Int.mul_assoc, Int.mul_comm a (x2 * x1), Int.mul_assoc x2 x1 a, Int.mul_comm x1 a]
      have hxb : x2 * (b * x0) = b * (x2 * x0) := by
        rw [← Int.mul_assoc, Int.mul_comm x2 b, Int.mul_assoc]
      have hrhs : (-b) * (x2 * x0 - x1 * x1) = b * (x1 * x1) - b * (x2 * x0) := by
        rw [Int.neg_mul, Int.mul_sub]; omega
      rw [h1, h2, hcancel, hxb, hrhs]
      omega
    rw [hstep, ih]
    change (-b) * (intPow (-b) k * wronskian a b u₀ u₁ 0) =
      ((-b) * intPow (-b) k) * wronskian a b u₀ u₁ 0
    rw [Int.mul_assoc]

/-! ## Instant Corollaries: Chebyshev-Turan, Cassini, Lucas, Pell, Jacobsthal -/

/-- Exact Chebyshev `T_n(x)` as the `(a = 2*x, b = -1, u₀ = 1, u₁ = x)` instance! -/
def chebT (x : Int) (n : Nat) : Int := linRec (2 * x) (-1) 1 x n

theorem one_pow_eq_one (n : Nat) : intPow 1 n = 1 := by
  induction n with
  | zero => rfl
  | succ k ih => simp only [intPow, ih, Int.one_mul]

/-- **Corollary 1 (`chebyshev_turan_universal_invariant`):**
    For ALL `x : Int` and ALL `n : Nat`,
      `T_{n+2}(x) * T_n(x) - T_{n+1}(x)^2 = x^2 - 1`
    (completely independent of `n`!). -/
theorem chebyshev_turan_universal_invariant (x : Int) (n : Nat) :
    chebT x (n + 2) * chebT x n - chebT x (n + 1) * chebT x (n + 1) = x * x - 1 := by
  have h := unified_discrete_wronskian_conservation (2 * x) (-1) 1 x n
  have hneg : -(-1 : Int) = 1 := by decide
  rw [hneg, one_pow_eq_one, Int.one_mul] at h
  change wronskian (2 * x) (-1) 1 x n = x * x - 1
  rw [h]
  simp only [wronskian, linRec]
  have h2x : 2 * x * x = 2 * (x * x) := Int.mul_assoc 2 x x
  rw [Int.mul_one, h2x]
  omega

/-- **Corollary 2 (`cassini_fibonacci_corollary`):** `W_Fib(n) = (-1)^n * (-1)`. -/
theorem cassini_fibonacci_corollary (n : Nat) :
    wronskian 1 1 0 1 n = -(intPow (-1) n) := by
  have h := unified_discrete_wronskian_conservation 1 1 0 1 n
  have hw0 : wronskian 1 1 0 1 0 = -1 := by decide
  rw [hw0] at h
  omega

/-- **Corollary 3 (`lucas_wronskian_corollary`):** `W_Lucas(n) = 5 * (-1)^n`. -/
theorem lucas_wronskian_corollary (n : Nat) :
    wronskian 1 1 2 1 n = intPow (-1) n * 5 := by
  have h := unified_discrete_wronskian_conservation 1 1 2 1 n
  have hw0 : wronskian 1 1 2 1 0 = 5 := by decide
  rw [hw0] at h
  exact h

/-- **Corollary 4 (`pell_wronskian_corollary`):** `W_Pell(n) = -(-1)^n`. -/
theorem pell_wronskian_corollary (n : Nat) :
    wronskian 2 1 0 1 n = -(intPow (-1) n) := by
  have h := unified_discrete_wronskian_conservation 2 1 0 1 n
  have hw0 : wronskian 2 1 0 1 0 = -1 := by decide
  rw [hw0] at h
  omega

/-- **Corollary 5 (`jacobsthal_wronskian_corollary`):** `W_Jacobsthal(n) = -(-2)^n`. -/
theorem jacobsthal_wronskian_corollary (n : Nat) :
    wronskian 1 2 0 1 n = -(intPow (-2) n) := by
  have h := unified_discrete_wronskian_conservation 1 2 0 1 n
  have hw0 : wronskian 1 2 0 1 0 = -1 := by decide
  rw [hw0] at h
  omega

end UnifiedDiscreteWronskianAndChebyshevTuranTheory
