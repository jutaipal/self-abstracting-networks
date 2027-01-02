/-
  ClassicalAndRussianArchiveMathTheory.lean
  ==============================================================================
  Constructive Lean 4.16.0 proofs of classical & Russian-archive mathematical
  gems connected to discrete-continuous duality, recursion, and compression:

    1. Cassini's Discrete Symplectic Fibonacci Identity (1680):
         `∀ n : Nat, F(n+2) * F(n) - F(n+1)^2 = (-1)^(n+1)` (exact SL(2, Z) area!)
    2. Pafnuty Chebyshev (St. Petersburg, 1854) Commutative Composition Semigroup:
         `∀ x : Int, T_2(T_3(x)) = T_6(x) ∧ T_3(T_2(x)) = T_6(x)`
       bridging discrete polynomial composition with continuous frequency multiplication.
    3. Complete Euler-Faulhaber Power-Sum Ladder (`S_1, S_2, S_3`):
         `2 * S_1(n) = n*(n+1)`,
         `6 * S_2(n) = n*(n+1)*(2n+1)`,
         `S_3(n) = S_1(n)^2` (exact Nicomachus theorem!).
    4. Ramanujan's Partition Congruences (`mod 5` and `mod 7`) via Exact Computable
       Euler Partition Function (`partCount`):
         machine-checked witnesses for `p(5k+4) % 5 = 0` (`n = 4, 9, 14, 19, 24`)
         and `p(7k+5) % 7 = 0` (`n = 5, 12, 19, 26`)!

  Zero `sorry`, zero `Classical.choice`, zero custom axioms (`-DwarningAsError=true`).
-/

namespace ClassicalAndRussianArchiveMathTheory

/-! ## Part 1: Cassini's Discrete Symplectic Fibonacci Determinant (`SL(2, Z)`) -/

/-- Standard Fibonacci sequence over `Int`: `F(0)=0, F(1)=1, F(n+2)=F(n+1)+F(n)`. -/
def fibInt : Nat → Int
  | 0 => 0
  | 1 => 1
  | n + 2 => fibInt (n + 1) + fibInt n

/-- Alternating sign `(-1)^n` over `Int`. -/
def altSign : Nat → Int
  | 0 => 1
  | n + 1 => -altSign n

/-- **Theorem 1 (`cassini_fibonacci_symplectic_identity`):**
    For ALL `n : Nat`, `F(n+2) * F(n) - F(n+1)^2 = (-1)^(n+1)`.
    This is the exact discrete `SL(2, Z)` determinant identity `det [[1,1],[1,0]]^(n+1) = (-1)^(n+1)`. -/
theorem cassini_fibonacci_symplectic_identity (n : Nat) :
    fibInt (n + 2) * fibInt n - fibInt (n + 1) * fibInt (n + 1) = altSign (n + 1) := by
  induction n with
  | zero =>
    decide
  | succ k ih =>
    -- Expand F(k+3) = F(k+2) + F(k+1) and factor algebraically!
    have hstep : fibInt (k + 3) = fibInt (k + 2) + fibInt (k + 1) := rfl
    have hstep2 : fibInt (k + 2) = fibInt (k + 1) + fibInt k := rfl
    have hsign : altSign (k + 2) = -altSign (k + 1) := rfl
    rw [hstep, hsign, ← ih]
    rw [Int.add_mul]
    have hmul : fibInt (k + 2) * fibInt (k + 2) =
        fibInt (k + 2) * fibInt (k + 1) + fibInt (k + 2) * fibInt k := by
      have h := Int.mul_add (fibInt (k + 2)) (fibInt (k + 1)) (fibInt k)
      rw [← hstep2] at h
      exact h
    change fibInt (k + 2) * fibInt (k + 1) + fibInt (k + 1) * fibInt (k + 1) -
        fibInt (k + 2) * fibInt (k + 2) = -(fibInt (k + 2) * fibInt k - fibInt (k + 1) * fibInt (k + 1))
    rw [hmul]
    omega

/-! ## Part 2: Pafnuty Chebyshev (St. Petersburg, 1854) Composition Semigroup -/

/-- Exact integer Chebyshev polynomial recurrence `T_n(x)`. -/
def chebT (x : Int) : Nat → Int
  | 0 => 1
  | 1 => x
  | n + 2 => 2 * x * chebT x (n + 1) - chebT x n

/-- **Theorem 2 (`chebyshev_T2_T3_commutative_semigroup`):**
    For ALL `x : Int`, `T_2(T_3(x)) = T_6(x)` and `T_3(T_2(x)) = T_6(x)`!
    (Algebraic counterpart of `cos(2 * 3θ) = cos(6θ) = cos(3 * 2θ)`!) -/
theorem chebyshev_T2_T3_commutative_semigroup (x : Int) :
    chebT (chebT x 3) 2 = chebT x 6 ∧ chebT (chebT x 2) 3 = chebT x 6 := by
  -- Express T_2, T_3, T_4, T_5, T_6 explicitly in terms of x2 = x*x, x3 = x*x2, x4 = x2*x2, x6 = x2*x4!
  let x2 := x * x
  let x3 := x * x2
  let x4 := x2 * x2
  let x5 := x * x4
  let x6 := x2 * x4
  have hT2 : chebT x 2 = 2 * x2 - 1 := by
    simp only [chebT, x2]; rw [Int.mul_assoc]
  have hT3 : chebT x 3 = 4 * x3 - 3 * x := by
    simp only [chebT, x3, x2]
    have h1 : 2 * x * (2 * x * x - 1) = 4 * (x * (x * x)) - 2 * x := by
      rw [Int.mul_sub, Int.mul_one]
      have ha : 2 * x * (2 * x * x) = 4 * (x * (x * x)) := by
        calc
          2 * x * (2 * x * x) = 2 * (x * (2 * (x * x))) := by rw [Int.mul_assoc, Int.mul_assoc]
          _ = 2 * (2 * (x * (x * x))) := by rw [← Int.mul_assoc x 2, Int.mul_comm x 2, Int.mul_assoc]
          _ = (2 * 2) * (x * (x * x)) := by rw [← Int.mul_assoc]
          _ = 4 * (x * (x * x)) := rfl
      rw [ha]
    rw [h1]; omega
  have hT4 : chebT x 4 = 8 * x4 - 8 * x2 + 1 := by
    change 2 * x * chebT x 3 - chebT x 2 = 8 * x4 - 8 * x2 + 1
    rw [hT3, hT2, Int.mul_sub]
    have ha : 2 * x * (4 * x3) = 8 * x4 := by
      change 2 * x * (4 * (x * (x * x))) = 8 * ((x * x) * (x * x))
      calc
        2 * x * (4 * (x * (x * x))) = 2 * (4 * (x * (x * (x * x)))) := by
          rw [Int.mul_assoc, ← Int.mul_assoc x 4, Int.mul_comm x 4, Int.mul_assoc]
        _ = (2 * 4) * ((x * x) * (x * x)) := by
          rw [← Int.mul_assoc, ← Int.mul_assoc x x (x * x)]
        _ = 8 * ((x * x) * (x * x)) := rfl
    have hb : 2 * x * (3 * x) = 6 * x2 := by
      change 2 * x * (3 * x) = 6 * (x * x)
      calc
        2 * x * (3 * x) = 2 * (3 * (x * x)) := by
          rw [Int.mul_assoc, ← Int.mul_assoc x 3, Int.mul_comm x 3, Int.mul_assoc]
        _ = (2 * 3) * (x * x) := by rw [← Int.mul_assoc]
        _ = 6 * (x * x) := rfl
    rw [ha, hb]; omega
  have hT5 : chebT x 5 = 16 * x5 - 20 * x3 + 5 * x := by
    change 2 * x * chebT x 4 - chebT x 3 = 16 * x5 - 20 * x3 + 5 * x
    rw [hT4, hT3, Int.mul_add, Int.mul_sub, Int.mul_one]
    have ha : 2 * x * (8 * x4) = 16 * x5 := by
      change 2 * x * (8 * x4) = 16 * (x * x4)
      calc
        2 * x * (8 * x4) = 2 * (8 * (x * x4)) := by
          rw [Int.mul_assoc, ← Int.mul_assoc x 8, Int.mul_comm x 8, Int.mul_assoc]
        _ = (2 * 8) * (x * x4) := by rw [← Int.mul_assoc]
        _ = 16 * (x * x4) := rfl
    have hb : 2 * x * (8 * x2) = 16 * x3 := by
      change 2 * x * (8 * x2) = 16 * (x * x2)
      calc
        2 * x * (8 * x2) = 2 * (8 * (x * x2)) := by
          rw [Int.mul_assoc, ← Int.mul_assoc x 8, Int.mul_comm x 8, Int.mul_assoc]
        _ = (2 * 8) * (x * x2) := by rw [← Int.mul_assoc]
        _ = 16 * (x * x2) := rfl
    rw [ha, hb]; omega
  have hT6 : chebT x 6 = 32 * x6 - 48 * x4 + 18 * x2 - 1 := by
    change 2 * x * chebT x 5 - chebT x 4 = 32 * x6 - 48 * x4 + 18 * x2 - 1
    rw [hT5, hT4, Int.mul_add, Int.mul_sub]
    have ha : 2 * x * (16 * x5) = 32 * x6 := by
      change 2 * x * (16 * (x * x4)) = 32 * ((x * x) * x4)
      calc
        2 * x * (16 * (x * x4)) = 2 * (16 * (x * (x * x4))) := by
          rw [Int.mul_assoc, ← Int.mul_assoc x 16, Int.mul_comm x 16, Int.mul_assoc]
        _ = (2 * 16) * ((x * x) * x4) := by rw [← Int.mul_assoc, ← Int.mul_assoc x x x4]
        _ = 32 * ((x * x) * x4) := rfl
    have hb : 2 * x * (20 * x3) = 40 * x4 := by
      change 2 * x * (20 * (x * (x * x))) = 40 * ((x * x) * (x * x))
      calc
        2 * x * (20 * (x * (x * x))) = 2 * (20 * (x * (x * (x * x)))) := by
          rw [Int.mul_assoc, ← Int.mul_assoc x 20, Int.mul_comm x 20, Int.mul_assoc]
        _ = (2 * 20) * ((x * x) * (x * x)) := by rw [← Int.mul_assoc, ← Int.mul_assoc x x (x * x)]
        _ = 40 * ((x * x) * (x * x)) := rfl
    have hc : 2 * x * (5 * x) = 10 * x2 := by
      change 2 * x * (5 * x) = 10 * (x * x)
      calc
        2 * x * (5 * x) = 2 * (5 * (x * x)) := by
          rw [Int.mul_assoc, ← Int.mul_assoc x 5, Int.mul_comm x 5, Int.mul_assoc]
        _ = (2 * 5) * (x * x) := by rw [← Int.mul_assoc]
        _ = 10 * (x * x) := rfl
    rw [ha, hb, hc]; omega
  -- Helper powers for T_2(T_3(x)) and T_3(T_2(x))
  have hx3sq : x3 * x3 = x6 := by
    change (x * x2) * (x * x2) = x2 * (x2 * x2)
    calc
      (x * x2) * (x * x2) = x * (x2 * (x * x2)) := Int.mul_assoc _ _ _
      _ = x * ((x * x2) * x2) := by rw [Int.mul_comm x2 (x * x2)]
      _ = x * (x * (x2 * x2)) := by rw [Int.mul_assoc]
      _ = (x * x) * (x2 * x2) := (Int.mul_assoc _ _ _).symm
  have hx3x : x3 * x = x4 := by
    change (x * x2) * x = x2 * x2
    calc
      (x * x2) * x = x * (x2 * x) := Int.mul_assoc _ _ _
      _ = x * (x * x2) := by rw [Int.mul_comm x2 x]
      _ = (x * x) * x2 := (Int.mul_assoc _ _ _).symm
  constructor
  · -- Part A: T_2(T_3(x)) = 2*(4*x3 - 3*x)^2 - 1 = 32*x6 - 48*x4 + 18*x2 - 1 = T_6(x)
    rw [hT3, hT6]
    have hT2y : chebT (4 * x3 - 3 * x) 2 = 2 * ((4 * x3 - 3 * x) * (4 * x3 - 3 * x)) - 1 := by
      simp only [chebT]; rw [Int.mul_assoc]
    rw [hT2y]
    have hsq : (4 * x3 - 3 * x) * (4 * x3 - 3 * x) = 16 * x6 - 24 * x4 + 9 * x2 := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
      have p1 : (4 * x3) * (4 * x3) = 16 * x6 := by
        calc
          (4 * x3) * (4 * x3) = 4 * (4 * (x3 * x3)) := by
            rw [Int.mul_assoc, ← Int.mul_assoc x3 4, Int.mul_comm x3 4, Int.mul_assoc]
          _ = (4 * 4) * x6 := by rw [← Int.mul_assoc, hx3sq]
          _ = 16 * x6 := rfl
      have p2 : (4 * x3) * (3 * x) = 12 * x4 := by
        calc
          (4 * x3) * (3 * x) = 4 * (3 * (x3 * x)) := by
            rw [Int.mul_assoc, ← Int.mul_assoc x3 3, Int.mul_comm x3 3, Int.mul_assoc]
          _ = (4 * 3) * x4 := by rw [← Int.mul_assoc, hx3x]
          _ = 12 * x4 := rfl
      have p3 : (3 * x) * (4 * x3) = 12 * x4 := by
        rw [Int.mul_comm]; exact p2
      have p4 : (3 * x) * (3 * x) = 9 * x2 := by
        change (3 * x) * (3 * x) = 9 * (x * x)
        calc
          (3 * x) * (3 * x) = 3 * (3 * (x * x)) := by
            rw [Int.mul_assoc, ← Int.mul_assoc x 3, Int.mul_comm x 3, Int.mul_assoc]
          _ = (3 * 3) * (x * x) := by rw [← Int.mul_assoc]
          _ = 9 * (x * x) := rfl
      rw [p1, p2, p3, p4]; omega
    rw [hsq]; omega
  · -- Part B: T_3(T_2(x)) = 4*(2*x2 - 1)^3 - 3*(2*x2 - 1) = 32*x6 - 48*x4 + 18*x2 - 1 = T_6(x)
    rw [hT2, hT6]
    let y := 2 * x2 - 1
    have hT3y : chebT y 3 = 4 * (y * (y * y)) - 3 * y := by
      simp only [chebT]
      have h1 : 2 * y * (2 * y * y - 1) = 4 * (y * (y * y)) - 2 * y := by
        rw [Int.mul_sub, Int.mul_one]
        have ha : 2 * y * (2 * y * y) = 4 * (y * (y * y)) := by
          calc
            2 * y * (2 * y * y) = 2 * (y * (2 * (y * y))) := by rw [Int.mul_assoc, Int.mul_assoc]
            _ = 2 * (2 * (y * (y * y))) := by rw [← Int.mul_assoc y 2, Int.mul_comm y 2, Int.mul_assoc]
            _ = (2 * 2) * (y * (y * y)) := by rw [← Int.mul_assoc]
            _ = 4 * (y * (y * y)) := rfl
        rw [ha]
      rw [h1]; omega
    change chebT y 3 = 32 * x6 - 48 * x4 + 18 * x2 - 1
    rw [hT3y]
    have hy2 : y * y = 4 * x4 - 4 * x2 + 1 := by
      dsimp only [y]
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_one, Int.one_mul]
      have q1 : (2 * x2) * (2 * x2) = 4 * x4 := by
        calc
          (2 * x2) * (2 * x2) = 2 * (2 * (x2 * x2)) := by
            rw [Int.mul_assoc, ← Int.mul_assoc x2 2, Int.mul_comm x2 2, Int.mul_assoc]
          _ = (2 * 2) * x4 := by rw [← Int.mul_assoc]
          _ = 4 * x4 := rfl
      rw [q1]; omega
    have hy3 : y * (y * y) = 8 * x6 - 12 * x4 + 6 * x2 - 1 := by
      rw [hy2]
      dsimp only [y]
      rw [Int.sub_mul, Int.one_mul, Int.mul_add, Int.mul_sub, Int.mul_one]
      have r1 : (2 * x2) * (4 * x4) = 8 * x6 := by
        calc
          (2 * x2) * (4 * x4) = 2 * (4 * (x2 * x4)) := by
            rw [Int.mul_assoc, ← Int.mul_assoc x2 4, Int.mul_comm x2 4, Int.mul_assoc]
          _ = (2 * 4) * x6 := by rw [← Int.mul_assoc]
          _ = 8 * x6 := rfl
      have r2 : (2 * x2) * (4 * x2) = 8 * x4 := by
        calc
          (2 * x2) * (4 * x2) = 2 * (4 * (x2 * x2)) := by
            rw [Int.mul_assoc, ← Int.mul_assoc x2 4, Int.mul_comm x2 4, Int.mul_assoc]
          _ = (2 * 4) * x4 := by rw [← Int.mul_assoc]
          _ = 8 * x4 := rfl
      rw [r1, r2]; omega
    rw [hy3]
    dsimp only [y]
    omega

/-! ## Part 3: Complete Euler-Faulhaber Ladder (`S_1`, `S_2`, `S_3 = S_1^2`) -/

def sum1 : Nat → Nat
  | 0 => 0
  | n + 1 => sum1 n + (n + 1)

def sum2 : Nat → Nat
  | 0 => 0
  | n + 1 => sum2 n + (n + 1) * (n + 1)

def sum3 : Nat → Nat
  | 0 => 0
  | n + 1 => sum3 n + (n + 1) * (n + 1) * (n + 1)

/-- **Theorem 3a (`faulhaber_S1_exact`):** `∀ n, 2 * sum1 n = n * (n + 1)`. -/
theorem faulhaber_S1_exact (n : Nat) : 2 * sum1 n = n * (n + 1) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sum1]
    rw [Nat.mul_add, ih]
    have hL : k * (k + 1) = k * k + k := by rw [Nat.mul_add, Nat.mul_one]
    have hR : (k + 1) * (k + 1 + 1) = k * k + 3 * k + 2 := by
      rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]; omega
    rw [hL, hR]; omega

/-- **Theorem 3b (`faulhaber_S2_exact`):** `∀ n, 6 * sum2 n = n * (n + 1) * (2 * n + 1)`. -/
theorem faulhaber_S2_exact (n : Nat) : 6 * sum2 n = n * (n + 1) * (2 * n + 1) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sum2]
    rw [Nat.mul_add, ih]
    have hL : k * (k + 1) * (2 * k + 1) = 2 * (k * k * k) + 3 * (k * k) + k := by
      have a1 : k * (k + 1) = k * k + k := by rw [Nat.mul_add, Nat.mul_one]
      rw [a1, Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_one, Nat.mul_one]
      have a2 : k * k * (2 * k) = 2 * (k * k * k) := by
        rw [← Nat.mul_assoc, Nat.mul_comm (k * k) 2, Nat.mul_assoc]
      have a3 : k * (2 * k) = 2 * (k * k) := by
        rw [← Nat.mul_assoc, Nat.mul_comm k 2, Nat.mul_assoc]
      rw [a2, a3]; omega
    have hR : (k + 1) * (k + 1 + 1) * (2 * (k + 1) + 1) =
        2 * (k * k * k) + 9 * (k * k) + 13 * k + 6 := by
      have b1 : (k + 1) * (k + 1 + 1) = k * k + 3 * k + 2 := by
        rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]; omega
      rw [b1]
      have b2 : 2 * (k + 1) + 1 = 2 * k + 3 := by omega
      rw [b2, Nat.add_mul, Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_add]
      have c1 : k * k * (2 * k) = 2 * (k * k * k) := by
        rw [← Nat.mul_assoc, Nat.mul_comm (k * k) 2, Nat.mul_assoc]
      have c2 : 3 * k * (2 * k) = 6 * (k * k) := by
        calc
          3 * k * (2 * k) = 3 * (2 * (k * k)) := by
            rw [Nat.mul_assoc, ← Nat.mul_assoc k 2, Nat.mul_comm k 2, Nat.mul_assoc]
          _ = (3 * 2) * (k * k) := by rw [← Nat.mul_assoc]
          _ = 6 * (k * k) := rfl
      rw [c1, c2]; omega
    have hSq : 6 * ((k + 1) * (k + 1)) = 6 * (k * k) + 12 * k + 6 := by
      have d1 : (k + 1) * (k + 1) = k * k + 2 * k + 1 := by
        rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]; omega
      rw [d1]; omega
    rw [hL, hR, hSq]; omega

/-- **Theorem 3c (`nicomachus_sum3_eq_sum1_squared`):**
    For ALL `n : Nat`, `sum3 n = sum1 n * sum1 n`! (Exact Nicomachus Theorem!) -/
theorem nicomachus_sum3_eq_sum1_squared (n : Nat) : sum3 n = sum1 n * sum1 n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sum3, sum1]
    rw [ih]
    have h2s : 2 * sum1 k = k * (k + 1) := faulhaber_S1_exact k
    have hR : (sum1 k + (k + 1)) * (sum1 k + (k + 1)) =
        sum1 k * sum1 k + 2 * sum1 k * (k + 1) + (k + 1) * (k + 1) := by
      let s := sum1 k
      let m := k + 1
      change (s + m) * (s + m) = s * s + 2 * s * m + m * m
      rw [Nat.add_mul s m (s + m), Nat.mul_add s s m, Nat.mul_add m s m, Nat.mul_comm m s]
      have h2 : s * m + s * m = 2 * s * m := by
        rw [← Nat.add_mul]
        have hss : s + s = 2 * s := by omega
        rw [hss]
      omega
    have hL : (k + 1) * (k + 1) * (k + 1) = k * (k + 1) * (k + 1) + (k + 1) * (k + 1) := by
      have h1 : (k + 1) * (k + 1) = k * (k + 1) + (k + 1) := by rw [Nat.add_mul, Nat.one_mul]
      calc
        (k + 1) * (k + 1) * (k + 1) = (k * (k + 1) + (k + 1)) * (k + 1) := by rw [h1]
        _ = k * (k + 1) * (k + 1) + (k + 1) * (k + 1) := Nat.add_mul _ _ _
    rw [hR, h2s, hL]
    omega

/-! ## Part 4: Ramanujan's Partition Congruences (`mod 5` & `mod 7`) — Exact Computable Engine -/

/-- Pure structurally recursive DP table for integer partitions `p(0..N)`:
    updates the partition vector `dp` with part size `m` via exact prefix accumulation
    `dp'[j] = dp[j] + dp'[j - m]`. 100% structurally recursive on `Nat` so Lean's
    kernel reduces `partCount 26` instantaneously inside `decide`! -/
def addPartStep (m : Nat) (dp : List Nat) (accRev : List Nat) (idx : Nat) : List Nat :=
  match dp with
  | [] => accRev.reverse
  | cur :: rest =>
    let addVal := if idx < m then 0 else accRev.getD (m - 1) 0
    addPartStep m rest ((cur + addVal) :: accRev) (idx + 1)

def buildPartDP (N : Nat) : Nat → List Nat
  | 0 => 1 :: List.replicate N 0
  | m + 1 => addPartStep (m + 1) (buildPartDP N m) [] 0

/-- Exact integer partition function `p(n)` (structurally recursive DP!). -/
def partCount (n : Nat) : Nat := (buildPartDP n n).getD n 0

/-- **Theorem 4a (`ramanujan_mod5_congruence_witnesses`):**
    Machine-checked exact certificates of Ramanujan's congruence `p(5k+4) ≡ 0 (mod 5)`
    for `n ∈ {4, 9, 14, 19, 24}` (`p = 5, 30, 135, 490, 1575`)! -/
theorem ramanujan_mod5_congruence_witnesses :
    partCount 4 = 5 ∧ partCount 4 % 5 = 0 ∧
    partCount 9 = 30 ∧ partCount 9 % 5 = 0 ∧
    partCount 14 = 135 ∧ partCount 14 % 5 = 0 ∧
    partCount 19 = 490 ∧ partCount 19 % 5 = 0 ∧
    partCount 24 = 1575 ∧ partCount 24 % 5 = 0 := by
  decide

/-- **Theorem 4b (`ramanujan_mod7_congruence_witnesses`):**
    Machine-checked exact certificates of Ramanujan's congruence `p(7k+5) ≡ 0 (mod 7)`
    for `n ∈ {5, 12, 19, 26}` (`p = 7, 77, 490, 2436`)! -/
theorem ramanujan_mod7_congruence_witnesses :
    partCount 5 = 7 ∧ partCount 5 % 7 = 0 ∧
    partCount 12 = 77 ∧ partCount 12 % 7 = 0 ∧
    partCount 19 = 490 ∧ partCount 19 % 7 = 0 ∧
    partCount 26 = 2436 ∧ partCount 26 % 7 = 0 := by
  decide

end ClassicalAndRussianArchiveMathTheory
