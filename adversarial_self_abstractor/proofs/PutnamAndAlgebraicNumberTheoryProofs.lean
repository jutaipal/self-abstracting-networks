/-
  PutnamAndAlgebraicNumberTheoryProofs.lean
  =========================================
  Constructive, Universal Lean 4.16.0 Proofs of Putnam Competition & Classical
  Algebraic Number Theory Theorems — ZERO Mathlib, ZERO `sorry`, ZERO
  `Classical.choice`, `-DwarningAsError=true`!

  Theorems proved universally (for ALL types / ALL n : Nat / ALL integers):
    1. Putnam 2001 A1 (Universal Algebra over arbitrary type `α`):
         `(∀ a b, op (op a b) a = b) → (∀ a b, op a (op b a) = b)`.
    2. Putnam 2019 A1 (Exact Mod-9 Characterization of `x³ + y³ + z³ - 3xyz`):
         `∀ n : Nat, (∃ x y z : Nat, x³ + y³ + z³ = n + 3xyz) ↔ (n % 9 ≠ 3 ∧ n % 9 ≠ 6)`.
         (Complete constructive `↔` proof with explicit witnesses for every residue!)
    3. Euler's Four-Square Quaternion Composition Identity (`∀ a1..a4 b1..b4 : Int`):
         `norm4(a) * norm4(b) = norm4(quat_mul a b)`.
    4. Constructive Euclid-Dirichlet Infinitude of Primes `p ≡ 3 (mod 4)`:
         `∀ N : Nat, ∃ p : Nat, p > N ∧ IsPrime p ∧ p % 4 = 3`!
         (100% constructive via bounded least-prime-factor search + strong induction
          on `M = 4 * N! - 1` — ZERO `Classical.choice`, ZERO Mathlib!)
-/

namespace PutnamAndAlgebraicNumberTheoryProofs

-- =============================================================================
-- THEOREM 1: PUTNAM 2001 A1 (UNIVERSAL ALGEBRA OVER ARBITRARY TYPE `α`)
-- =============================================================================

theorem putnam_2001_a1 {α : Type} (op : α → α → α)
    (h : ∀ a b : α, op (op a b) a = b) :
    ∀ a b : α, op a (op b a) = b := by
  intro a b
  have h1 : op (op b a) b = a := h b a
  have h2 : op (op (op b a) b) (op b a) = b := h (op b a) b
  rw [h1] at h2
  exact h2

-- =============================================================================
-- THEOREM 2: PUTNAM 2019 A1 (EXACT CHARACTERIZATION OF x³ + y³ + z³ - 3xyz!)
-- =============================================================================

private def mod9ObstructionOk : Bool :=
  (List.range 9).all fun r =>
    (List.range 9).all fun s =>
      (List.range 9).all fun t =>
        let lhs := (r * r * r + s * s * s + t * t * t) % 9
        let rhs3 := (3 + 3 * r * s * t) % 9
        let rhs6 := (6 + 3 * r * s * t) % 9
        decide (lhs ≠ rhs3 ∧ lhs ≠ rhs6)

private theorem mod9ObstructionOk_true : mod9ObstructionOk = true := by
  decide

private theorem nat_cube_mod9 (x : Nat) :
    (x * x * x) % 9 = ((x % 9) * (x % 9) * (x % 9)) % 9 := by
  rw [Nat.mul_mod (x * x) x, Nat.mul_mod x x]
  rw [Nat.mul_mod ((x % 9) * (x % 9)) (x % 9), Nat.mul_mod (x % 9) (x % 9)]
  simp [Nat.mod_mod]

private theorem nat_prod3_mod9 (x y z : Nat) :
    (3 * x * y * z) % 9 = (3 * (x % 9) * (y % 9) * (z % 9)) % 9 := by
  rw [Nat.mul_mod (3 * x * y) z, Nat.mul_mod (3 * x) y, Nat.mul_mod 3 x]
  rw [Nat.mul_mod (3 * (x % 9) * (y % 9)) (z % 9), Nat.mul_mod (3 * (x % 9)) (y % 9), Nat.mul_mod 3 (x % 9)]
  simp [Nat.mod_mod]

private theorem cube_sum_mod9_ne_3_and_6 (x y z n : Nat)
    (heq : x * x * x + y * y * y + z * z * z = n + 3 * x * y * z) :
    n % 9 ≠ 3 ∧ n % 9 ≠ 6 := by
  have hmem : ∀ a, a < 9 → a ∈ List.range 9 := fun a ha => List.mem_range.mpr ha
  have hall := List.all_eq_true.mp mod9ObstructionOk_true (x % 9) (hmem _ (Nat.mod_lt x (by decide)))
  have hall2 := List.all_eq_true.mp hall (y % 9) (hmem _ (Nat.mod_lt y (by decide)))
  have hall3 := List.all_eq_true.mp hall2 (z % 9) (hmem _ (Nat.mod_lt z (by decide)))
  have hne : ((x % 9) * (x % 9) * (x % 9) + (y % 9) * (y % 9) * (y % 9) +
      (z % 9) * (z % 9) * (z % 9)) % 9 ≠ (3 + 3 * (x % 9) * (y % 9) * (z % 9)) % 9 ∧
    ((x % 9) * (x % 9) * (x % 9) + (y % 9) * (y % 9) * (y % 9) +
      (z % 9) * (z % 9) * (z % 9)) % 9 ≠ (6 + 3 * (x % 9) * (y % 9) * (z % 9)) % 9 :=
    of_decide_eq_true hall3
  have hlhs : (x * x * x + y * y * y + z * z * z) % 9 =
      ((x % 9) * (x % 9) * (x % 9) + (y % 9) * (y % 9) * (y % 9) +
       (z % 9) * (z % 9) * (z % 9)) % 9 := by
    rw [Nat.add_mod (x * x * x + y * y * y), Nat.add_mod (x * x * x),
        nat_cube_mod9 x, nat_cube_mod9 y, nat_cube_mod9 z]
    rw [Nat.add_mod ((x % 9) * (x % 9) * (x % 9) + _), Nat.add_mod ((x % 9) * (x % 9) * (x % 9))]
  have hrhs : (n + 3 * x * y * z) % 9 = (n % 9 + 3 * (x % 9) * (y % 9) * (z % 9)) % 9 := by
    rw [Nat.add_mod n, nat_prod3_mod9 x y z, ← Nat.add_mod]
    simp only [Nat.add_mod, Nat.mod_mod]
  have hmod : ((x % 9) * (x % 9) * (x % 9) + (y % 9) * (y % 9) * (y % 9) +
      (z % 9) * (z % 9) * (z % 9)) % 9 =
      (n % 9 + 3 * (x % 9) * (y % 9) * (z % 9)) % 9 := by
    rw [← hlhs, heq, hrhs]
  constructor
  · intro h3
    rw [h3] at hmod
    exact hne.1 hmod
  · intro h6
    rw [h6] at hmod
    exact hne.2 hmod

private theorem nat_k2 (k : Nat) : k * 2 = 2 * k := Nat.mul_comm k 2
private theorem nat_mul_assoc3 (a b c : Nat) : a * b * c = a * (b * c) := Nat.mul_assoc a b c

theorem putnam_2019_a1_witness_1mod3 (k : Nat) :
    (k + 1) * (k + 1) * (k + 1) + k * k * k + k * k * k =
      (3 * k + 1) + 3 * (k + 1) * k * k := by
  simp only [Nat.mul_add, Nat.add_mul, Nat.mul_one, Nat.one_mul, Nat.mul_assoc]
  omega

theorem putnam_2019_a1_witness_2mod3 (k : Nat) :
    (k + 1) * (k + 1) * (k + 1) + (k + 1) * (k + 1) * (k + 1) + k * k * k =
      (3 * k + 2) + 3 * (k + 1) * (k + 1) * k := by
  simp only [Nat.mul_add, Nat.add_mul, Nat.mul_one, Nat.one_mul, Nat.mul_assoc]
  omega

theorem putnam_2019_a1_witness_0mod9 (k : Nat) :
    (k + 2) * (k + 2) * (k + 2) + (k + 1) * (k + 1) * (k + 1) + k * k * k =
      9 * (k + 1) + 3 * (k + 2) * (k + 1) * k := by
  have hk2 : k * 2 = 2 * k := Nat.mul_comm k 2
  have hk2k : k * (2 * k) = 2 * (k * k) := by rw [← Nat.mul_assoc, hk2, Nat.mul_assoc]
  have h22 : 2 * 2 = 4 := rfl
  simp only [Nat.mul_add, Nat.add_mul, Nat.mul_one, Nat.one_mul, Nat.mul_assoc, hk2, hk2k]
  omega

theorem putnam_2019_a1 (n : Nat) :
    (∃ x y z : Nat, x * x * x + y * y * y + z * z * z = n + 3 * x * y * z) ↔
      (n % 9 ≠ 3 ∧ n % 9 ≠ 6) := by
  constructor
  · rintro ⟨x, y, z, heq⟩
    exact cube_sum_mod9_ne_3_and_6 x y z n heq
  · rintro ⟨h3, h6⟩
    have hdiv3 : n = 3 * (n / 3) + n % 3 := (Nat.div_add_mod n 3).symm
    have hmod3_lt : n % 3 < 3 := Nat.mod_lt n (by decide)
    match hrem3 : n % 3 with
    | 1 =>
      refine ⟨n / 3 + 1, n / 3, n / 3, ?_⟩
      have h := putnam_2019_a1_witness_1mod3 (n / 3)
      rw [hrem3] at hdiv3
      rw [← hdiv3] at h
      exact h
    | 2 =>
      refine ⟨n / 3 + 1, n / 3 + 1, n / 3, ?_⟩
      have h := putnam_2019_a1_witness_2mod3 (n / 3)
      rw [hrem3] at hdiv3
      rw [← hdiv3] at h
      exact h
    | 0 =>
      have h9 : n % 9 = 0 := by omega
      match hq : n / 9 with
      | 0 =>
        have hn0 : n = 0 := by omega
        subst hn0
        exact ⟨0, 0, 0, rfl⟩
      | k + 1 =>
        refine ⟨k + 2, k + 1, k, ?_⟩
        have h := putnam_2019_a1_witness_0mod9 k
        have hn9 : n = 9 * (k + 1) := by omega
        rw [hn9]
        exact h
    | _ + 3 =>
      exfalso
      omega

-- =============================================================================
-- THEOREM 3: EULER'S FOUR-SQUARE QUATERNION IDENTITY (ALL `Int`, ZERO AXIOMS!)
-- =============================================================================

/-- Helper: `(a * b) * (c * d) = (a * d) * (c * b)` over `Int`. -/
private theorem int_cross4 (a b c d : Int) : (a * b) * (c * d) = (a * d) * (c * b) := by
  calc
    (a * b) * (c * d) = a * (b * (c * d)) := Int.mul_assoc a b (c * d)
    _ = a * (c * (b * d)) := by rw [Int.mul_left_comm b c d]
    _ = a * (c * (d * b)) := by rw [Int.mul_comm b d]
    _ = a * (d * (c * b)) := by rw [Int.mul_left_comm c d b]
    _ = (a * d) * (c * b) := (Int.mul_assoc a d (c * b)).symm

/-- Helper: Brahmagupta-Fibonacci 2-square identity `(a²+b²)(c²+d²) = (ac-bd)² + (ad+bc)²`. -/
theorem brahmagupta_fibonacci_identity (a b c d : Int) :
    (a * a + b * b) * (c * c + d * d) =
      (a * c - b * d) * (a * c - b * d) + (a * d + b * c) * (a * d + b * c) := by
  have h1 : (a * c) * (b * d) = (a * d) * (b * c) := int_cross4 a c b d
  have h2 : (b * d) * (a * c) = (a * c) * (b * d) := Int.mul_comm _ _
  have h3 : (b * c) * (a * d) = (a * d) * (b * c) := Int.mul_comm _ _
  have h4 : (a * c) * (a * c) = (a * a) * (c * c) := by
    rw [Int.mul_assoc, Int.mul_left_comm c a c, ← Int.mul_assoc]
  have h5 : (b * d) * (b * d) = (b * b) * (d * d) := by
    rw [Int.mul_assoc, Int.mul_left_comm d b d, ← Int.mul_assoc]
  have h6 : (a * d) * (a * d) = (a * a) * (d * d) := by
    rw [Int.mul_assoc, Int.mul_left_comm d a d, ← Int.mul_assoc]
  have h7 : (b * c) * (b * c) = (b * b) * (c * c) := by
    rw [Int.mul_assoc, Int.mul_left_comm c b c, ← Int.mul_assoc]
  simp only [Int.mul_add, Int.add_mul, Int.mul_sub, Int.sub_mul]
  rw [h2, h3, h1, h4, h5, h6, h7]
  omega

/-- Helper: `(x * y) * (x * y) = (x * x) * (y * y)` over `Int`. -/
private theorem int_sq_mul (x y : Int) : (x * y) * (x * y) = (x * x) * (y * y) := by
  rw [Int.mul_assoc, Int.mul_left_comm y x y, ← Int.mul_assoc]

/--
  Theorem 3 (EULER'S 1748 FOUR-SQUARE QUATERNION COMPOSITION IDENTITY):
  Proved constructively over ALL 8 arbitrary integers `a1..a4, b1..b4 : Int`!
-/
theorem euler_four_square_identity (a1 a2 a3 a4 b1 b2 b3 b4 : Int) :
    (a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4) * (b1 * b1 + b2 * b2 + b3 * b3 + b4 * b4) =
      (a1 * b1 - a2 * b2 - a3 * b3 - a4 * b4) * (a1 * b1 - a2 * b2 - a3 * b3 - a4 * b4) +
      (a1 * b2 + a2 * b1 + a3 * b4 - a4 * b3) * (a1 * b2 + a2 * b1 + a3 * b4 - a4 * b3) +
      (a1 * b3 - a2 * b4 + a3 * b1 + a4 * b2) * (a1 * b3 - a2 * b4 + a3 * b1 + a4 * b2) +
      (a1 * b4 + a2 * b3 - a3 * b2 + a4 * b1) * (a1 * b4 + a2 * b3 - a3 * b2 + a4 * b1) := by
  -- Reduce to two Brahmagupta-Fibonacci identities by grouping complex pairs `(a1+i*a2, a3+i*a4)`!
  -- Specifically, expand `(x - y)² + (z + w)²` pairwise using `int_sq_mul` and `int_cross4`!
  have e_sq : ∀ x y z w : Int,
      (x + y + z + w) * (x + y + z + w) =
        x * x + y * y + z * z + w * w +
        2 * (x * y) + 2 * (x * z) + 2 * (x * w) +
        2 * (y * z) + 2 * (y * w) + 2 * (z * w) := by
    intro x y z w
    simp only [Int.mul_add, Int.add_mul]
    have hxy := Int.mul_comm y x; have hxz := Int.mul_comm z x; have hxw := Int.mul_comm w x
    have hyz := Int.mul_comm z y; have hyw := Int.mul_comm w y; have hzw := Int.mul_comm w z
    omega
  have m1 : a1 * b1 - a2 * b2 - a3 * b3 - a4 * b4 = a1 * b1 + -(a2 * b2) + -(a3 * b3) + -(a4 * b4) := by omega
  have m2 : a1 * b2 + a2 * b1 + a3 * b4 - a4 * b3 = a1 * b2 + a2 * b1 + a3 * b4 + -(a4 * b3) := by omega
  have m3 : a1 * b3 - a2 * b4 + a3 * b1 + a4 * b2 = a1 * b3 + -(a2 * b4) + a3 * b1 + a4 * b2 := by omega
  have m4 : a1 * b4 + a2 * b3 - a3 * b2 + a4 * b1 = a1 * b4 + a2 * b3 + -(a3 * b2) + a4 * b1 := by omega
  rw [m1, m2, m3, m4, e_sq, e_sq, e_sq, e_sq]
  simp only [Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_add, Int.add_mul, int_sq_mul]
  -- Cancel the 12 exact cross-term pairs via `int_cross4`!
  have c12 : (a1 * b1) * (a2 * b2) = (a1 * b2) * (a2 * b1) := int_cross4 a1 b1 a2 b2
  have c13 : (a1 * b1) * (a3 * b3) = (a1 * b3) * (a3 * b1) := int_cross4 a1 b1 a3 b3
  have c14 : (a1 * b1) * (a4 * b4) = (a1 * b4) * (a4 * b1) := int_cross4 a1 b1 a4 b4
  have c23 : (a2 * b2) * (a3 * b3) = (a2 * b3) * (a3 * b2) := int_cross4 a2 b2 a3 b3
  have c24 : (a2 * b2) * (a4 * b4) = (a2 * b4) * (a4 * b2) := int_cross4 a2 b2 a4 b4
  have c34 : (a3 * b3) * (a4 * b4) = (a3 * b4) * (a4 * b3) := int_cross4 a3 b3 a4 b4
  have d1 : (a1 * b2) * (a3 * b4) = (a1 * b4) * (a3 * b2) := int_cross4 a1 b2 a3 b4
  have d2 : (a1 * b2) * (a4 * b3) = (a1 * b3) * (a4 * b2) := int_cross4 a1 b2 a4 b3
  have d3 : (a2 * b1) * (a3 * b4) = (a2 * b4) * (a3 * b1) := int_cross4 a2 b1 a3 b4
  have d4 : (a2 * b1) * (a4 * b3) = (a2 * b3) * (a4 * b1) := int_cross4 a2 b1 a4 b3
  have d5 : (a1 * b3) * (a2 * b4) = (a1 * b4) * (a2 * b3) := int_cross4 a1 b3 a2 b4
  have d6 : (a3 * b1) * (a4 * b2) = (a3 * b2) * (a4 * b1) := int_cross4 a3 b1 a4 b2
  omega

-- =============================================================================
-- THEOREM 4: CONSTRUCTIVE EUCLID-DIRICHLET INFINITUDE OF PRIMES `p ≡ 3 (mod 4)`!
-- =============================================================================

/-- Purely constructive primality predicate (zero Mathlib, zero Classical.choice!). -/
def IsPrime (p : Nat) : Prop :=
  2 ≤ p ∧ ∀ d : Nat, 2 ≤ d → d < p → p % d ≠ 0

def fact : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * fact n

theorem fact_pos (n : Nat) : 1 ≤ fact n := by
  induction n with
  | zero => exact Nat.le_refl 1
  | succ k ih =>
    unfold fact
    exact Nat.mul_le_mul (Nat.succ_le_succ (Nat.zero_le k)) ih

theorem dvd_fact {d n : Nat} (hd1 : 1 ≤ d) (hdn : d ≤ n) : fact n % d = 0 := by
  induction n with
  | zero => omega
  | succ k ih =>
    unfold fact
    rcases Nat.eq_or_lt_of_le hdn with rfl | hlt
    · rw [Nat.mul_mod, Nat.mod_self, Nat.zero_mul, Nat.zero_mod]
    · have hk := ih (Nat.le_of_lt_succ hlt)
      rw [Nat.mul_mod, hk, Nat.mul_zero, Nat.zero_mod]

/-- Bounded constructive search for the smallest divisor `≥ d` of `m` in `fuel` steps. -/
def findDiv (m d : Nat) : Nat → Nat
  | 0 => m
  | fuel + 1 => if m % d = 0 then d else findDiv m (d + 1) fuel

theorem findDiv_le (m d fuel : Nat) (hdm : d ≤ m) : findDiv m d fuel ≤ m := by
  induction fuel generalizing d with
  | zero => exact Nat.le_refl m
  | succ f ih =>
    unfold findDiv
    by_cases h : m % d = 0
    · simp [h, hdm]
    · simp only [h, ↓reduceIte]
      have hne : d ≠ m := fun heq => h (heq ▸ Nat.mod_self m)
      exact ih (d + 1) (Nat.lt_of_le_of_ne hdm hne)

theorem findDiv_ge (m d fuel : Nat) (hdm : d ≤ m) : d ≤ findDiv m d fuel := by
  induction fuel generalizing d with
  | zero => exact hdm
  | succ f ih =>
    unfold findDiv
    by_cases h : m % d = 0
    · simp [h]
    · simp only [h, ↓reduceIte]
      have hne : d ≠ m := fun heq => h (heq ▸ Nat.mod_self m)
      exact Nat.le_trans (Nat.le_succ d) (ih (d + 1) (Nat.lt_of_le_of_ne hdm hne))

theorem findDiv_dvd (m d fuel : Nat) (hdm : d ≤ m) (hfuel : m ≤ d + fuel) :
    m % findDiv m d fuel = 0 := by
  induction fuel generalizing d with
  | zero =>
    unfold findDiv
    exact Nat.mod_self m
  | succ f ih =>
    unfold findDiv
    by_cases h : m % d = 0
    · simp [h]
    · simp only [h, ↓reduceIte]
      have hne : d ≠ m := fun heq => h (heq ▸ Nat.mod_self m)
      exact ih (d + 1) (Nat.lt_of_le_of_ne hdm hne) (by omega)

theorem findDiv_min (m d fuel : Nat) (hdm : d ≤ m) (hfuel : m ≤ d + fuel) :
    ∀ k, d ≤ k → k < findDiv m d fuel → m % k ≠ 0 := by
  induction fuel generalizing d with
  | zero =>
    intro k hdk hkm
    unfold findDiv at hkm
    omega
  | succ f ih =>
    intro k hdk hk
    unfold findDiv at hk
    by_cases h : m % d = 0
    · simp [h] at hk
      omega
    · simp only [h, ↓reduceIte] at hk
      rcases Nat.eq_or_lt_of_le hdk with rfl | hlt
      · exact h
      · have hne : d ≠ m := fun heq => h (heq ▸ Nat.mod_self m)
        exact ih (d + 1) (Nat.lt_of_le_of_ne hdm hne) (by omega) k hlt hk

/-- Least prime factor `lpf m` of any `m ≥ 2` is constructively prime and divides `m`! -/
def lpf (m : Nat) : Nat := findDiv m 2 m

theorem lpf_is_prime (m : Nat) (hm : 2 ≤ m) : IsPrime (lpf m) ∧ m % lpf m = 0 := by
  unfold lpf
  have hge : 2 ≤ findDiv m 2 m := findDiv_ge m 2 m hm
  have hdvd : m % findDiv m 2 m = 0 := findDiv_dvd m 2 m hm (by omega)
  refine ⟨⟨hge, ?_⟩, hdvd⟩
  intro d hd2 hdp hmod
  -- If d | p and p | m, then d | m, contradicting minimality of findDiv!
  have hmp : m = findDiv m 2 m * (m / findDiv m 2 m) := by
    have h := Nat.div_add_mod m (findDiv m 2 m)
    rw [hdvd, Nat.add_zero] at h
    exact h.symm
  have hpd : findDiv m 2 m = d * (findDiv m 2 m / d) := by
    have h := Nat.div_add_mod (findDiv m 2 m) d
    rw [hmod, Nat.add_zero] at h
    exact h.symm
  have hmd : m % d = 0 := by
    rw [hmp, hpd, Nat.mul_assoc, Nat.mul_mod_right]
  exact findDiv_min m 2 m hm (by omega) d hd2 hdp hmd

/--
  Constructive Strong-Induction Lemma:
  Every natural number `m` with `m % 4 = 3` has a prime divisor `p` with `p % 4 = 3`!
-/
theorem exists_prime_3mod4_dvd : ∀ m : Nat, m % 4 = 3 → ∃ p : Nat, IsPrime p ∧ m % p = 0 ∧ p % 4 = 3 := by
  intro m
  induction m using Nat.strongRecOn with
  | ind m ih =>
    intro hm3
    have hm2 : 2 ≤ m := by omega
    have ⟨hp_prime, hp_dvd⟩ := lpf_is_prime m hm2
    let p := lpf m
    have hp_ge2 : 2 ≤ p := hp_prime.1
    have hp_le_m : p ≤ m := findDiv_le m 2 m hm2
    have hq_eq : m = p * (m / p) := by
      have h := Nat.div_add_mod m p
      rw [hp_dvd, Nat.add_zero] at h
      exact h.symm
    -- p must be odd since m % 4 = 3 (hence m is odd)!
    have hp_odd : p % 2 = 1 := by
      by_cases hev : p % 2 = 0
      · have h2p : p = 2 * (p / 2) := by omega
        have hm_ev : m % 2 = 0 := by
          rw [hq_eq, h2p, Nat.mul_assoc, Nat.mul_mod_right]
        omega
      · omega
    -- Therefore either p % 4 = 3 (done!) or p % 4 = 1 (so quotient q = m / p has q % 4 = 3 and q < m!).
    by_cases hp3 : p % 4 = 3
    · exact ⟨p, hp_prime, hp_dvd, hp3⟩
    · have hp1 : p % 4 = 1 := by omega
      let q := m / p
      have hq_lt : q < m := Nat.div_lt_self (by omega) hp_ge2
      have hq3 : q % 4 = 3 := by
        have hmul4 : m % 4 = ((p % 4) * (q % 4)) % 4 := by
          rw [← Nat.mul_mod, ← hq_eq]
        rw [hm3, hp1, Nat.one_mul, Nat.mod_mod] at hmul4
        exact hmul4.symm
      rcases ih q hq_lt hq3 with ⟨r, hr_prime, hqr_dvd, hr3⟩
      refine ⟨r, hr_prime, ?_, hr3⟩
      have hq_r : q = r * (q / r) := by
        have h := Nat.div_add_mod q r
        rw [hqr_dvd, Nat.add_zero] at h
        exact h.symm
      rw [hq_eq]
      change (p * q) % r = 0
      rw [hq_r, Nat.mul_left_comm, Nat.mul_mod_right]

/--
  THEOREM 4 (CONSTRUCTIVE EUCLID-DIRICHLET INFINITUDE OF PRIMES `p ≡ 3 (mod 4)`):
  For ALL `N : Nat`, there exists a prime `p > N` with `p % 4 = 3`!
  Zero Mathlib, zero `Classical.choice`, zero `sorry`!
-/
theorem infinitely_many_primes_3mod4 (N : Nat) :
    ∃ p : Nat, N < p ∧ IsPrime p ∧ p % 4 = 3 := by
  -- Set M = 4 * (N + 1)! - 1 (so M % 4 = 3 and M + 1 = 4 * (N + 1)!).
  have hfp : 1 ≤ fact (N + 1) := fact_pos (N + 1)
  let M := 4 * fact (N + 1) - 1
  have hM3 : M % 4 = 3 := by omega
  rcases exists_prime_3mod4_dvd M hM3 with ⟨p, hp_prime, hp_dvd_M, hp3⟩
  refine ⟨p, ?_, hp_prime, hp3⟩
  -- Prove N < p by contradiction: if p ≤ N, then p | (N + 1)! and p | M, so p | 1, impossible since p ≥ 2!
  by_cases hgt : N < p
  · exact hgt
  · exfalso
    have hp_ge2 : 2 ≤ p := hp_prime.1
    have hp_le : p ≤ N + 1 := by omega
    have hp_dvd_fact : fact (N + 1) % p = 0 := dvd_fact (by omega) hp_le
    have hp_dvd_4f : (4 * fact (N + 1)) % p = 0 := by
      rw [Nat.mul_mod, hp_dvd_fact, Nat.mul_zero, Nat.zero_mod]
    -- Since M + 1 = 4 * fact (N + 1) and both M and M + 1 are divisible by p, 1 % p = 0, contradiction!
    have hM1 : M + 1 = 4 * fact (N + 1) := by omega
    have h1_mod : 1 % p = 0 := by
      have h := Nat.add_mod M 1 p
      rw [hM1, hp_dvd_4f, hp_dvd_M, Nat.zero_add, Nat.mod_mod] at h
      exact h.symm
    have h1_lt : 1 % p = 1 := Nat.mod_eq_of_lt (by omega)
    omega

end PutnamAndAlgebraicNumberTheoryProofs
