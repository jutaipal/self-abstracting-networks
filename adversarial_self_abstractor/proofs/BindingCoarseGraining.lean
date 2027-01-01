import SubfieldSymmetrySeparation

/-!
# Exact coarse-graining in a finite equilibrium binding model

Fix n labelled microstates per ensemble at a fixed temperature. Each weight
is 1 or 2. The unbound ensemble has weights a_i and the singly bound ensemble
has weights c b_i, where c is free ligand activity. The equilibrium occupancy
is c B / (A + c B) for A = sum a_i and B = sum b_i. This law is the model
assumption. Its sufficient statistics and coding bounds are proved below.

The decoder knows n and the model. The table is the unknown information.
The curve code recovers the exact symbolic coefficients A and B, so the result
does not depend on a grid of activities or any numerical precision. Comparisons
at positive rational activities use cross products, never floating point.

The counting theorem quantifies over arbitrary injective finite binary codes.
It does not assume a positive unification cost or compute Kolmogorov complexity.
-/

namespace BindingCoarseGraining

open SubfieldSymmetry

/-- First component unbound, second component bound. A set bit means weight 2. -/
abbrev Table (n : Nat) := World n

variable {n : Nat}

/-- Sum of f over positions 0 through k - 1. -/
def total (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => total f k + f k

def weight (x : BitVec n) (i : Nat) : Nat := 1 + (x.getLsbD i).toNat

def twos (x : BitVec n) : Nat := total (fun i => (x.getLsbD i).toNat) n

def mass (x : BitVec n) : Nat := total (weight x) n

theorem count_bound (x : BitVec n) : twos x ≤ n := by
  suffices h : ∀ k, total (fun i => (x.getLsbD i).toNat) k ≤ k from h n
  intro k
  induction k with
  | zero => exact Nat.le_refl _
  | succ k ih =>
    rw [total]
    cases x.getLsbD k <;> simp only [Bool.toNat_false, Bool.toNat_true] <;> omega

theorem mass_from_count (x : BitVec n) : mass x = n + twos x := by
  suffices h : ∀ k, total (weight x) k =
      k + total (fun i => (x.getLsbD i).toNat) k from h n
  intro k
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [total, total, ih, weight]
    omega

theorem mass_positive (hn : 0 < n) (x : BitVec n) : 0 < mass x := by
  rw [mass_from_count]
  exact Nat.add_pos_left hn _

/-- Coefficients of c B / (A + c B). A pair need not be relatively prime. -/
structure Curve where
  A : Nat
  B : Nat
deriving DecidableEq, Repr

def curve (t : Table n) : Curve := ⟨mass t.1, mass t.2⟩

/-- Coefficient equality lets a user evaluate the symbolic formula in any
    arithmetic, including exact real arithmetic. -/
def evaluate {α : Type} [NatCast α] [Add α] [Mul α] [Div α]
    (z : Curve) (c : α) : α :=
  (c * (z.B : α)) / ((z.A : α) + c * (z.B : α))

/-- Width is ceiling(log2(n+1)), including the zero-state convention. -/
def width (n : Nat) := if n = 0 then 0 else n.log2 + 1

theorem width_fits (n : Nat) : n < 2 ^ width n := by
  unfold width
  split
  · subst n
    decide
  · exact Nat.lt_log2_self

theorem width_minimal {k : Nat} (h : n < 2 ^ k) : width n ≤ k := by
  unfold width
  split
  · exact Nat.zero_le _
  · rename_i hn
    exact (Nat.log2_lt hn).mpr h

def countBits (x : BitVec n) : BitVec (width n) :=
  BitVec.ofFin ⟨twos x, Nat.lt_of_le_of_lt (count_bound x) (width_fits n)⟩

/-- Two fixed-width binary fields. Their boundaries are known from n. -/
def encodeCurve (t : Table n) : World (width n) := (countBits t.1, countBits t.2)

def decodeCurve (n : Nat) (s : World (width n)) : Curve :=
  ⟨n + s.1.toNat, n + s.2.toNat⟩

theorem exact_curve (t : Table n) :
    decodeCurve n (encodeCurve t) = curve t := by
  unfold curve
  rw [mass_from_count, mass_from_count]
  rfl

theorem exact_evaluation {α : Type} [NatCast α] [Add α] [Mul α] [Div α]
    (t : Table n) (c : α) :
    evaluate (decodeCurve n (encodeCurve t)) c =
    (c * (mass t.2 : α)) / ((mass t.1 : α) + c * (mass t.2 : α)) := by
  rw [exact_curve]
  rfl

/-- At rational activity p/q the exact value has numerator pB and
    denominator qA+pB. Values are compared without rounding or division. -/
def num (p : Nat) (z : Curve) := p * z.B
def den (p q : Nat) (z : Curve) := q * z.A + p * z.B

theorem proper_probability (t : Table n) (hn : 0 < n) {p q : Nat}
    (hp : 0 < p) (hq : 0 < q) :
    0 < num p (curve t) ∧ num p (curve t) < den p q (curve t) := by
  exact ⟨Nat.mul_pos hp (mass_positive hn t.2),
    Nat.lt_add_of_pos_left (Nat.mul_pos hq (mass_positive hn t.1))⟩

def Below (p q : Nat) (x y : Curve) : Prop :=
  num p x * den p q y < num p y * den p q x

instance (p q : Nat) (x y : Curve) : Decidable (Below p q x y) :=
  inferInstanceAs (Decidable (num p x * den p q y < num p y * den p q x))

def EqualAt (p q : Nat) (x y : Curve) : Prop :=
  num p x * den p q y = num p y * den p q x

/-- Equality anywhere at positive activity is equivalent to identical
    ratios A/B. The denominator is positive on all nonempty ensembles. -/
theorem same_ratio {p q : Nat} (hp : 0 < p) (hq : 0 < q) (x y : Curve) :
    EqualAt p q x y ↔ x.B * y.A = y.B * x.A := by
  unfold EqualAt num den
  rw [Nat.mul_add, Nat.mul_add, Nat.mul_comm (p * y.B) (p * x.B),
      Nat.add_right_cancel_iff, Nat.mul_mul_mul_comm p x.B q y.A,
      Nat.mul_mul_mul_comm p y.B q x.A, Nat.mul_left_cancel_iff (Nat.mul_pos hp hq)]

-- Lean 4.16's Nat.mul_lt_mul_left uses choice. A decidable comparison suffices.
private theorem cancel_lt {a b d : Nat} (ha : 0 < a) :
    a * b < a * d ↔ b < d :=
  ⟨fun h => Nat.lt_of_not_le (fun hn =>
      Nat.not_lt_of_ge (Nat.mul_le_mul_left a hn) h),
   fun h => Nat.mul_lt_mul_of_pos_left h ha⟩

theorem order_ratio {p q : Nat} (hp : 0 < p) (hq : 0 < q) (x y : Curve) :
    Below p q x y ↔ x.B * y.A < y.B * x.A := by
  unfold Below num den
  rw [Nat.mul_add, Nat.mul_add, Nat.mul_comm (p * y.B) (p * x.B),
      Nat.add_lt_add_iff_right, Nat.mul_mul_mul_comm p x.B q y.A,
      Nat.mul_mul_mul_comm p y.B q x.A, cancel_lt (Nat.mul_pos hp hq)]

-- A fixed-width field and an arbitrary word can be concatenated losslessly.
-- The low k bits are the field. The word stores the actual length, including
-- leading zeros, just as in the imported finite counting theorem.
private def join {k : Nat} (x : BitVec k) (y : Word) : Word :=
  ⟨k + y.bits, x.toNat + 2 ^ k * y.value, by
    have h := Nat.mul_le_mul_left (2^k) y.fits
    rw [Nat.mul_succ, ← Nat.pow_add] at h
    have := x.isLt
    omega⟩

private theorem join_inj {k : Nat} {x x' : BitVec k} {y y' : Word}
    (h : join x y = join x' y') : x = x' ∧ y = y' := by
  have lo := congrArg (fun w : Word => w.value % (2 ^ k)) h
  have hi := congrArg (fun w : Word => w.value / (2 ^ k)) h
  have len : k + y.bits = k + y'.bits := congrArg Word.bits h
  simp only [join, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt x.isLt,
    Nat.mod_eq_of_lt x'.isLt] at lo
  simp only [join, Nat.add_mul_div_left _ _ (Nat.two_pow_pos k),
    Nat.div_eq_of_lt x.isLt, Nat.div_eq_of_lt x'.isLt, Nat.zero_add] at hi
  refine ⟨BitVec.eq_of_toNat_eq lo, ?_⟩
  have hb := Nat.add_left_cancel len
  cases y
  cases y'
  simp only [Word.mk.injEq]
  exact ⟨hb, hi⟩

private def field (x : BitVec n) : Word := ⟨n, x.toNat, x.isLt⟩

/-- A matching 2n-bit upper bound on the cost of each microscopic table. -/
def literal (n : Nat) : Code n where
  enc t := join t.1 (field t.2)
  inj x y h := by
    obtain ⟨hl, hr⟩ := join_inj h
    exact Prod.ext hl (BitVec.eq_of_toNat_eq (congrArg Word.value hr))

theorem literal_size (t : Table n) : cost (literal n) t = n + n := rfl

/-- Two counts as one binary word. -/
def curveWord (t : Table n) : Word := (literal (width n)).enc (encodeCurve t)

def readCurve (n : Nat) (w : Word) : Curve :=
  ⟨n + w.value % (2 ^ width n), n + w.value / (2 ^ width n)⟩

theorem curve_word_exact (t : Table n) :
    (curveWord t).bits = width n + width n ∧ readCurve n (curveWord t) = curve t := by
  refine ⟨rfl, ?_⟩
  rw [← exact_curve t]
  unfold curveWord
  generalize encodeCurve t = s
  simp only [readCurve, literal, join, field, decodeCurve,
    Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt s.1.isLt,
    Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt s.1.isLt, Nat.zero_add]

/-- For every fixed lossless microscopic encoder, some table needs at least
    2n bits even though this fixed curve encoder works for every table. -/
theorem separation (c : Code n) :
    ∃ t : Table n, n+n ≤ cost c t ∧
      (curveWord t).bits = width n + width n ∧ readCurve n (curveWord t) = curve t := by
  obtain ⟨t,h⟩ := no_uniform_joint_saving c id (fun _ _ e => e)
  exact ⟨t,h,curve_word_exact t⟩

/-- Stronger test. Give the microscopic decoder BOTH partition sums for
    free. It must still distinguish the tables inside each equal-sum class.
    The auxiliary word may depend on those sums and may have variable length. -/
def Resolves (aux : Table n → Word) : Prop :=
  ∀ x y, curve x = curve y → aux x = aux y → x = y

theorem residual_floor (aux : Table n → Word) (hr : Resolves aux) :
    ∃ t, n+n ≤ width n + width n + (aux t).bits := by
  let c : Code n := {
    enc := fun t => join (encodeCurve t).1 (join (encodeCurve t).2 (aux t))
    inj := by
      intro x y h
      obtain ⟨ha, h'⟩ := join_inj h
      obtain ⟨hb, hw⟩ := join_inj h'
      apply hr x y _ hw
      rw [← exact_curve x, ← exact_curve y, Prod.ext ha hb] }
  obtain ⟨t,h,_⟩ := separation c
  change n+n ≤ width n + (width n + (aux t).bits) at h
  exact ⟨t, by rw [Nat.add_assoc]; exact h⟩

theorem million_width : width 1000000 = 20 := by
  apply Nat.le_antisymm (width_minimal (by decide))
  have h := width_fits 1000000
  apply Nat.le_of_not_lt
  intro hs
  have low := Nat.pow_le_pow_right (n := 2) (by decide) (Nat.le_of_lt_succ hs)
  exact Nat.not_lt_of_ge (by decide : 2^19 ≤ 1000000) (Nat.lt_of_lt_of_le h low)

theorem million_separation (c : Code 1000000) :
    ∃ t, 2000000 ≤ cost c t ∧ (curveWord t).bits = 40 ∧
      readCurve 1000000 (curveWord t) = curve t := by
  obtain ⟨t,h,hb,he⟩ := separation c
  rw [million_width] at hb
  exact ⟨t,h,hb,he⟩

theorem million_residual (aux : Table 1000000 → Word) (hr : Resolves aux) :
    ∃ t, 1999960 ≤ (aux t).bits := by
  obtain ⟨t,h⟩ := residual_floor aux hr
  rw [million_width] at h
  exact ⟨t, by omega⟩

end BindingCoarseGraining
