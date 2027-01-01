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

-- Which information is lost depends on which predictions are requested.
-- An ideal probe toggles exactly one weight, 1 ↔ 2, leaving the rest alone.
-- This is a mathematical query model, with neither measurement error nor
-- collateral effects. It does not assume these probes are available in a lab.
def toggle (x : BitVec n) (i : Fin n) : BitVec n := x ^^^ BitVec.twoPow n i.val

theorem toggle_bit (x : BitVec n) (i : Fin n) (j : Nat) :
    (toggle x i).getLsbD j = if i.val = j then !(x.getLsbD j) else x.getLsbD j := by
  rw [toggle, BitVec.getLsbD_xor, BitVec.getLsbD_twoPow, decide_eq_true i.isLt, Bool.true_and]
  by_cases h : i.val = j <;> simp [h]

/-- Exactly one unit of statistical weight is added or removed. -/
theorem toggle_mass (x : BitVec n) (i : Fin n) :
    mass (toggle x i) + (x.getLsbD i.val).toNat =
      mass x + (!x.getLsbD i.val).toNat := by
  have h : ∀ k, total (weight (toggle x i)) k +
      (if i.val < k then (x.getLsbD i.val).toNat else 0) =
      total (weight x) k + (if i.val < k then (!x.getLsbD i.val).toNat else 0) := by
    intro k
    induction k with
    | zero => simp [total]
    | succ k ih =>
      rw [total, total, weight, weight, toggle_bit]
      rcases Nat.lt_trichotomy i.val k with hl | he | hg
      · rw [if_neg (Nat.ne_of_lt hl), if_pos (Nat.lt_succ_of_lt hl),
          if_pos (Nat.lt_succ_of_lt hl)]
        rw [if_pos hl, if_pos hl] at ih
        omega
      · subst k
        simp only [Nat.lt_irrefl, if_false] at ih
        simp only [Nat.lt_succ_self, if_true]
        omega
      · have hn : ¬i.val < k + 1 := by omega
        rw [if_neg (Nat.ne_of_gt hg), if_neg hn, if_neg hn]
        rw [if_neg (Nat.not_lt_of_ge (Nat.le_of_lt hg)),
          if_neg (Nat.not_lt_of_ge (Nat.le_of_lt hg))] at ih
        omega
  simpa only [mass, if_pos i.isLt] using h n

def probeA (t : Table n) (i : Fin n) : Table n := (toggle t.1 i, t.2)
def probeB (t : Table n) (i : Fin n) : Table n := (t.1, toggle t.2 i)

/-- The propositions record strict changes. Neither side allows a tie. -/
def Direction (p q : Nat) (x y : Curve) (bit : Bool) : Prop :=
  if bit then Below p q x y else Below p q y x

theorem unbound_direction {p q : Nat} (hp : 0 < p) (hq : 0 < q)
    (t : Table n) (i : Fin n) :
    Direction p q (curve t) (curve (probeA t i)) (t.1.getLsbD i.val) := by
  have hb := mass_positive (Nat.zero_lt_of_lt i.isLt) t.2
  have h := toggle_mass t.1 i
  unfold Direction
  cases he : t.1.getLsbD i.val <;>
    simp only [he, Bool.not_false, Bool.not_true, Bool.toNat_true, Bool.toNat_false] at h <;>
    simp only [Bool.false_eq_true, if_false, if_true, order_ratio hp hq, curve, probeA] <;>
    exact Nat.mul_lt_mul_of_pos_left (by omega) hb

theorem bound_direction {p q : Nat} (hp : 0 < p) (hq : 0 < q)
    (t : Table n) (i : Fin n) :
    Direction p q (curve (probeB t i)) (curve t) (t.2.getLsbD i.val) := by
  have ha := mass_positive (Nat.zero_lt_of_lt i.isLt) t.1
  have h := toggle_mass t.2 i
  unfold Direction
  cases he : t.2.getLsbD i.val <;>
    simp only [he, Bool.not_false, Bool.not_true, Bool.toNat_true, Bool.toNat_false] at h <;>
    simp only [Bool.false_eq_true, if_false, if_true, order_ratio hp hq, curve, probeB] <;>
    exact Nat.mul_lt_mul_of_pos_right (by omega) ha

private theorem sign_correct {p q : Nat} {x y : Curve} {b : Bool}
    (h : Direction p q x y b) : decide (Below p q x y) = b := by
  cases b
  · exact decide_eq_false (Nat.not_lt_of_ge (Nat.le_of_lt (show Below p q y x from h)))
  · exact decide_eq_true h

/-- Just the direction of a response, recorded relative to the baseline.
    A is true on an increase and B is true on a decrease. -/
abbrev Signs (n : Nat) := (Fin n → Bool) × (Fin n → Bool)

def signs (p q : Nat) (t : Table n) : Signs n :=
  (fun i => decide (Below p q (curve t) (curve (probeA t i))),
   fun i => decide (Below p q (curve (probeB t i)) (curve t)))

def readBits (t : Table n) : Signs n :=
  (fun i => t.1.getLsbD i.val, fun i => t.2.getLsbD i.val)

/-- No microscopic information remains hidden given these 2n ideal signs. -/
theorem recover_all_bits {p q : Nat} (hp : 0 < p) (hq : 0 < q) (t : Table n) :
    signs p q t = readBits t :=
  Prod.ext (funext (fun i => sign_correct (unbound_direction hp hq t i)))
           (funext (fun i => sign_correct (bound_direction hp hq t i)))

theorem signs_injective {p q : Nat} (hp : 0 < p) (hq : 0 < q)
    (t u : Table n) (h : signs p q t = signs p q u) : t = u := by
  rw [recover_all_bits hp hq, recover_all_bits hp hq] at h
  exact Prod.ext
    (BitVec.eq_of_getLsbD_eq (fun i hi => congrArg (fun s : Signs n => s.1 ⟨i,hi⟩) h))
    (BitVec.eq_of_getLsbD_eq (fun i hi => congrArg (fun s : Signs n => s.2 ⟨i,hi⟩) h))

-- A hierarchy of prediction tasks. "Given" and "wanted" describe which
-- pairs of possible worlds are indistinguishable on the two sets of queries.
-- Use a fixed width here so two auxiliary messages concatenate exactly.
def Enough {X : Type} (given wanted : X → X → Prop) (k : Nat) : Prop :=
  ∃ aux : X → BitVec k, ∀ x y, given x y → aux x = aux y → wanted x y

/-- Zero residual means that no distinction required by the target is lost. -/
theorem zero_iff {X : Type} (given wanted : X → X → Prop) :
    Enough given wanted 0 ↔ ∀ x y, given x y → wanted x y := by
  constructor
  · rintro ⟨aux,h⟩ x y hg
    apply h x y hg
    exact BitVec.eq_of_getLsbD_eq (fun i hi => False.elim (Nat.not_lt_zero i hi))
  · intro h
    exact ⟨fun _ => 0#0, fun x y hg _ => h x y hg⟩

/-- Finer observations cannot increase the required number of extra bits
    for a fixed task. -/
theorem refine_observations {X : Type} {fine coarse target : X → X → Prop} {k : Nat}
    (hr : ∀ x y, fine x y → coarse x y) (h : Enough coarse target k) :
    Enough fine target k := by
  obtain ⟨aux,ha⟩ := h
  exact ⟨aux, fun x y hf => ha x y (hr x y hf)⟩

private def combine {k l : Nat} (x : BitVec k) (y : BitVec l) : BitVec (k+l) :=
  BitVec.ofFin ⟨(join x (field y)).value, (join x (field y)).fits⟩

private theorem combine_inj {k l : Nat} {x x' : BitVec k} {y y' : BitVec l}
    (h : combine x y = combine x' y') : x = x' ∧ y = y' := by
  have he : join x (field y) = join x' (field y') := by
    simp only [join, Word.mk.injEq]
    exact ⟨rfl, congrArg BitVec.toNat h⟩
  obtain ⟨hl,hr⟩ := join_inj he
  exact ⟨hl, BitVec.eq_of_toNat_eq (congrArg Word.value hr)⟩

/-- A hierarchy gives an upper bound by concatenation. It does not imply
    that every individual level must incur a strictly positive residual. -/
theorem chain_bound {X : Type} {first middle last : X → X → Prop} {k l : Nat}
    (a : Enough first middle k) (b : Enough middle last l) :
    Enough first last (k+l) := by
  obtain ⟨f,hf⟩ := a
  obtain ⟨g,hg⟩ := b
  refine ⟨fun t => combine (f t) (g t), ?_⟩
  intro x y he h
  obtain ⟨hx,hy⟩ := combine_inj h
  exact hg x y (hf x y he hx) hy

def SameAt (p q : Nat) (x y : Table n) : Prop :=
  EqualAt p q (curve x) (curve y)

def SameCurve (x y : Table n) : Prop :=
  ∀ p q : Nat, 0 < p → 0 < q → SameAt p q x y

def SameSigns (p q : Nat) (x y : Table n) : Prop :=
  signs p q x = signs p q y

/-- One exact value at positive activity fixes the entire curve in this
    model. More activities add no information once that value is known. -/
theorem activity_plateau {p q : Nat} (hp : 0 < p) (hq : 0 < q) (x y : Table n) :
    SameAt p q x y ↔ SameCurve x y := by
  constructor
  · intro h r s hr hs
    exact (same_ratio hr hs _ _).mpr ((same_ratio hp hq _ _).mp h)
  · exact fun h => h p q hp hq

/-- Every diagonal table has the same occupancy c/(1+c), despite its
    arbitrary pattern of microscopic weights. -/
theorem diagonal_curve (x : BitVec n) {p q : Nat} (hp : 0 < p) (hq : 0 < q) :
    EqualAt p q (curve (x,x)) ⟨1,1⟩ := by
  rw [same_ratio hp hq]
  simp only [curve, Nat.mul_one, Nat.one_mul]

theorem diagonal_indistinguishable (x y : BitVec n) : SameCurve (x,x) (y,y) := by
  intro p q hp hq
  exact (same_ratio hp hq _ _).mpr (Nat.mul_comm (mass x) (mass y))

/-- Even on that one fixed curve, any variable-length code distinguishing
    the probe responses needs at least n bits for some table. To see this,
    encode (x,y) as y followed by the auxiliary message for (x,x). -/
theorem diagonal_floor {p q : Nat} (hp : 0 < p) (hq : 0 < q)
    (aux : Table n → Word)
    (ha : ∀ x y : BitVec n, aux (x,x) = aux (y,y) → SameSigns p q (x,x) (y,y)) :
    ∃ x : BitVec n, n ≤ (aux (x,x)).bits := by
  let c : Code n := {
    enc := fun t => join t.2 (aux (t.1,t.1))
    inj := by
      intro t u h
      obtain ⟨hy,haux⟩ := join_inj h
      have he := signs_injective hp hq _ _ (ha _ _ haux)
      have hx := congrArg Prod.fst he
      exact Prod.ext hx hy }
  obtain ⟨t,h,_⟩ := separation c
  exact ⟨t.1, Nat.le_of_add_le_add_left (show n+n ≤ n+(aux (t.1,t.1)).bits from h)⟩

/-- A plateau for one family of measurements can coexist with arbitrarily
    many unresolved bits for another. The richer observations can also
    terminate the hierarchy exactly. -/
theorem plateau_with_hidden_information (n : Nat) {p q : Nat}
    (hp : 0 < p) (hq : 0 < q) :
    Enough (@SameAt n p q) SameCurve 0 ∧
    (∀ k, Enough (@SameCurve n) (SameSigns p q) k → n ≤ k) ∧
    Enough (@SameSigns n p q) Eq 0 := by
  refine ⟨(zero_iff _ _).mpr (fun x y => (activity_plateau hp hq x y).mp), ?_,
    (zero_iff _ _).mpr (signs_injective hp hq)⟩
  rintro k ⟨f,hf⟩
  obtain ⟨x,h⟩ := diagonal_floor hp hq (fun t : Table n => field (f t))
    (fun a b he => hf (a,a) (b,b) (diagonal_indistinguishable a b)
      (BitVec.eq_of_toNat_eq (congrArg Word.value he)))
  exact h

-- Hold the biological prediction target fixed. On the diagonal family,
-- knowing the entire binding curve has exactly zero marginal value for
-- predicting individual responses, even when n bits remain unresolved.
def DiagonalSigns (p q : Nat) (x y : BitVec n) :=
  SameSigns p q (x,x) (y,y)

private theorem diagonal_budget {p q k : Nat} (hp : 0 < p) (hq : 0 < q)
    (r : BitVec n → BitVec n → Prop) (hr : ∀ x y, r x y) :
    Enough r (DiagonalSigns p q) k ↔ n ≤ k := by
  constructor
  · rintro ⟨f,hf⟩
    obtain ⟨x,h⟩ := diagonal_floor hp hq (fun t : Table n => field (f t.1))
      (fun a b he => hf a b (hr a b) (BitVec.eq_of_toNat_eq (congrArg Word.value he)))
    exact h
  · intro hk
    let f : BitVec n → BitVec k := fun x => BitVec.ofFin
      ⟨x.toNat, Nat.lt_of_lt_of_le x.isLt (Nat.pow_le_pow_right (by decide) hk)⟩
    refine ⟨f, ?_⟩
    intro x y _ he
    have hh := congrArg BitVec.toNat he
    have h : x = y := BitVec.eq_of_toNat_eq hh
    subst y
    rfl

/-- Same target before and after adding the full equilibrium readout.
    The optimal fixed-width residual is exactly n bits in both cases.
    This statement concerns an aggregate observable, not all microscopic data. -/
theorem zero_gain_large_residual (n k : Nat) {p q : Nat} (hp : 0 < p) (hq : 0 < q) :
    (Enough (fun _ _ : BitVec n => True) (DiagonalSigns p q) k ↔ n ≤ k) ∧
    (Enough (fun x y : BitVec n => SameCurve (x,x) (y,y)) (DiagonalSigns p q) k ↔ n ≤ k) :=
  ⟨diagonal_budget hp hq _ (fun _ _ => True.intro),
    diagonal_budget hp hq _ diagonal_indistinguishable⟩

end BindingCoarseGraining
