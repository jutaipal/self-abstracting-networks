import Std

namespace Removal

/- All losses are integers on one scale. A row weight w represents
   probability w / (k*d). The maximum permitted weight is d. -/
structure Row where
  loss : Nat
  w : Nat

def mass (rs : List Row) := (rs.map Row.w).sum

def value (rs : List Row) := (rs.map fun r => r.w * r.loss).sum

def excess (xs : List Nat) (t : Nat) := (xs.map fun x => x - t).sum

theorem one_upper (x w d t : Nat) (h : w ≤ d) :
    w*x ≤ w*t + d*(x-t) := by
  have h₁ := Nat.mul_le_mul_left w (show x ≤ t + (x-t) by omega)
  rw [Nat.mul_add] at h₁
  have h₂ := Nat.mul_le_mul_right (x-t) h
  omega

theorem upper (rs : List Row) (d t : Nat) (h : ∀ r ∈ rs, r.w ≤ d) :
    value rs ≤ mass rs * t + d * excess (rs.map Row.loss) t := by
  induction rs with
  | nil => simp [value, mass, excess]
  | cons r rs ih =>
    have a := one_upper r.loss r.w d t (h r (by simp))
    have b := ih (fun q hq => h q (List.mem_cons_of_mem _ hq))
    simp only [value, mass, excess, List.map_cons, List.sum_cons,
      Nat.add_mul, Nat.mul_add] at b ⊢
    omega

theorem high_sum (xs : List Nat) (t : Nat) (h : ∀ x ∈ xs, t ≤ x) :
    xs.sum = xs.length * t + excess xs t := by
  induction xs with
  | nil => simp [excess]
  | cons x xs ih =>
    have a := h x (by simp)
    have b := ih (fun q hq => h q (List.mem_cons_of_mem _ hq))
    simp only [excess, List.map_cons, List.sum_cons, List.length_cons,
      Nat.succ_mul] at b ⊢
    omega

theorem low_sum (xs : List Nat) (t : Nat) (h : ∀ x ∈ xs, x ≤ t) :
    excess xs t = 0 := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have a := Nat.sub_eq_zero_of_le (h x (by simp))
    have b := ih (fun q hq => h q (List.mem_cons_of_mem _ hq))
    simp only [excess, List.map_cons, List.sum_cons, a, Nat.zero_add] at b ⊢
    exact b

theorem sum_join (xs ys : List Nat) : (xs ++ ys).sum = xs.sum + ys.sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.cons_append, List.sum_cons, ih, Nat.add_assoc]

theorem zeros (xs : List Nat) : (xs.map (fun _ => 0 : Nat → Nat)).sum = 0 := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [ih]

theorem ones (xs : List Nat) : (xs.map (fun _ => 1 : Nat → Nat)).sum = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [ih, Nat.add_comm]

def legal (xs : List Nat) (k d : Nat) (rs : List Row) : Prop :=
  rs.map Row.loss = xs ∧ mass rs = d*k ∧ ∀ r ∈ rs, r.w ≤ d

/-- A checked split at the k-th largest observed loss gives the sharp dual bound.
    Equal values may occur on either side of the threshold. -/
theorem tail_upper (hi lo : List Nat) (t d : Nat) (rs : List Row)
    (a : ∀ x ∈ hi, t ≤ x) (b : ∀ x ∈ lo, x ≤ t)
    (ok : legal (hi ++ lo) hi.length d rs) :
    value rs ≤ d * hi.sum := by
  obtain ⟨names, total, bound⟩ := ok
  have h := upper rs d t bound
  have split : excess (hi ++ lo) t = excess hi t + excess lo t := by
    simp [excess, sum_join]
  rw [names, total, split, low_sum lo t b, Nat.add_zero, Nat.mul_assoc,
      ← Nat.mul_add, ← high_sum hi t a] at h
  exact h

def adverse (hi lo : List Nat) : List Row :=
  (hi.map fun x => Row.mk x 1) ++ (lo.map fun x => Row.mk x 0)

theorem witness (hi lo : List Nat) :
    legal (hi ++ lo) hi.length 1 (adverse hi lo) ∧
    value (adverse hi lo) = hi.sum := by
  have m : mass (adverse hi lo) = hi.length := by
    simp [adverse, mass, Function.comp_def, sum_join, zeros, ones]
  have w : ∀ r ∈ adverse hi lo, r.w ≤ 1 := by
    intro r h
    rcases List.mem_append.mp h with a | b
    · obtain ⟨x, _, rfl⟩ := List.mem_map.mp a
      exact Nat.le_refl _
    · obtain ⟨x, _, rfl⟩ := List.mem_map.mp b
      exact Nat.zero_le _
  refine ⟨⟨?_, by rw [m, Nat.one_mul], w⟩, ?_⟩
  · simp [adverse, Function.comp_def]
  · simp [value, adverse, Function.comp_def, sum_join, zeros]

/-- A nonnegative reserve accounts for a supplied upper bound on
    additional mean loss beyond the mixture. Zero permits reweighting alone. -/
def safe (losses : List Nat) (k e reserve paid run budget : Nat) : Prop :=
  paid + run ≤ budget ∧
    ∀ (d : Nat) (rs : List Row), 0 < d → legal losses k d rs →
      value rs + d*(k*reserve) ≤ d*(k*e)

theorem safe_iff (hi lo : List Nat) (t e reserve paid run budget : Nat)
    (a : ∀ x ∈ hi, t ≤ x) (b : ∀ x ∈ lo, x ≤ t) :
    safe (hi ++ lo) hi.length e reserve paid run budget ↔
    paid + run ≤ budget ∧ hi.sum + hi.length*reserve ≤ hi.length*e := by
  constructor
  · rintro ⟨h, all⟩
    obtain ⟨ok, attains⟩ := witness hi lo
    have necessary := all 1 (adverse hi lo) (by decide) ok
    rw [attains, Nat.one_mul, Nat.one_mul] at necessary
    exact ⟨h, necessary⟩
  · rintro ⟨h, cert⟩
    refine ⟨h, ?_⟩
    intro d rs _ ok
    have h₁ := tail_upper hi lo t d rs a b ok
    have h₂ := Nat.mul_le_mul_left d cert
    rw [Nat.mul_add] at h₂
    omega

/-- Scale a signed paired comparison by adding the same offset to each
    observed difference. This gives the nonharm test on weighted totals. -/
theorem offset_iff (child parent mass offset shifted : Nat)
    (consistent : shifted + parent = child + mass*offset) :
    shifted ≤ mass*offset ↔ child ≤ parent := by omega

/-- On a feasible zero-reserve split the slack numerator gives the largest
    possible extra loss allowance in units of k times the mean. -/
theorem slack_iff (k e tailLoss extra : Nat) (ok : tailLoss ≤ k*e) :
    tailLoss + extra ≤ k*e ↔ extra ≤ k*e - tailLoss := by omega

/-- Identical training history can be followed by opposite safe actions.
    Error one is allowed, both actions fit the same cost budget. -/
def future (world remove : Bool) := if world = remove then 0 else 2

theorem unseen_failure (policy : List Nat → Bool) (training : List Nat) :
    ∃ world, 1 < future world (policy training) ∧ future world world ≤ 1 := by
  cases h : policy training with
  | false => exact ⟨true, by decide, by decide⟩
  | true => exact ⟨false, by decide, by decide⟩

end Removal
