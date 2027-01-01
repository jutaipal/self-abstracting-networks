import Std

/- Finite choices of descriptions for one data target and one error tolerance.
   The caller supplies feasible branches, including all downstream consequences.
   An edge can pay shared setup or a correction without increasing the count. -/
namespace Nested

inductive Menu where
  | stop
  | pay (bits modules : Nat) (tail : Menu)
  | choice (left right : Menu)

open Menu

def valid : Menu → Nat → Nat → Prop
  | stop, b, k => b = 0 ∧ k = 0
  | pay a j t, b, k => ∃ x y, valid t x y ∧ b = a + x ∧ k = j + y
  | choice l r, b, k => valid l b k ∨ valid r b k

def least : Menu → Nat
  | stop => 0
  | pay b _ t => b + least t
  | choice l r => min (least l) (least r)

/-- Retain both sides of a tie. A path may use any finite number of modules. -/
def counts : Menu → Nat → Prop
  | stop, k => k = 0
  | pay _ j t, k => ∃ y, counts t y ∧ k = j + y
  | choice l r, k =>
      (least l ≤ least r ∧ counts l k) ∨ (least r ≤ least l ∧ counts r k)

theorem lower (m : Menu) (b k : Nat) (h : valid m b k) : least m ≤ b := by
  induction m generalizing b k with
  | stop => simp [least]
  | pay a j t ih =>
    obtain ⟨x, y, hv, rfl, rfl⟩ := h
    exact Nat.add_le_add_left (ih x y hv) a
  | choice l r il ir =>
    rcases h with hl | hr
    · exact Nat.le_trans (Nat.min_le_left _ _) (il b k hl)
    · exact Nat.le_trans (Nat.min_le_right _ _) (ir b k hr)

theorem attained (m : Menu) : ∃ k, valid m (least m) k := by
  induction m with
  | stop => exact ⟨0, rfl, rfl⟩
  | pay a j t ih =>
    obtain ⟨k, hk⟩ := ih
    exact ⟨j+k, least t, k, hk, rfl, rfl⟩
  | choice l r il ir =>
    obtain ⟨a, ha⟩ := il
    obtain ⟨b, hb⟩ := ir
    simp only [least, valid]
    rcases Nat.le_total (least l) (least r) with hl | hr
    · rw [Nat.min_eq_left hl]
      exact ⟨a, Or.inl ha⟩
    · rw [Nat.min_eq_right hr]
      exact ⟨b, Or.inr hb⟩

theorem all_counts (m : Menu) (k : Nat) : counts m k ↔ valid m (least m) k := by
  induction m generalizing k with
  | stop => simp [counts, valid, least]
  | pay b j t ih =>
    simp only [counts, least, valid]
    constructor
    · rintro ⟨y, hy, e⟩
      exact ⟨least t, y, (ih y).mp hy, rfl, e⟩
    · rintro ⟨x, y, hy, hx, e⟩
      have h : least t = x := Nat.add_left_cancel hx
      subst x
      exact ⟨y, (ih y).mpr hy, e⟩
  | choice l r il ir =>
    simp only [counts, least, valid]
    constructor
    · rintro (⟨h,hk⟩ | ⟨h,hk⟩)
      · rw [Nat.min_eq_left h]
        exact Or.inl ((il k).mp hk)
      · rw [Nat.min_eq_right h]
        exact Or.inr ((ir k).mp hk)
    · rintro (h | h)
      · have low := lower l _ _ h
        have eq : least l ≤ least r := Nat.le_trans low (Nat.min_le_right _ _)
        rw [Nat.min_eq_left eq] at h
        exact Or.inl ⟨eq, (il k).mpr h⟩
      · have low := lower r _ _ h
        have eq : least r ≤ least l := Nat.le_trans low (Nat.min_le_left _ _)
        rw [Nat.min_eq_right eq] at h
        exact Or.inr ⟨eq, (ir k).mpr h⟩

theorem optimal_iff (m : Menu) (k : Nat) :
    counts m k ↔ ∃ b, valid m b k ∧ ∀ x y, valid m x y → b ≤ x := by
  rw [all_counts]
  constructor
  · intro h
    exact ⟨least m, h, lower m⟩
  · rintro ⟨b, h, opt⟩
    obtain ⟨j, hj⟩ := attained m
    have eq := Nat.le_antisymm (lower m b k h) (opt _ j hj)
    rw [eq]
    exact h

theorem harmless_packaging (shared lhs rhs one two : Nat) :
    shared + lhs + rhs + one < shared + lhs + rhs + two ↔ one < two := Nat.add_lt_add_iff_left

theorem reuse (root n literal reference innovation setup : Nat) :
    root + setup + n * (reference + innovation) < root + n * literal ↔
    setup + n * reference + n * innovation < n * literal := by
  rw [Nat.mul_add, Nat.add_assoc root, Nat.add_lt_add_iff_left, Nat.add_assoc setup]

theorem any_optimal_count (k b j : Nat) :
    counts (choice (pay b k stop) (pay (b+1) j stop)) j ↔ j = k := by
  simp only [counts, least, Nat.add_zero]
  constructor
  · rintro (⟨_, y, hy, hj⟩ | ⟨h, _⟩)
    · rw [hy, Nat.add_zero] at hj
      exact hj
    · exact False.elim (Nat.not_succ_le_self b h)
  · intro h
    exact Or.inl ⟨Nat.le_succ b, 0, rfl, h.symm ▸ by simp only [Nat.add_zero]⟩

/-- Each pair contains the inline cost and the additional module's total cost.
    Both choices have the same remaining options in this special case. -/
def ladder : List (Nat × Nat) → Menu
  | [] => stop
  | (a,b) :: rest => choice (pay a 0 (ladder rest)) (pay b 1 (ladder rest))

def useful : List (Nat × Nat) → Nat
  | [] => 0
  | (a,b) :: rest => if b < a then 1 + useful rest else useful rest

theorem independent_count (xs : List (Nat × Nat)) (noTie : ∀ p ∈ xs, p.1 ≠ p.2)
    (k : Nat) : counts (ladder xs) k ↔ k = useful xs := by
  induction xs generalizing k with
  | nil => exact Iff.rfl
  | cons p rest ih =>
    rcases p with ⟨a,b⟩
    have ne : a ≠ b := noTie (a,b) (.head _)
    have tail : ∀ p ∈ rest, p.1 ≠ p.2 := fun p hp => noTie p (.tail _ hp)
    simp only [ladder, counts, least, Nat.add_le_add_iff_right, useful, ih tail]
    rcases Nat.lt_or_gt_of_ne ne with h | h
    · simp only [Nat.le_of_lt h, Nat.not_le_of_lt h, Nat.not_lt_of_ge (Nat.le_of_lt h),
                 if_false, true_and, false_and, or_false, Nat.zero_add, exists_eq_left]
    · simp only [Nat.le_of_lt h, Nat.not_le_of_lt h, h, if_true,
                 true_and, false_and, false_or, exists_eq_left]

/-- Restoring the measured coordinates need not restore a hidden variable.
    If one predicted output lies in disjoint acceptance sets, sharing fails. -/
theorem conflicting_outcomes {S X Y : Type} (view : S → X) (allowed : S → Y → Prop)
    (a b : S) (same : view a = view b) (apart : ∀ y, allowed a y → ¬allowed b y) :
    ¬∃ g : X → Y, ∀ s, allowed s (g (view s)) := by
  rintro ⟨g,h⟩
  have hb := h b
  rw [← same] at hb
  exact apart _ (h a) hb

/-- The same full deterministic state gives the same future. -/
def run {S : Type} (f : S → S) (s : S) : Nat → S
  | 0 => s
  | n+1 => f (run f s n)

theorem cycle {S : Type} (f : S → S) (s : S) (p : Nat)
    (ret : run f s p = s) (n : Nat) : run f s (p+n) = run f s n := by
  induction n with
  | zero => exact ret
  | succ n ih => exact congrArg f ih

/-- A causal decoder cannot reconstruct two different targets from the same message. -/
theorem self_requires_information {X Code : Type} (enc : X → Code) (dec : Code → X)
    (ok : ∀ x, dec (enc x) = x) {a b : X} (eq : enc a = enc b) : a = b :=
  (ok a).symm.trans ((congrArg dec eq).trans (ok b))

/-- A hidden state can make an exact transition on the observed state impossible. -/
theorem projection_failure {S X : Type} (view : S → X) (f : S → S) (a b : S)
    (same : view a = view b) (diverge : view (f a) ≠ view (f b)) :
    ¬∃ g : X → X, ∀ s, g (view s) = view (f s) := by
  rintro ⟨g,h⟩
  exact diverge ((h a).symm.trans ((congrArg g same).trans (h b)))

end Nested

#print axioms Nested.lower
#print axioms Nested.attained
#print axioms Nested.all_counts
#print axioms Nested.optimal_iff
#print axioms Nested.harmless_packaging
#print axioms Nested.reuse
#print axioms Nested.any_optimal_count
#print axioms Nested.independent_count
#print axioms Nested.conflicting_outcomes
#print axioms Nested.cycle
#print axioms Nested.self_requires_information
#print axioms Nested.projection_failure
