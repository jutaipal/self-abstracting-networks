/-
A finite menu of observations ordered by their required resolution.
At a level r the observer has every check of level at most r.
A check may include an error tolerance. The code price and observation
level are different resources.
-/
namespace ShardThreshold
variable {H : Type}

structure Test (H : Type) where
  level : Nat
  ok : H → Bool

def survives (tests : List (Test H)) (r : Nat) (p : H) :=
  ∀ t ∈ tests, t.level ≤ r → t.ok p = true

/-- R+1 is the sentinel for indistinguishability through R. -/
def first (R : Nat) (p : H) : List (Test H) → Nat
  | [] => R+1
  | t :: ts => if t.ok p then first R p ts else min t.level (first R p ts)

private theorem min_le_test (a b r : Nat) : min a b ≤ r ↔ a ≤ r ∨ b ≤ r := by
  constructor
  · intro h
    rcases Nat.le_total a b with h1 | h1
    · rw [Nat.min_eq_left h1] at h
      exact Or.inl h
    · rw [Nat.min_eq_right h1] at h
      exact Or.inr h
  · rintro (ha|hb)
    · exact Nat.le_trans (Nat.min_le_left _ _) ha
    · exact Nat.le_trans (Nat.min_le_right _ _) hb

theorem eliminated_iff (tests : List (Test H)) (p : H) (R r : Nat) (hr : r ≤ R) :
    first R p tests ≤ r ↔ ¬ survives tests r p := by
  induction tests with
  | nil =>
    constructor
    · intro h
      exact False.elim (Nat.not_succ_le_self R (Nat.le_trans h hr))
    · intro h
      exact False.elim (h (fun _ ht => False.elim (List.not_mem_nil ht)))
  | cons t ts ih =>
    have split : survives (t::ts) r p ↔
        (t.level ≤ r → t.ok p = true) ∧ survives ts r p := by
      constructor
      · intro h
        exact ⟨h t List.mem_cons_self, fun u hu => h u (List.mem_cons_of_mem t hu)⟩
      · rintro ⟨h1,h2⟩ u hu
        rcases List.mem_cons.mp hu with he | hm
        · subst u
          exact h1
        · exact h2 u hm
    rw [first, split]
    by_cases h : t.ok p = true
    · rw [ite_eq_left h, ih]
      exact ⟨fun hn hs => hn hs.2, fun hn hs => hn ⟨fun _ => h,hs⟩⟩
    · rw [ite_eq_right h, min_le_test, ih]
      constructor
      · rintro (ht|hn) hs
        · exact h (hs.1 ht)
        · exact hn hs.2
      · intro hn
        by_cases hc : t.level ≤ r
        · exact Or.inl hc
        · exact Or.inr (fun hs => hn ⟨fun he => False.elim (hc he),hs⟩)

/-- Empty rival list costs zero levels to exclude. -/
def threshold (tests : List (Test H)) (R : Nat) : List H → Nat
  | [] => 0
  | p :: ps => max (first R p tests) (threshold tests R ps)

theorem threshold_iff (tests : List (Test H)) (rivals : List H) (R r : Nat)
    (hr : r ≤ R) :
    threshold tests R rivals ≤ r ↔ ∀ p ∈ rivals, ¬ survives tests r p := by
  induction rivals with
  | nil => exact ⟨fun _ _ hm => False.elim (List.not_mem_nil hm), fun _ => Nat.zero_le _⟩
  | cons p ps ih =>
    rw [threshold, Nat.max_le, eliminated_iff tests p R r hr, ih]
    constructor
    · rintro ⟨hp,hs⟩ u hu
      rcases List.mem_cons.mp hu with he | hm
      · subst u
        exact hp
      · exact hs u hm
    · intro h
      exact ⟨h p List.mem_cons_self, fun u hu => h u (List.mem_cons_of_mem p hu)⟩

/-- Exactly when the minimum price of any surviving code is at least v.
    The statement is vacuous if none survives. Require an accepted
    witness of price v separately to certify an attained optimum. -/
theorem price_floor_iff (tests : List (Test H)) (catalog : List H) (price : H → Nat)
    (v R r : Nat) (hr : r ≤ R) :
    threshold tests R (catalog.filter (fun p => decide (price p < v))) ≤ r ↔
    ∀ p ∈ catalog, survives tests r p → v ≤ price p := by
  rw [threshold_iff tests _ R r hr]
  constructor
  · intro h p hp hs
    apply Nat.le_of_not_gt
    intro low
    exact h p (List.mem_filter.mpr ⟨hp, decide_eq_true low⟩) hs
  · intro h p hp hs
    obtain ⟨hm,hl⟩ := List.mem_filter.mp hp
    exact (Nat.not_lt.mpr (h p hm hs)) (of_decide_eq_true hl)

#print axioms eliminated_iff
#print axioms threshold_iff
#print axioms price_floor_iff
end ShardThreshold
