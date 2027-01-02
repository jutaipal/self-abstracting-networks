import Optimal

namespace FiniteCodes
open Lang BudgetMDL

theorem active_unique (B e : Nat) (b : 8 ≤ B) (small : e < 8)
    (y : World) (opt : Best (task nand (same 12)) B e y) : y = same 12 := by
  have len : price nand y ≤ 10 := opt.2 _ (active_optimum B e b).1.1
  have h := base nand y.s
  have eq := identical nand y (by omega)
  have loss : errors (same 12) y ≤ e := opt.1.2
  have f := first nand y
  rw [eq] at loss
  have rows : ∀ a : Row, body nand a ≤ 2 → errors (same 12) (same a) < 8 →
      a = 12 := by decide
  exact eq.trans (congrArg same (rows y.s (by omega) (by omega)))

/-- If all four tests pass below twelve units, the R controller must be
    the second projection and all others must use at least one gate.
    Replacing that projection by the first preserves both fit and price,
    so no such optimum forces the conjunction. -/
theorem need_work (B e : Nat) (f : Forced (task nand high) B e allFour) : 12 ≤ B := by
  obtain ⟨a,ha⟩ := f.1
  obtain ⟨s,t,r,j⟩ := f.2 a ha
  have s1 : ∀ x : Row, shutters x → 1 ≤ cost nand x := by unfold shutters; decide
  have t1 : ∀ x : Row, excess x → 1 ≤ cost nand x := by unfold excess; decide
  have j1 : ∀ x : Row, odd x → 1 ≤ cost nand x := by unfold odd; decide
  have cs := s1 a.s s
  have ct := t1 a.t t
  have cj := j1 a.j j
  have w : work nand a ≤ B := ha.1.1
  apply Nat.le_of_not_lt
  intro small
  unfold work at w
  have rr : ∀ x : Row, splitNext x → cost nand x = 0 → x = 10 := by
    unfold splitNext
    decide
  have ar := rr a.r r (by omega)
  have avoid : ∀ x : Row, 1 ≤ cost nand x → x ≠ 10 ∧ x ≠ 12 := by decide
  obtain ⟨s10,s12⟩ := avoid _ cs
  obtain ⟨t10,t12⟩ := avoid _ ct
  obtain ⟨j10,j12⟩ := avoid _ cj
  let alt : World := ⟨a.s,a.t,12,a.j⟩
  have ww : work nand alt = work nand a := by
    simp only [work,alt,ar]
    rfl
  have ll : errors high alt = errors high a := by
    simp only [errors,alt,ar,high,same]
    rfl
  have pp : price nand alt = price nand a := by
    simp [price,alt,ar,Ne.symm s10,Ne.symm t10,Ne.symm s12,Ne.symm t12,j10,j12]
    <;> rfl
  have ok : Fits (task nand high) B e alt :=
    ⟨Nat.le_trans (Nat.le_of_eq ww) ha.1.1, Nat.le_trans (Nat.le_of_eq ll) ha.1.2⟩
  have best : Best (task nand high) B e alt :=
    ⟨ok,fun z hz => Nat.le_trans (Nat.le_of_eq pp) (ha.2 z hz)⟩
  exact negative.2.2.2.1 (f.2 alt best).2.2.1

theorem boundary (B e : Nat) :
    Forced (task nand high) B e allFour ↔ 12 ≤ B ∧ e < 4 := by
  constructor
  · intro f
    have b := need_work B e f
    exact ⟨b,(twelve B e b).mp f⟩
  · rintro ⟨b,h⟩
    exact high_nand B e b h

#print axioms active_unique
#print axioms need_work
#print axioms boundary
end FiniteCodes
