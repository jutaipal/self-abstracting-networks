import Criterion
import Readout
import Witness

namespace FiniteCodes
open Lang BudgetMDL

/-- Each query evaluates its own controller and then writes and reads
    the graded cut. References reduce storage only. -/
def work (l : Lang) (w : World) : Nat :=
  8 + cost l w.s + cost l w.t + cost l w.r + cost l w.j

/-- 2-bit dialect, then the first tree. Each subsequent block starts
    with a 2-bit reference to an earlier body or the fresh marker 11. -/
def price (l : Lang) (w : World) : Nat :=
  8 + body l w.s +
  (if w.t = w.s then 0 else body l w.t) +
  (if w.r = w.s ∨ w.r = w.t then 0 else body l w.r) +
  (if w.j = w.s ∨ w.j = w.t ∨ w.j = w.r then 0 else body l w.j)

/-- 00,01,10 observed. Each disagreement moves 12 tickets.
    No charge for unmeasured 11. -/
def miss (a b : Row) : Nat :=
  (if bit a 0 = bit b 0 then 0 else 1) +
  (if bit a 1 = bit b 1 then 0 else 1) +
  (if bit a 2 = bit b 2 then 0 else 1)

def errors (d w : World) : Nat :=
  miss d.s w.s + miss d.t w.t + miss d.r w.r + miss d.j w.j

def task (l : Lang) (d : World) : BudgetMDL.Task World := ⟨work l, errors d, price l⟩

theorem base (l : Lang) (a : Row) : 2 ≤ body l a := by
  unfold body
  split <;> omega

theorem first (l : Lang) (w : World) : 8 + body l w.s ≤ price l w := by
  unfold price
  omega

theorem uniform_price (l : Lang) (a : Row) : price l (same a) = 8 + body l a := by
  simp [price,same]

/-- Two distinct rows must both be paid for, independent of order. -/
theorem second (l : Lang) (w : World) (a : Row) (different : a ≠ w.s)
    (occurs : a = w.t ∨ a = w.r ∨ a = w.j) :
    8 + body l w.s + body l a ≤ price l w := by
  unfold price
  by_cases t : a = w.t
  · rw [← t,if_neg different]
    omega
  by_cases r : a = w.r
  · rw [← r,if_neg (show ¬ (a = w.s ∨ a = w.t) from not_or_intro different t)]
    omega
  have j := (occurs.resolve_left t).resolve_left r
  rw [← j,if_neg (show ¬ (a = w.s ∨ a = w.t ∨ a = w.r) from
    not_or_intro different (not_or_intro t r))]
  omega

theorem identical (l : Lang) (w : World) (h : price l w < 8 + body l w.s + 2) :
    w = same w.s := by
  have eq : ∀ a, a = w.t ∨ a = w.r ∨ a = w.j → a = w.s := by
    intro a mem
    apply Classical.byContradiction
    intro ne
    have := second l w a ne mem
    have := base l a
    omega
  have t := eq w.t (.inl rfl)
  have r := eq w.r (.inr (.inl rfl))
  have j := eq w.j (.inr (.inr rfl))
  cases w
  simp only at t r j
  simp [same,t,r,j]

/-- A responsive world with no witness is optimal for every allowed e
    at the smallest possible interface budget or above. -/
theorem active_optimum (B e : Nat) (b : 8 ≤ B) :
    Best (task nand (same 12)) B e (same 12) ∧ noneFour (same 12) := by
  have w : work nand (same 12) = 8 := by decide
  have z : errors (same 12) (same 12) = 0 := by decide
  have p : price nand (same 12) = 10 := by decide
  refine ⟨⟨⟨Nat.le_trans (Nat.le_of_eq w) b,?_⟩,?_⟩,negative.2⟩
  · change errors _ _ ≤ e
    rw [z]
    exact Nat.zero_le _
  · intro y _
    change price nand _ ≤ price nand y
    rw [p]
    have f := first nand y
    have g := base nand y.s
    omega

def high := same 15

/-- Loss budget of 4 discrepancies is exactly where another single
    one-gate rule can first tie on these partial observations. -/
theorem low_rows : ∀ r : Row, body nand r ≤ 3 → miss 15 r = 2 := by decide
theorem one_gate : ∀ r : Row, body nand r ≤ 5 → miss 15 r < 1 → r = 7 := by decide

theorem short_high (w : World) (fit : errors high w < 4) (cheap : price nand w ≤ 13) :
    w = same 7 := by
  by_cases h : 4 ≤ body nand w.s
  · have eq := identical nand w (by omega)
    rw [eq] at fit cheap
    rw [uniform_price] at cheap
    simp only [errors,high,same] at fit
    exact eq.trans (congrArg same (one_gate w.s (by omega) (by omega)))
  · have low : ∀ a, a = w.t ∨ a = w.r ∨ a = w.j → miss 15 a = 2 := by
      intro a mem
      apply low_rows
      by_cases ha : a = w.s
      · rw [ha]; omega
      · have g := second nand w a ha mem
        have f := base nand w.s
        omega
    have s := low_rows w.s (by omega)
    have t := low w.t (.inl rfl)
    simp only [errors,high,same] at fit
    omega

theorem high_nand (B e : Nat) (b : 12 ≤ B) (small : e < 4) :
    Forced (task nand high) B e allFour := by
  apply gap.mpr
  have w : work nand (same 7) = 12 := by decide
  have z : errors high (same 7) = 0 := by decide
  have p : price nand (same 7) = 13 := by decide
  refine ⟨same 7,⟨?_,?_⟩,?_⟩
  · exact Nat.le_trans (Nat.le_of_eq w) b
  · exact Nat.le_trans (Nat.le_of_eq z) (Nat.zero_le _)
  · intro y hy no
    change price nand _ < price nand y
    rw [p]
    apply Nat.lt_of_not_ge
    intro cheap
    exact no ((short_high y (Nat.lt_of_le_of_lt hy.2 small) cheap).symm ▸ positive)

theorem twelve (B e : Nat) (b : 12 ≤ B) :
    Forced (task nand high) B e allFour ↔ e < 4 := by
  refine ⟨?_,high_nand B e b⟩
  intro f
  obtain ⟨a,ha⟩ := f.1
  have pos := f.2 a ha
  have nonlin : ∀ u : Row, shutters u → 5 ≤ body nand u := by unfold shutters; decide
  have p := nonlin a.s pos.1
  have g := first nand a
  apply Nat.lt_of_not_ge
  intro big
  have y : Fits (task nand high) B e (same 3) :=
    ⟨Nat.le_trans (show work nand (same 3) ≤ 12 by decide) b,
     Nat.le_trans (show errors high (same 3) ≤ 4 by decide) big⟩
  have tie : price nand (same 3) ≤ price nand a := by
    have len : price nand (same 3) = 13 := by decide
    omega
  have no : ¬ shutters (same 3).s := by unfold shutters; decide
  exact no (f.2 _ ⟨y, fun r hr => Nat.le_trans tie (ha.2 r hr)⟩).1

theorem high_nor (B : Nat) (b : 28 ≤ B) : Forced (task nor high) B 0 noneFour := by
  apply gap.mpr
  refine ⟨high,⟨Nat.le_trans (show work nor high ≤ 28 by decide) b,
    show errors high high ≤ 0 by decide⟩,?_⟩
  intro y hy no
  have full : errors high y ≤ 0 := hy.2
  simp only [errors,high,same] at full
  have row : ∀ a : Row, miss 15 a = 0 → 17 ≤ body nor a := by decide
  have g := row y.s (by omega)
  change price nor high < price nor y
  have len : price nor high = 25 := by decide
  apply Nat.lt_of_not_ge
  intro cheap
  have eq := identical nor y (by omega)
  have f := first nor y
  have u : ∀ a : Row, miss 15 a = 0 → body nor a ≤ 17 → a = 15 := by decide
  have value := u y.s (by omega) (by omega)
  rw [eq,value] at no
  exact no negative.1

theorem flat_tie (B : Nat) (b : 12 ≤ B) :
    Best (task flat high) B 0 (same 7) ∧ Best (task flat high) B 0 high := by
  have lower : ∀ y, 12 ≤ price flat y := by
    intro y
    exact first flat y
  exact ⟨⟨⟨Nat.le_trans (show work flat (same 7) ≤ 12 by decide) b,
    show errors high (same 7) ≤ 0 by decide⟩,fun y _ => lower y⟩,
    ⟨⟨Nat.le_trans (show work flat high ≤ 12 by decide) b,
    show errors high high ≤ 0 by decide⟩,fun y _ => lower y⟩⟩

#print axioms base
#print axioms first
#print axioms uniform_price
#print axioms second
#print axioms identical
#print axioms active_optimum
#print axioms low_rows
#print axioms one_gate
#print axioms short_high
#print axioms high_nand
#print axioms twelve
#print axioms high_nor
#print axioms flat_tie
end FiniteCodes
