import Readout

namespace FiniteCodes
abbrev Visible := Fin 8
abbrev Test := Fin 4

def complete (a : Visible) (last : Bool) : Row :=
  ⟨a.val + (if last then 8 else 0),by split <;> omega⟩

def effect (i : Test) (r : Row) : Bool :=
  match i.val with
  | 0 => decide (grade r 0 + (grade r 3 + 2) ≠ (grade r 1 + 1) + (grade r 2 + 1))
  | 1 => decide (16 - grade r 1 > 16 - grade r 0 ∨ 16 - grade r 3 > 16 - grade r 2)
  | 2 => decide (visible r 0 ≠ visible r 1 ∨ visible r 2 ≠ visible r 3)
  | _ => parity (bit r 0) (bit r 1) (bit r 2) (bit r 3)

theorem correct_effect : ∀ r : Row,
    (effect 0 r = true ↔ shutters r) ∧ (effect 1 r = true ↔ excess r) ∧
    (effect 2 r = true ↔ splitNext r) ∧ (effect 3 r = true ↔ odd r) := by
  unfold shutters excess splitNext odd
  decide

theorem hidden : ∀ (a : Visible) (i : Fin 3),
    grade (complete a false) i.val = grade (complete a true) i.val := by decide

def sensitive (i : Test) (a : Visible) : Bool :=
  effect i (complete a false) != effect i (complete a true)

/-- Exactly when the fourth response matters. The integer naming of a
    prefix is little endian. The agreement test always needs the last bit. -/
theorem missing_cases : ∀ a : Visible,
    (sensitive 0 a = true ↔ a ≠ 1 ∧ a ≠ 6) ∧
    (sensitive 1 a = true ↔ a = 4 ∨ a = 6 ∨ a = 7) ∧
    (sensitive 2 a = true ↔ a = 0 ∨ a = 3 ∨ a = 4 ∨ a = 7) ∧
    sensitive 3 a = true := by decide

/-- With both hidden values counted once, a single prediction based
    on the common record gets exactly one right when the labels differ. -/
theorem paired (i : Test) (a : Visible) (pred : Bool) (h : sensitive i a = true) :
    hit pred (effect i (complete a false)) + hit pred (effect i (complete a true)) = 1 := by
  unfold sensitive at h
  cases p : effect i (complete a false) <;> cases q : effect i (complete a true) <;>
    cases pred <;> simp [p,q,hit] at h ⊢

def answer (a : Test → Visible) (z : Test → Bool) (i : Test) :=
  effect i (complete (a i) (z i))

/-- Each permitted probe reveals the last bit of one instrument. A
    transcript is sufficient if all completions matching it give the same
    answers. This applies to a transcript reached adaptively as well. -/
def Enough (a : Test → Visible) (z : Test → Bool) (asked : Test → Prop) :=
  ∀ y, (∀ i, asked i → y i = z i) → answer a y = answer a z

theorem minimal (a : Test → Visible) (z : Test → Bool) (asked : Test → Prop) :
    Enough a z asked ↔ ∀ i, sensitive i (a i) = true → asked i := by
  constructor
  · intro ok i needs
    apply Classical.byContradiction
    intro absent
    let flip := fun j => if j = i then !(z j) else z j
    have sameAsked : ∀ j, asked j → flip j = z j := by
      intro j hj
      have jn : j ≠ i := fun eq => absent (eq ▸ hj)
      simp [flip,jn]
    have sameAnswer := congrFun (ok flip sameAsked) i
    simp only [answer,flip,if_pos rfl] at sameAnswer
    have diff : effect i (complete (a i) false) ≠ effect i (complete (a i) true) := by
      simpa [sensitive] using needs
    cases h : z i
    · rw [h] at sameAnswer
      exact diff sameAnswer.symm
    · rw [h] at sameAnswer
      exact diff sameAnswer
  · intro covers y hy
    funext i
    unfold answer
    by_cases need : sensitive i (a i) = true
    · rw [hy i (covers i need)]
    · have eq : effect i (complete (a i) false) = effect i (complete (a i) true) := by
        simpa [sensitive] using need
      cases y i <;> cases z i <;> first | rfl | exact eq | exact eq.symm

#print axioms correct_effect
#print axioms hidden
#print axioms missing_cases
#print axioms paired
#print axioms minimal
end FiniteCodes
