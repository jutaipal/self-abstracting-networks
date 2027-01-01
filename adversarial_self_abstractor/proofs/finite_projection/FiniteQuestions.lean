/-
The finite powerset case of Stone duality. An answer sheet describes
one point precisely when it respects the Boolean constants, joins and
meets. The last results characterize the effect of a lossy first cut.
-/
namespace FiniteQuestions

abbrev Question (X : Type) := X → Bool
abbrev Sheet (X : Type) := Question X → Bool
variable {X Y : Type}

def atPoint (x : X) : Sheet X := fun p => p x

structure Coherent (f : Sheet X) : Prop where
  bottom : f (fun _ => false) = false
  top : f (fun _ => true) = true
  join : ∀ p q : Question X, f (fun x => p x || q x) = (f p || f q)
  meet : ∀ p q : Question X, f (fun x => p x && q x) = (f p && f q)

theorem evaluation (x : X) : Coherent (atPoint x) :=
  ⟨rfl, rfl, fun _ _ => rfl, fun _ _ => rfl⟩

section PointDuality
variable [DecidableEq X]

def singletonQ (a : X) : Question X := fun x => decide (x = a)

private def anyPoint : List X → Question X
  | [] => fun _ => false
  | a :: l => fun x => singletonQ a x || anyPoint l x

private theorem on_list (x : X) (l : List X) (hx : x ∈ l) : anyPoint l x = true := by
  induction l with
  | nil => exact False.elim (List.not_mem_nil hx)
  | cons a l ih =>
    rcases List.mem_cons.mp hx with he | ht
    · subst a
      simp [anyPoint, singletonQ]
    · simp [anyPoint, ih ht]

/-- On a finite exhaustive list a true union contains a true singleton. -/
private theorem select (f : Sheet X) (h : Coherent f) (l : List X)
    (hall : f (anyPoint l) = true) : ∃ a, f (singletonQ a) = true := by
  induction l with
  | nil =>
    rw [anyPoint, h.bottom] at hall
    cases hall
  | cons a l ih =>
    rw [anyPoint, h.join, Bool.or_eq_true] at hall
    exact hall.elim (fun ha => ⟨a, ha⟩) ih

private theorem determines (f : Sheet X) (h : Coherent f) (a : X)
    (ha : f (singletonQ a) = true) : f = atPoint a := by
  funext p
  have he := h.meet (singletonQ a) p
  rw [ha, Bool.true_and] at he
  have one : (fun x => singletonQ a x && p x) = (fun x => singletonQ a x && p a) := by
    funext x
    by_cases hx : x = a
    · rw [hx]
    · simp [singletonQ, hx]
  rw [one] at he
  change f p = p a
  cases hp : p a
  · rw [hp] at he
    simp only [Bool.and_false, h.bottom] at he
    exact he.symm
  · rw [hp] at he
    simp only [Bool.and_true, ha] at he
    exact he.symm

theorem distinguishes (x y : X) (h : atPoint x = atPoint y) : x = y := by
  have hp := congrFun h (singletonQ y)
  simpa [atPoint, singletonQ] using hp

/-- No global choice. The caller provides a finite enumeration. -/
theorem finite_duality (l : List X) (all : ∀ x, x ∈ l) (f : Sheet X) :
    Coherent f ↔ ∃ a, f = atPoint a ∧ ∀ b, f = atPoint b → a = b := by
  constructor
  · intro h
    have ht : anyPoint l = fun _ => true := funext (fun x => on_list x l (all x))
    obtain ⟨a, ha⟩ := select f h l (ht.symm ▸ h.top)
    have he := determines f h a ha
    exact ⟨a, he, fun b hb => distinguishes a b (he.symm.trans hb)⟩
  · rintro ⟨a, rfl, _⟩
    exact evaluation a

end PointDuality

/-- The full answer sheet of a compressed state remembers exactly the cut. -/
theorem cut_iff [DecidableEq Y] (cut : X → Y) (x y : X) :
    atPoint (cut x) = atPoint (cut y) ↔ cut x = cut y :=
  ⟨distinguishes _ _, congrArg atPoint⟩

/-- This applies even if the postprocessor returns a program or functional. -/
theorem cannot_restore {Z : Type} (cut : X → Y) (post : Y → Z)
    (x y : X) (h : cut x = cut y) : post (cut x) = post (cut y) :=
  congrArg post h

/-- The new question has to access a distinction missed by the old cut. -/
theorem refine_iff [DecidableEq X] {Z : Type} (cut : X → Y) (ask : X → Z) :
    (∀ x y, (cut x, ask x) = (cut y, ask y) → x = y) ↔
    (∀ x y, cut x = cut y → x ≠ y → ask x ≠ ask y) := by
  constructor
  · exact fun h x y hc hn ha => hn (h x y (Prod.ext hc ha))
  · intro h x y he
    by_cases hxy : x = y
    · exact hxy
    · exact False.elim (h x y (congrArg Prod.fst he) hxy (congrArg Prod.snd he))

#print axioms evaluation
#print axioms distinguishes
#print axioms finite_duality
#print axioms cut_iff
#print axioms cannot_restore
#print axioms refine_iff
end FiniteQuestions
