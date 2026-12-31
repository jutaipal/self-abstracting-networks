/-
  Cover a finite list of solutions by two consistent assignments to
  independent binary assumptions. A solution can leave assumptions free.
  This file does not formalise arbitrary logical consequence in ZF or HoTT.
-/
namespace SAN.FrameCover

variable {W I : Type}

/-- none allows either value. A row is one conjunctive requirement. -/
abbrev Need (W I : Type) := W → I → Option Bool

def supports (r : Need W I) (frame : I → Bool) (w : W) : Prop :=
  ∀ i b, r w i = some b → frame i = b

def apart (r : Need W I) (x y : W) : Prop :=
  ∃ i b d, r x i = some b ∧ r y i = some d ∧ b ≠ d

def coloring (r : Need W I) (xs : List W) (color : W → Bool) : Prop :=
  ∀ x ∈ xs, ∀ y ∈ xs, apart r x y → color x ≠ color y

/-- For a color class, set each bit to true only if requested. -/
def build (r : Need W I) (xs : List W) (color : W → Bool) (k : Bool) (i : I) : Bool :=
  xs.any fun x => decide (color x = k) && decide (r x i = some true)

theorem separated (r : Need W I) (xs : List W) (pair : Bool → I → Bool)
    (route : W → Bool) (h : ∀ w ∈ xs, supports r (pair (route w)) w) :
    coloring r xs route := by
  intro x hx y hy clash same
  obtain ⟨i, b, d, xreq, yreq, ne⟩ := clash
  have xb := h x hx i b xreq
  rw [same] at xb
  exact ne (xb.symm.trans (h y hy i d yreq))

theorem realise (r : Need W I) (xs : List W) (color : W → Bool)
    (h : coloring r xs color) (x : W) (hx : x ∈ xs) :
    supports r (build r xs color (color x)) x := by
  intro i b req
  cases b with
  | true =>
    unfold build
    apply List.any_eq_true.mpr
    refine ⟨x, hx, ?_⟩
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨True.intro, req⟩
  | false =>
    cases heq : build r xs color (color x) i with
    | false => rfl
    | true =>
      unfold build at heq
      obtain ⟨y, hy, both⟩ := List.any_eq_true.mp heq
      simp only [Bool.and_eq_true, decide_eq_true_eq] at both
      obtain ⟨same, yr⟩ := both
      have clash : apart r y x :=
        ⟨i, true, false, yr, req, fun e => Bool.false_ne_true e.symm⟩
      exact False.elim (h y hy x hx clash same)

/-- The router is part of the witness. A single assignment may be used twice. -/
theorem two_iff (r : Need W I) (xs : List W) :
    (∃ (pair : Bool → I → Bool) (route : W → Bool),
      ∀ x ∈ xs, supports r (pair (route x)) x) ↔
    (∃ color : W → Bool, coloring r xs color) := by
  constructor
  · rintro ⟨pair, route, h⟩
    exact ⟨route, separated r xs pair route h⟩
  · rintro ⟨color, h⟩
    exact ⟨build r xs color, color, realise r xs color h⟩

theorem one_iff (r : Need W I) (xs : List W) :
    (∃ frame : I → Bool, ∀ x ∈ xs, supports r frame x) ↔
    (∀ x ∈ xs, ∀ y ∈ xs, ¬ apart r x y) := by
  constructor
  · rintro ⟨frame, h⟩ x hx y hy clash
    exact separated r xs (fun _ => frame) (fun _ => false) h x hx y hy clash rfl
  · intro h
    have col : coloring r xs (fun _ => false) :=
      fun x hx y hy bad => False.elim (h x hx y hy bad)
    exact ⟨build r xs (fun _ => false) false, realise r xs (fun _ => false) col⟩

/-- Even a triangle of incompatible requirements obstructs two frames. -/
theorem triangle_blocks_two (r : Need W I) (xs : List W)
    (x y z : W) (hx : x ∈ xs) (hy : y ∈ xs) (hz : z ∈ xs)
    (xy : apart r x y) (yz : apart r y z) (zx : apart r z x) :
    ¬ ∃ (pair : Bool → I → Bool) (route : W → Bool),
      ∀ w ∈ xs, supports r (pair (route w)) w := by
  intro cover
  obtain ⟨k, h⟩ := (two_iff r xs).mp cover
  have a := h x hx y hy xy
  have b := h y hy z hz yz
  have c := h z hz x hx zx
  revert a b c
  cases k x <;> cases k y <;> cases k z <;> intro a b c <;> contradiction

/-- A solution may have several proof routes with different requirements.
    Keep the chosen route as evidence. No choice from mere existence is needed.
    Enable only routes already checked for the current tolerance and cost. -/
theorem alternatives_iff (xs : List W) (allowed : W → (I → Option Bool) → Prop) :
    (∃ (pair : Bool → I → Bool) (assign : W → Bool) (r : Need W I),
       ∀ w ∈ xs, allowed w (r w) ∧ supports r (pair (assign w)) w) ↔
    (∃ r : Need W I, (∀ w ∈ xs, allowed w (r w)) ∧
       ∃ color : W → Bool, coloring r xs color) := by
  constructor
  · rintro ⟨pair, assign, r, h⟩
    exact ⟨r, fun w hw => (h w hw).1, assign,
      separated r xs pair assign (fun w hw => (h w hw).2)⟩
  · rintro ⟨r, ok, color, h⟩
    exact ⟨build r xs color, color, r,
      fun w hw => ⟨ok w hw, realise r xs color h w hw⟩⟩

end SAN.FrameCover

#print axioms SAN.FrameCover.separated
#print axioms SAN.FrameCover.realise
#print axioms SAN.FrameCover.two_iff
#print axioms SAN.FrameCover.one_iff
#print axioms SAN.FrameCover.triangle_blocks_two
#print axioms SAN.FrameCover.alternatives_iff
