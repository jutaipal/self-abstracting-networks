import Std
/- A new hypothesis is identified relative to an observation map.
   Each hypothesis is already a semantic equivalence class of programs.
   A decoder includes any fixed training history, prior and random seed. -/
namespace OneObservation

variable {H X Y : Type}

def UniqueAt (obs : H → X → Y) (x : X) (h : H) : Prop :=
  ∀ g, obs g x = obs h x → g = h

theorem obstruction (obs : H → X → Y) (x : X) (h g : H)
    (different : g ≠ h) (same : obs g x = obs h x) (decode : Y → H) :
    decode (obs h x) ≠ h ∨ decode (obs g x) ≠ g := by
  by_cases hit : decode (obs h x) = h
  · right
    intro win
    exact different (win.symm.trans ((congrArg decode same).trans hit))
  · exact Or.inl hit

theorem sufficient (obs : H → X → Y) (x : X) (h : H)
    (unique : UniqueAt obs x h) (decode : Y → H)
    (fits : obs (decode (obs h x)) x = obs h x) :
    decode (obs h x) = h := unique _ fits

theorem refinement {B : Type} (obs : H → X → Y) (quantise : Y → B)
    (x : X) (h : H)
    (unique : UniqueAt (fun f a => quantise (obs f a)) x h) :
    UniqueAt obs x h := by
  intro g heq
  exact unique g (congrArg quantise heq)

theorem bit_ceiling (obs : H → X → Bool) (x : X) (decode : Bool → H)
    (h : H) (hit : decode (obs h x) = h) :
    h = decode false ∨ h = decode true := by
  cases e : obs h x with
  | false => exact Or.inl (hit.symm.trans (congrArg decode e))
  | true => exact Or.inr (hit.symm.trans (congrArg decode e))

-- Outside any fixed grammar even a perfect scalar measurement cannot
-- distinguish a function from the same function plus a vanishing term.
theorem open_world (f : Int → Int) (x : Int) :
    ∃ g : Int → Int, g x = f x ∧ g (x + 1) ≠ f (x + 1) := by
  refine ⟨fun t => f t + (t - x), ?_, ?_⟩
  · simp
  · simp only
    omega

end OneObservation
