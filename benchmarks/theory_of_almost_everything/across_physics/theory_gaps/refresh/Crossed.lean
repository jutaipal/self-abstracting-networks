import Std

namespace Refresh

/- Each command delivers the requested bit on three tickets and its
   opposite on one. Crossed commands use the product of the ticket lists.
   Work with counts at a fixed common scale, with no division. -/
abbrev Surface (α : Type) := Bool → Bool → Bool → α

def bias (x : Bool → Int) (b : Bool) : Int := 3 * x b + x (!b)

theorem recover (x : Bool → Int) (b : Bool) :
    3 * bias x b - bias x (!b) = 8 * x b := by
  cases b <;> simp [bias] <;> omega

theorem unmix (x y : Bool → Int) (h : ∀ b, bias x b = bias y b) : x = y := by
  funext b
  have a := recover x b
  have c := recover y b
  rw [h,h] at a
  omega

def cross (f : Surface Int) (g o i : Bool) :=
  bias (fun a => bias (fun b => bias (f a b) i) o) g

theorem invertible (f h : Surface Int) : cross f = cross h ↔ f = h := by
  refine ⟨fun e => ?_, by rintro rfl; rfl⟩
  have v (o i : Bool) :
      (fun a => bias (fun b => bias (f a b) i) o) =
      (fun a => bias (fun b => bias (h a b) i) o) :=
    unmix _ _ (fun g => congrFun (congrFun (congrFun e g) o) i)
  have u (g i : Bool) :
      (fun b => bias (f g b) i) = (fun b => bias (h g b) i) :=
    unmix _ _ (fun o => congrFun (v o i) g)
  funext g o
  exact unmix _ _ (fun i => congrFun (u g i) o)

/-- Dropping an intervention can remove a dependence exactly, even
    when every cell has positive mass. The interface bit here is fair. -/
def pooled (f : Surface Int) (g o : Bool) := f g o false + f g o true

theorem missing_port :
    let h : Surface Int := fun _ _ i => if i then 3 else 1
    let q : Surface Int := fun _ _ _ => 2
    pooled h = pooled q ∧ cross h ≠ cross q := by
  intro h q
  refine ⟨rfl, fun e => ?_⟩
  have d := (invertible h q).mp e
  have bad : h false false false = q false false false := by rw [d]
  exact (by decide : (1 : Int) ≠ 2) bad

/-- At a fixed interface input the mixed difference detects failure
    of an additive response, including when single effects cancel. -/
def interaction (f : Bool → Bool → Int) :=
  f true true - f true false - f false true + f false false

theorem additive_iff (f : Bool → Bool → Int) :
    interaction f = 0 ↔ ∃ u v : Bool → Int, ∀ g o, f g o = u g + v o := by
  unfold interaction
  constructor
  · intro h
    refine ⟨fun g => f g false, fun o => f false o - f false false, ?_⟩
    intro g o
    cases g <;> cases o <;> simp <;> omega
  · rintro ⟨u,v,h⟩
    simp only [h]
    omega

theorem tag_contrast (f : Bool → Bool → Int) :
    interaction (fun g o => bias (fun a => bias (f a) o) g) =
    4 * interaction f := by
  simp [bias,interaction]
  omega

/-- A deterministic two-input mixer can look fair while costing no
    third input. The columns of its table are permutations. -/
theorem deterministic_joint :
    (∀ g r : Bool, ∃ o : Bool, xor g o = r ∧ ∀ b, xor g b = r → b = o) ∧
    (∀ o r : Bool, ∃ g : Bool, xor g o = r ∧ ∀ b, xor b o = r → b = g) ∧
    (∀ g o i j : Bool, (fun a b (_ : Bool) => xor a b) g o i =
                         (fun a b (_ : Bool) => xor a b) g o j) := by
  decide

#print axioms recover
#print axioms unmix
#print axioms invertible
#print axioms missing_port
#print axioms additive_iff
#print axioms tag_contrast
#print axioms deterministic_joint
end Refresh
