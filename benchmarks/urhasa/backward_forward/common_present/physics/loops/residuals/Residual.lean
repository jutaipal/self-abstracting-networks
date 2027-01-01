import Std

/- A measurement is an oriented edge. Distinct edges can have identical ends.
   All gaps and deterministic error budgets here are in integer ticks.
   The statistical model and the choice of coordinate are separate. -/
namespace Residual
variable {V E : Type} (lo hi : E → V)

def Gradient (d : E → Int) : Prop :=
  ∃ f : V → Int, ∀ e, d e = f (hi e) - f (lo e)

def Fits (y p : E → Int) : Prop :=
  Gradient lo hi (fun e => y e - p e)

/-- Exact observational equivalence after allowing arbitrary changes in potentials. -/
theorem indistinguishable {y p : E → Int} (hp : Fits lo hi y p) (q : E → Int) :
    Fits lo hi y q ↔ Gradient lo hi (fun e => p e - q e) := by
  obtain ⟨f, hf⟩ := hp
  constructor
  · rintro ⟨g,hg⟩
    refine ⟨fun v => g v - f v, ?_⟩
    intro e
    specialize hf e
    specialize hg e
    dsimp only at hf hg ⊢
    omega
  · rintro ⟨g,hg⟩
    refine ⟨fun v => f v + g v, ?_⟩
    intro e
    specialize hf e
    specialize hg e
    dsimp only at hf hg ⊢
    omega

/-- A coherent energy change is invisible to difference consistency checks. -/
theorem coherent {y : E → Int} (hy : Gradient lo hi y) (g : V → Int) :
    Gradient lo hi (fun e => y e + (g (hi e) - g (lo e))) := by
  obtain ⟨f, hf⟩ := hy
  refine ⟨fun v => f v + g v, ?_⟩
  intro e
  specialize hf e
  dsimp only
  omega

/-- The last two indices give signed sum of readings and sum of error allowances.
    Reversing a step changes the sign of its reading only. -/
inductive Walk (use : E → Prop) (y tol : E → Int) (start : V) :
    V → Int → Int → Prop where
  | here : Walk use y tol start start 0 0
  | fwd {s k : Int} (e : E) : use e → Walk use y tol start (lo e) s k →
      Walk use y tol start (hi e) (s + y e) (k + tol e)
  | rev {s k : Int} (e : E) : use e → Walk use y tol start (hi e) s k →
      Walk use y tol start (lo e) (s - y e) (k + tol e)

def Within (y tol p : E → Int) : Prop :=
  ∃ f : V → Int, ∀ e,
    -tol e ≤ y e - p e - (f (hi e) - f (lo e)) ∧
     y e - p e - (f (hi e) - f (lo e)) ≤ tol e

theorem telescope {y tol : E → Int} {use : E → Prop} {a b : V} {s k : Int}
    (w : Walk lo hi use y tol a b s k) (f : V → Int)
    (bound : ∀ e, use e →
      -tol e ≤ y e - (f (hi e) - f (lo e)) ∧
      y e - (f (hi e) - f (lo e)) ≤ tol e) :
    -k ≤ s - (f b - f a) ∧ s - (f b - f a) ≤ k := by
  induction w with
  | here => constructor <;> omega
  | fwd e he _ ih =>
    have := bound e he
    constructor <;> omega
  | rev e he _ ih =>
    have := bound e he
    constructor <;> omega

def Failure (use : E → Prop) (y tol : E → Int) : Prop :=
  ∃ a s k, Walk lo hi use y tol a a s k ∧ (s < -k ∨ k < s)

theorem must_touch {y tol p : E → Int} {use : E → Prop}
    (fail : Failure lo hi use y tol) (hp : Within lo hi y tol p)
    (miss : ∀ e, use e → p e = 0) : False := by
  obtain ⟨a,s,k,w,bad⟩ := fail
  obtain ⟨f,h⟩ := hp
  have bound := telescope lo hi w f (by
    intro e he
    have t := h e
    rw [miss e he, Int.sub_zero] at t
    exact t)
  omega

/-- Two failed checks with disjoint measurement supports exclude any one bad line. -/
theorem no_single_line {y tol p : E → Int} {A B : E → Prop}
    (ha : Failure lo hi A y tol) (hb : Failure lo hi B y tol)
    (disjoint : ∀ e, A e → B e → False) (hp : Within lo hi y tol p)
    (j : E) (only : ∀ e, e ≠ j → p e = 0) : False := by
  have h : ¬ A j := by
    intro hj
    apply must_touch lo hi hb hp
    intro e he
    apply only e
    intro eq
    subst e
    exact disjoint j hj he
  apply must_touch lo hi ha hp
  intro e he
  apply only e
  intro eq
  subst e
  exact h he

def Avoids (use : E → Prop) (v : V) : Prop :=
  ∀ e, use e → lo e ≠ v ∧ hi e ≠ v

/-- If all corrections are local to a single vertex, it must be the only
    common vertex of the two failed checks. Existence is a separate premise. -/
theorem locate [DecidableEq V] {y tol p : E → Int} {A B : E → Prop} {v u : V}
    (ha : Failure lo hi A y tol) (hb : Failure lo hi B y tol)
    (intersection : ∀ x, x ≠ v → Avoids lo hi A x ∨ Avoids lo hi B x)
    (hp : Within lo hi y tol p)
    (locality : ∀ e, lo e ≠ u → hi e ≠ u → p e = 0) : u = v := by
  by_cases eq : u = v
  · exact eq
  rcases intersection u eq with h|h
  · exact False.elim (must_touch lo hi ha hp
      (fun e he => locality e (h e he).1 (h e he).2))
  · exact False.elim (must_touch lo hi hb hp
      (fun e he => locality e (h e he).1 (h e he).2))

/-- A doublet's signed separation transfers between two different neighbours. -/
theorem transfer (a b m n : Int) :
    (m - a) - (m - b) = (n - a) - (n - b) := by omega

#print axioms indistinguishable
#print axioms coherent
#print axioms telescope
#print axioms must_touch
#print axioms no_single_line
#print axioms locate
#print axioms transfer
end Residual
