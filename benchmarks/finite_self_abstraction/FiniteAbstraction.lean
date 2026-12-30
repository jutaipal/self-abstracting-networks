/-
Finite abstraction as preservation of attainable decisions.
Standalone, no mathlib. All sets of cases and continuations are explicitly finite.
A continuation is a plan, possibly including probes and a contingent decision.
It may inspect ONLY the retained code, subsequent observations and authorised
side information. Its total resource bound and risk tolerance are external inputs.
The input table is assumed valid. These statements do not certify its estimation.
-/
namespace FiniteAbstraction

variable {n m k : Nat}

/-- Bounded finite plan menu. Every case must have a permitted plan in this menu. -/
def Covers (ok : Fin n → Fin m → Prop) (k : Nat) : Prop :=
  ∃ menu : Fin k → Fin m, ∀ x, ∃ i, ok x (menu i)

/-- A k-state interpreter can realise the required behaviour at every case. -/
def Factors (ok : Fin n → Fin m → Prop) (k : Nat) : Prop :=
  ∃ (encode : Fin n → Fin k) (decode : Fin k → Fin m), ∀ x, ok x (decode (encode x))

/-- Exact for state count. A short encoding of the selector is a separate objective. -/
theorem factor_iff_cover (ok : Fin n → Fin m → Prop) :
    Factors ok k ↔ Covers ok k := by
  constructor
  · rintro ⟨enc, dec, h⟩
    exact ⟨dec, fun x => ⟨enc x, h x⟩⟩
  · rintro ⟨menu, h⟩
    exact ⟨fun x => Classical.choose (h x), menu, fun x => Classical.choose_spec (h x)⟩

/-- A common code for the cases in C needs a single acceptable continuation. -/
def CanPool (C : Fin n → Prop) (ok : Fin n → Fin m → Prop) : Prop :=
  ∃ a, ∀ x, C x → ok x a

/-- An adversary can defeat each pooled choice iff no pooled choice exists.
    The failing example can depend on the choice. -/
theorem split_witness (C : Fin n → Prop) (ok : Fin n → Fin m → Prop) :
    ¬ CanPool C ok ↔ ∀ a, ∃ x, C x ∧ ¬ ok x a := by
  classical
  constructor
  · intro h a
    apply Classical.byContradiction
    intro noWitness
    apply h
    refine ⟨a, ?_⟩
    intro x hx
    exact Classical.byContradiction (fun notOK => noWitness ⟨x,hx,notOK⟩)
  · rintro counter ⟨a, good⟩
    obtain ⟨x,hx,fail⟩ := counter a
    exact fail (good x hx)

/-- Maximal allowable loss of value, with a separate admissibility predicate.
    V is higher-is-better. The candidate and comparison plans use the same budget. -/
def Good (legal : Fin n → Fin m → Prop) (V : Fin n → Fin m → Int)
    (eps : Nat) (x : Fin n) (a : Fin m) : Prop :=
  legal x a ∧ ∀ b, legal x b → V x b ≤ V x a + (eps : Int)

/-- Safe merge under simultaneous lower and upper bounds on feasible plan values. -/
theorem robust_pool
    (C : Fin n → Prop) (legal : Fin n → Fin m → Prop)
    (lo V hi : Fin n → Fin m → Int) (eps : Nat)
    (bounds : ∀ x a, lo x a ≤ V x a ∧ V x a ≤ hi x a)
    (cert : ∃ a, ∀ x, C x → legal x a ∧
        ∀ b, legal x b → hi x b ≤ lo x a + (eps : Int)) :
    CanPool C (Good legal V eps) := by
  obtain ⟨a,h⟩ := cert
  refine ⟨a, ?_⟩
  intro x hx
  refine ⟨(h x hx).1, ?_⟩
  intro b hb
  have hh := (h x hx).2 b hb
  have hb' := (bounds x b).2
  have ha' := (bounds x a).1
  omega

/-- Provably unsafe merge. Failure of both interval tests leaves the question open. -/
theorem robust_split
    (C : Fin n → Prop) (legal : Fin n → Fin m → Prop)
    (lo V hi : Fin n → Fin m → Int) (eps : Nat)
    (bounds : ∀ x a, lo x a ≤ V x a ∧ V x a ≤ hi x a)
    (cert : ∀ a, ∃ x, C x ∧ (¬legal x a ∨
        ∃ b, legal x b ∧ hi x a + (eps : Int) < lo x b)) :
    ¬ CanPool C (Good legal V eps) := by
  apply (split_witness C _).mpr
  intro a
  obtain ⟨x,hx,bad⟩ := cert a
  refine ⟨x,hx,?_⟩
  rintro ⟨ha,good⟩
  rcases bad with illegal | ⟨b,hb,better⟩
  · exact illegal ha
  · have hh := good b hb
    have h1 := (bounds x a).2
    have h2 := (bounds x b).1
    omega

/-- Values lost along two independently certified revisions add. The plans
    must be evaluated against the same cases, evaluation metric and budget. -/
theorem compose_regret (V : Fin n → Fin m → Int)
    (first middle last : Fin n → Fin m) (e1 e2 : Nat)
    (h1 : ∀ x, V x (first x) ≤ V x (middle x) + (e1 : Int))
    (h2 : ∀ x, V x (middle x) ≤ V x (last x) + (e2 : Int)) :
    ∀ x, V x (first x) ≤ V x (last x) + ((e1 + e2 : Nat) : Int) := by
  intro x
  have := h1 x
  have := h2 x
  omega

/-- Pairwise merge tests miss a joint obstruction: case i permits all except i. -/
def tri (x a : Fin 3) : Prop := x ≠ a

theorem pairwise_but_not_joint :
    (∀ x y : Fin 3, ∃ a : Fin 3, tri x a ∧ tri y a) ∧
    ¬ CanPool (fun _ => True) tri := by
  constructor
  · unfold tri
    decide
  · rintro ⟨a,h⟩
    exact h a trivial rfl

/-- Every single plan fails somewhere, yet a two-state abstraction suffices. -/
theorem two_states_are_enough :
    Factors tri 2 ∧ ¬ Factors tri 1 := by
  constructor
  · apply (factor_iff_cover _).mpr
    refine ⟨fun i => i.castSucc, ?_⟩
    unfold tri
    decide
  · rintro ⟨enc, dec, h⟩
    have hzero : enc (dec 0) = 0 := Subsingleton.elim _ _
    have hh := h (dec 0)
    rw [hzero] at hh
    exact hh rfl

#print axioms factor_iff_cover
#print axioms split_witness
#print axioms robust_pool
#print axioms robust_split
#print axioms compose_regret
#print axioms pairwise_but_not_joint
#print axioms two_states_are_enough
end FiniteAbstraction
