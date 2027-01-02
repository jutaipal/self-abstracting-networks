import Std

/- Only the actual programs, execution costs, errors and lengths matter.
   A feasible witness is required. No sentinel value for an empty class. -/
namespace BudgetMDL
variable {M : Type}

structure Task (M : Type) where
  work : M → Nat
  loss : M → Nat
  bits : M → Nat

def Fits (t : Task M) (B e : Nat) (m : M) :=
  t.work m ≤ B ∧ t.loss m ≤ e

def Best (t : Task M) (B e : Nat) (m : M) :=
  Fits t B e m ∧ ∀ r, Fits t B e r → t.bits m ≤ t.bits r

def Forced (t : Task M) (B e : Nat) (P : M → Prop) :=
  (∃ m, Best t B e m) ∧ ∀ m, Best t B e m → P m

variable {t : Task M} {B e : Nat} {P Q : M → Prop}

/-- Descent terminates at natural bit lengths. The catalogue need not
    have been exhaustively listed to use the result. -/
theorem attain (m : M) (ok : Fits t B e m) : ∃ a, Best t B e a := by
  classical
  suffices aux : ∀ k : Nat, ∀ x, Fits t B e x → t.bits x ≤ k → ∃ a, Best t B e a from
    aux _ m ok (Nat.le_refl _)
  intro k
  induction k with
  | zero =>
    intro x hx lx
    exact ⟨x,hx,fun _ _ => Nat.le_trans lx (Nat.zero_le _)⟩
  | succ k ih =>
    intro x hx lx
    by_cases smaller : ∃ r, Fits t B e r ∧ t.bits r < t.bits x
    · obtain ⟨r,hr,lr⟩ := smaller
      exact ih r hr (by omega)
    · refine ⟨x,hx,fun r hr => ?_⟩
      exact Nat.le_of_not_lt (fun h => smaller ⟨r,hr,h⟩)

/-- One affordable witness strictly beating every feasible countermodel
    suffices, even if the witness itself has a cheaper replacement. -/
theorem gap : Forced t B e P ↔
    ∃ x, Fits t B e x ∧ ∀ y, Fits t B e y → ¬ P y → t.bits x < t.bits y := by
  constructor
  · rintro ⟨⟨x,hx⟩,all⟩
    refine ⟨x,hx.1,fun y hy neg => ?_⟩
    apply Nat.lt_of_not_ge
    intro tie
    exact neg (all y ⟨hy,fun r hr => Nat.le_trans tie (hx.2 r hr)⟩)
  · rintro ⟨x,hx,strict⟩
    refine ⟨attain x hx,fun y hy => ?_⟩
    classical
    exact Classical.byContradiction (fun no =>
      Nat.not_lt_of_ge (hy.2 x hx) (strict y hy.1 no))

theorem simultaneous : Forced t B e (fun x => P x ∧ Q x) ↔
    Forced t B e P ∧ Forced t B e Q := by
  constructor
  · rintro ⟨h,f⟩
    exact ⟨⟨h,fun x hx => (f x hx).1⟩,⟨h,fun x hx => (f x hx).2⟩⟩
  · rintro ⟨⟨h,f⟩,⟨_,g⟩⟩
    exact ⟨h,fun x hx => ⟨f x hx,g x hx⟩⟩

def reprice (t : Task M) (tax : M → Nat) : Task M :=
  {t with bits := fun m => t.bits m + tax m}

/-- Exact robustness to any per-program overhead of up to d bits.
    The adversary can spend all d bits on P and spare every countermodel.
    This is a bounded padding model, not an arbitrary change of interpreter. -/
theorem portable (d : Nat) :
    (∀ tax : M → Nat, (∀ m, tax m ≤ d) → Forced (reprice t tax) B e P) ↔
    ∃ x, Fits t B e x ∧ ∀ y, Fits t B e y → ¬ P y → t.bits x + d < t.bits y := by
  classical
  constructor
  · intro h
    let tax := fun m => if P m then d else 0
    have f := h tax (by intro m; unfold tax; split <;> omega)
    obtain ⟨x,hx⟩ := f.1
    have pos := f.2 x hx
    refine ⟨x,hx.1,fun y hy neg => ?_⟩
    have strict : (reprice t tax).bits x < (reprice t tax).bits y := by
      apply Nat.lt_of_not_ge
      intro tie
      exact neg (f.2 y ⟨hy,fun z hz => Nat.le_trans tie (hx.2 z hz)⟩)
    simpa [reprice,tax,pos,neg] using strict
  · rintro ⟨x,hx,h⟩ tax bound
    apply gap.mpr
    refine ⟨x,hx,fun y hy neg => ?_⟩
    have strict := h y hy neg
    have bx := bound x
    simp only [reprice]
    omega

/-- A replacement with the same or lower loss, work and price rules out
    necessity of an internal cause at every budget and tolerance. -/
theorem substitute (swap : M → M)
    (other : ∀ x, P x → ¬ P (swap x))
    (loss : ∀ x, P x → t.loss (swap x) ≤ t.loss x)
    (work : ∀ x, P x → t.work (swap x) ≤ t.work x)
    (bits : ∀ x, P x → t.bits (swap x) ≤ t.bits x) :
    ¬ Forced t B e P := by
  intro f
  obtain ⟨x,hx⟩ := f.1
  have px := f.2 x hx
  exact other x px (f.2 (swap x) ⟨⟨Nat.le_trans (work x px) hx.1.1,
    Nat.le_trans (loss x px) hx.1.2⟩,fun r hr => Nat.le_trans (bits x px) (hx.2 r hr)⟩)

#print axioms attain
#print axioms gap
#print axioms simultaneous
#print axioms portable
#print axioms substitute
end BudgetMDL
