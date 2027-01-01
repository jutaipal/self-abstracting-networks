/- What is identifiable with anonymous action labels? No imports.
   A world fixes the answers of the apparatus. A policy can pick the
   next intervention from the entire preceding transcript. -/
namespace UrHASA.Grounding
set_option autoImplicit false

inductive Policy (Q A : Type) where
  | stop (output : Bool)
  | ask (q : Q) (next : A → Policy Q A)

variable {Q A : Type}

def run (world : Q → A) : Policy Q A → Bool
  | .stop b => b
  | .ask q next => run world (next (world q))

theorem indistinguishable {u v : Q → A} (h : ∀ q, u q = v q)
    (p : Policy Q A) : run u p = run v p := by
  induction p with
  | stop => rfl
  | ask q next ih =>
    rw [run, run, h q]
    exact ih _

/-- With exactly two fixed deterministic worlds, if any finite adaptive
    policy succeeds then a single preselected intervention also suffices. -/
theorem orientation_iff [DecidableEq A] (u v : Q → A) :
    (∃ p, run u p = true ∧ run v p = false) ↔ ∃ q, u q ≠ v q := by
  constructor
  · rintro ⟨p,h,k⟩
    apply Classical.byContradiction
    intro bad
    have he : ∀ q, u q = v q := fun q =>
      Classical.byContradiction (fun ne => bad ⟨q,ne⟩)
    exact Bool.noConfusion (h.symm.trans ((indistinguishable he p).trans k))
  · rintro ⟨q,ne⟩
    refine ⟨.ask q (fun a => .stop (decide (a = u q))), ?_, ?_⟩
    · simp [run]
    · simp [run,Ne.symm ne]

/-- A common relabelling of both polarities preserves conflict. -/
theorem sign_symmetry (a b : Bool) : (a ≠ b) ↔ ((!a) ≠ (!b)) := by
  cases a <;> cases b <;> decide

/-- A separating pulse breaks the symmetry only if passing an extra
    marker has a stable interpretation across the two possible worlds. -/
theorem pulse_distinguishes (u v : Q → Bool × Bool) (q : Q)
    (swap : v q = ((u q).2,(u q).1)) (split : (u q).1 ≠ (u q).2) :
    ∃ p, run u p = true ∧ run v p = false := by
  apply (orientation_iff u v).mpr
  refine ⟨q, ?_⟩
  intro eq
  exact split (congrArg Prod.fst (eq.trans swap))

/-- For disjunctive channels, observing all singleton interventions
    determines every larger intervention, including the previously unseen ones. -/
def hit (enabled active : Q → Prop) : Prop := ∃ i, active i ∧ enabled i

theorem singleton_suffices (a b : Q → Prop)
    (h : ∀ j, hit a (fun i => i = j) ↔ hit b (fun i => i = j))
    (active : Q → Prop) : hit a active ↔ hit b active := by
  have he : ∀ i, a i ↔ b i := by
    intro j
    simpa [hit] using h j
  exact ⟨fun ⟨i,x,y⟩ => ⟨i,x,(he i).mp y⟩,
    fun ⟨i,x,y⟩ => ⟨i,x,(he i).mpr y⟩⟩

/-- If every channel is initially open, removing just one path j is
    undetectable by any mask other than the singleton j. -/
theorem singleton_necessary (j : Q) (active : Q → Prop)
    (fires : hit (fun _ => True) active) (silent : ¬hit (fun i => i ≠ j) active) :
    ∀ i, active i ↔ i = j := by
  have only : ∀ i, active i → i = j := fun i hi =>
    Classical.byContradiction (fun h => silent ⟨i,hi,h⟩)
  obtain ⟨k,hk,_⟩ := fires
  have kj := only k hk
  exact fun i => ⟨only i, fun ij => (kj.trans ij.symm) ▸ hk⟩

end UrHASA.Grounding
