import UnreasonableEffectivenessTwoLanguageBalanceTheory
open UnreasonableEffectivenessTwoLanguageBalanceTheory

-- Kael's obstruction is local to an observable. In this deterministic
-- four-state example one coordinate is unpredictable from itself,
-- while the other is a persistent, editable bit of memory.
namespace Projection
def step (p : Bool × Bool) := (p.2,p.2)
def edit (p : Bool × Bool) := (p.1,!p.2)
theorem oneFailsAnotherPersists :
    (¬ ∃ v, Closed step Prod.fst v) ∧
    Closed step Prod.snd id ∧
    (∀ p, (step (edit p)).2 ≠ (step p).2) := by
  refine ⟨?_,fun _ => rfl,?_⟩
  · exact (pure_symmetry_cannot_adapt_while_pure_chaos_cannot_persist
      step edit Prod.fst).2 (false,false) (false,true) rfl (by decide)
  · intro p
    cases p with
    | mk a b => cases a <;> cases b <;> decide

#print axioms oneFailsAnotherPersists
end Projection
