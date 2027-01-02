import Design
import Origin

namespace Refresh
open Design Design.Route

/-- Three different places to take one fair bit, with the same conditional
    table of observations. The response rule may depend on every tag.
    The hypotheses agree even if the experimenter sets the true inputs
    directly. This is stronger than just matching the untagged marginal. -/
def reservoir (p : Port) (g o i : Bool) := match p with
  | .field => g
  | .memory => o
  | .seam => i

def tickets (f : Bool → Int) (p : Port) : Int :=
  let t := fun g o i => f (reservoir p g o i)
  t false false false + t false false true + t false true false + t false true true +
  t true false false + t true false true + t true true false + t true true true

theorem fair (p : Port) (f : Bool → Int) : tickets f p = 4*f false + 4*f true := by
  cases p <;> simp [tickets,reservoir] <;> omega

def realized (k : Bool → Kernel) (p : Port) : Kernel := fun g o i x y =>
  tickets (fun b => k b g o i x y) p

theorem same_supply (k : Bool → Kernel) (p q : Port) : realized k p = realized k q := by
  funext g o i x y
  simp only [realized,fair]

theorem hidden_origin (k : Bool → Kernel) :
    ¬ Attribution.CanTell (fun p a => scan (realized k p) = a) (fun p => p) := by
  intro h
  have e := (Attribution.criterion _ _).mp h Port.field Port.memory _
    (congrArg scan (same_supply k Port.field Port.memory)) rfl
  contradiction

/-- The two opposite hidden-bit responses need distinct inputs somewhere
    in any deterministic realization at this fixed measured triple. -/
theorem innovation_needed {S : Type} (k : Bool → S) (h : k true ≠ k false) :
    (¬ ∃ z : S, ∀ b, k b = z) ∧
    ∀ (A : Type) (factor : Bool → A) (run : A → S),
      (∀ b, run (factor b) = k b) → factor true ≠ factor false := by
  constructor
  · rintro ⟨z,hz⟩
    exact h ((hz true).trans (hz false).symm)
  · intro A factor run e same
    exact h ((e true).symm.trans ((congrArg run same).trans (e false)))

/-- Exact expected deviations in counts per 64. The delivered bits are
    independently correct 3/4 of the time. XOR multiplies the biases.
    A fair switch instead averages the undimmed single-input responses. -/
def joint (a : Setting) := 8 * level GO false a
def switchMean (a : Setting) := 8 * (level G false a + level O false a)
def extra : Setting := (true,true,false)

theorem alias (a : Setting) (h : a = a₀ ∨ a = a₁ ∨ a = b₀ ∨ a = b₁) :
    joint a = switchMean a + 8 := by
  rcases h with rfl|rfl|rfl|rfl <;> decide

theorem new_arm :
    joint a₀ - joint extra = 0 ∧ switchMean a₀ - switchMean extra = -32 := by decide

theorem separates_switch (x : Int) (h : -6 ≤ x ∧ x ≤ 6) :
    ¬ ((-32 - 6 ≤ x ∧ x ≤ -32 + 6) ∨ (32 - 6 ≤ x ∧ x ≤ 32 + 6)) := by omega

#print axioms fair
#print axioms same_supply
#print axioms hidden_origin
#print axioms innovation_needed
#print axioms alias
#print axioms new_arm
#print axioms separates_switch
end Refresh
