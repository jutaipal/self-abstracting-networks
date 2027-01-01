import Std

/- A local grammar can be recovered from its observed productions when
   its arities and context specification are shared, the parses are faithful
   and the demonstrations cover every legal production. -/
namespace Grammar

variable {Tree Rule : Type}

def accepts (usesRule : Tree → Rule → Prop) (allowed : Rule → Prop)
    (t : Tree) : Prop := ∀ r, usesRule t r → allowed r

def observed (usesRule : Tree → Rule → Prop) (history : Tree → Prop)
    (r : Rule) : Prop := ∃ t, history t ∧ usesRule t r

theorem local_recovery (usesRule : Tree → Rule → Prop) (allowed : Rule → Prop)
    (history : Tree → Prop)
    (sound : ∀ t, history t → accepts usesRule allowed t)
    (covered : ∀ r, allowed r → observed usesRule history r) (t : Tree) :
    accepts usesRule (observed usesRule history) t ↔ accepts usesRule allowed t := by
  constructor
  · intro ok r used
    obtain ⟨a,seen,ur⟩ := ok r used
    exact sound a seen r ur
  · intro ok r used
    exact covered r (ok r used)

inductive Expr where
  | port (v : Nat)
  | call (i : Nat) (a b : Expr)

open Expr

def count : Expr → Nat
  | port _ => 0
  | call _ l r => count l + count r + 1

def fork : Expr → Bool
  | call _ (call _ _ _) (call _ _ _) => true
  | _ => false

theorem short_has_no_fork (e : Expr) (h : count e ≤ 2) : fork e = false := by
  cases e with
  | port _ => rfl
  | call i l r =>
    cases l <;> cases r <;> first | rfl | (simp only [count] at h; omega)

def withoutFork (G : Expr → Bool) (e : Expr) := G e && !(fork e)

theorem same_history (G : Expr → Bool) (e : Expr) (h : count e ≤ 2) :
    withoutFork G e = G e := by
  simp [withoutFork, short_has_no_fork e h]

def witness := call 0 (call 1 (port 0) (port 1)) (call 2 (port 2) (port 1))

theorem hidden_difference (G : Expr → Bool) (h : G witness = true) :
    withoutFork G witness ≠ G witness := by
  rw [h]
  simp [withoutFork, witness, fork]

-- Even an ideal decoder receiving every short membership observation
-- cannot succeed on both possible languages. This includes a fixed prior.
def view (G : Expr → Bool) := fun e : { t : Expr // count t ≤ 2 } => G e.val

theorem cannot_identify (G : Expr → Bool) (h : G witness = true)
    (predict : ({ t : Expr // count t ≤ 2 } → Bool) → Expr → Bool) :
    ¬ (predict (view G) witness = G witness ∧
       predict (view (withoutFork G)) witness = withoutFork G witness) := by
  have eq : view (withoutFork G) = view G := by
    funext e
    exact same_history G e.val e.property
  intro ok
  rw [eq] at ok
  exact hidden_difference G h (ok.2.symm.trans ok.1)

end Grammar
