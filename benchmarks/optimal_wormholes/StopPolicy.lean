import StopProof

namespace Wormhole.Nested.Stop

/-- Terminal losses include all work spent to reach a checkpoint.
A trace reveals one bit only after the next tranche is purchased. -/
structure Trace where
  now : Nat
  later : List (Bool × Nat)

inductive Policy where
  | stop
  | go (miss hit : Policy)
  deriving Repr

def advance (flag : Bool) (xs : List Trace) : List Trace :=
  xs.filterMap fun t =>
    match t.later with
    | [] => if flag then none else some t
    | (b,v)::vs => if b == flag then some ⟨v,vs⟩ else none

def halt (xs : List Trace) := (xs.map Trace.now).sum

/-- Equal weight per historical job. Unnormalised sum avoids rounding.
The policy only gets the observed hit/miss history, never a job identity. -/
def loss : Nat → List Trace → Policy → Nat
  | 0, xs, _ => halt xs
  | _+1, xs, .stop => halt xs
  | n+1, xs, .go a b => loss n (advance false xs) a + loss n (advance true xs) b

def train : Nat → List Trace → Nat × Policy
  | 0, xs => (halt xs,.stop)
  | n+1, xs =>
    if xs.isEmpty then (0,.stop) else
    let a := train n (advance false xs)
    let b := train n (advance true xs)
    if a.1 + b.1 < halt xs then (a.1 + b.1,.go a.2 b.2) else (halt xs,.stop)

theorem empty_loss (n : Nat) (p : Policy) : loss n [] p = 0 := by
  induction n generalizing p with
  | zero => rfl
  | succ n ih => cases p <;> simp [loss,advance,ih,halt]

theorem bellman (n : Nat) (xs : List Trace) :
    loss n xs (train n xs).2 = (train n xs).1 ∧
    ∀ plan, (train n xs).1 ≤ loss n xs plan := by
  induction n generalizing xs with
  | zero => exact ⟨rfl,fun _ => Nat.le_refl _⟩
  | succ n ih =>
    obtain ⟨a,ha⟩ := ih (advance false xs)
    obtain ⟨b,hb⟩ := ih (advance true xs)
    rw [train]
    split
    next h =>
      simp at h
      subst xs
      simp [empty_loss]
    dsimp only
    split
    next better =>
      constructor
      · simp only [loss,a,b]
      · intro plan
        cases plan with
        | stop => exact Nat.le_of_lt better
        | go l r => exact Nat.add_le_add (ha l) (hb r)
    next worse =>
      constructor
      · rfl
      · intro plan
        cases plan with
        | stop => exact Nat.le_refl _
        | go l r => exact Nat.le_trans (Nat.le_of_not_gt worse) (Nat.add_le_add (ha l) (hb r))

/-- Continue exactly when some non-anticipating continuation strictly
improves empirical total cost. This allows an unprofitable first tranche. -/
theorem continue_iff (n : Nat) (xs : List Trace) :
    (train (n+1) xs).2 ≠ .stop ↔ ∃ plan, loss (n+1) xs plan < halt xs := by
  constructor
  · intro h
    refine ⟨(train (n+1) xs).2,?_⟩
    rw [(bellman _ _).1]
    rw [train] at h ⊢
    split at h
    next z => contradiction
    next nz =>
      rw [if_neg nz]
      dsimp only at h ⊢
      split at h
      next yes => rw [if_pos yes]; exact yes
      next no => contradiction
  · rintro ⟨plan,h⟩ eq
    obtain ⟨v,le⟩ := bellman (n+1) xs
    rw [eq,loss] at v
    exact Nat.not_lt_of_ge (Nat.le_trans (Nat.le_of_eq v) (le plan)) h

/-- No policy seeing only the common present can make both decisions
correctly. The next probe costs five and either saves forty or saves zero. -/
theorem ambiguous :
    ¬ ∃ plan, loss 1 [⟨100,[(true,65)]⟩] plan ≤ 65 ∧
              loss 1 [⟨100,[(false,105)]⟩] plan ≤ 100 := by
  rintro ⟨p,h⟩
  cases p <;> simp [loss,advance,halt] at h

/-- Tranches of 1,1,2,4,... probes. Only the observed improvement of the
incumbent before sunk work is revealed. -/
def tranche (i : Nat) := if i = 0 then 1 else 2^(i-1)

def hit (d : Problem) (p : Price) (r t : Run) := decide (val d p t.best < val d p r.best)

def play (d : Problem) (p : Price) : Policy → Nat → Run → Run
  | .stop, _, r => r
  | .go a b, i, r =>
    if r.todo.isEmpty || !decide (fund d r) then r else
    let t := search d p (tranche i) r
    if hit d p r t then play d p b (i+1) t else play d p a (i+1) t

theorem play_safe {d p r} (h : Safe d p r) (plan : Policy) (i : Nat) :
    Safe d p (play d p plan i r) := by
  induction plan generalizing i r with
  | stop => exact h
  | go a b ia ib =>
    rw [play]
    split
    · exact h
    · dsimp only
      split
      · exact ib (search_safe h _) _
      · exact ia (search_safe h _) _

end Wormhole.Nested.Stop
