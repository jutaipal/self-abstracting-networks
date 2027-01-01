import StopPolicy

namespace Wormhole.Nested.Stop

def record (d : Problem) (p : Price) : Nat → Nat → Run → Trace
  | 0,_,r => ⟨total d p r,[]⟩
  | n+1,i,r =>
    let t := search d p (tranche i) r
    let z := record d p n (i+1) t
    ⟨total d p r,(hit d p r t,z.now)::z.later⟩

def replay : Nat → Trace → Policy → Nat
  | 0, t, _ => t.now
  | _+1, t, .stop => t.now
  | n+1, t, .go a b =>
    match t.later with
    | [] => replay n t a
    | (flag,v)::vs => replay n ⟨v,vs⟩ (if flag then b else a)

theorem additive (n : Nat) (xs : List Trace) (plan : Policy) :
    loss n xs plan = (xs.map (fun x => replay n x plan)).sum := by
  induction n generalizing xs plan with
  | zero => rfl
  | succ n ih =>
    cases plan with
    | stop => rfl
    | go a b =>
      rw [loss,ih,ih]
      induction xs with
      | nil => rfl
      | cons t ts ht =>
        rcases t with ⟨v,_|⟨⟨_|_,w⟩,ws⟩⟩ <;>
          simp [advance,replay] at ht ⊢ <;> omega

def clip : Nat → Policy → Policy
  | 0, _ => .stop
  | _+1, .stop => .stop
  | n+1, .go a b => .go (clip n a) (clip n b)

theorem stalled {d p r} (h : (r : Run).todo.isEmpty || !decide (fund d r))
    (plan : Policy) (n i : Nat) :
    play d p plan i r = r ∧ search d p n r = r := by
  constructor
  · cases plan <;> simp only [play,if_pos h]
  · cases n <;> simp only [search,if_pos h]

theorem actual (d : Problem) (p : Price) (n i : Nat) (r : Run) (plan : Policy) :
    replay n (record d p n i r) plan = total d p (play d p (clip n plan) i r) := by
  induction n generalizing i r plan with
  | zero => rfl
  | succ n ih =>
    cases plan with
    | stop => rfl
    | go a b =>
      let t := search d p (tranche i) r
      change replay n (record d p n (i+1) t) (if hit d p r t then b else a) = _
      rw [ih,clip,play]
      by_cases done : (r.todo.isEmpty || !decide (fund d r)) = true
      · rw [if_pos done]
        have same : t = r := (stalled (p:=p) done a (tranche i) i).2
        rw [same,(stalled (p:=p) done _ 0 (i+1)).1]
      · rw [if_neg done]
        dsimp only
        unfold t
        split <;> rfl

theorem trained_clip (n : Nat) (xs : List Trace) :
    clip n (train n xs).2 = (train n xs).2 := by
  induction n generalizing xs with
  | zero => rfl
  | succ n ih =>
    rw [train]
    split
    · rfl
    · dsimp only
      split
      · simp only [clip,ih]
      · rfl

/-- The Bellman objective is exactly the sum of realised costs of live
executions of the compiled policy, for arbitrary jobs sharing a price. -/
theorem realised (p : Price) (n : Nat) (jobs : List Problem) (plan : Policy) :
    loss n (jobs.map (fun d => record d p n 0 (init d))) plan =
      (jobs.map fun d => total d p (play d p (clip n plan) 0 (init d))).sum := by
  simp only [additive,List.map_map,Function.comp_def,actual]

end Wormhole.Nested.Stop
