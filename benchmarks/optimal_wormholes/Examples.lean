import Deployment
import Counterfactual

namespace Wormhole.Examples
open Synthesis

/-- No alternative curve is supplied. The first row does not follow the
other three. Each of the other rows has a different residual. -/
def data : List Row := [[80,1,90,2], [10,13,10,15], [40,41,42,43], [60,63,60,63]]

def demo (budget tolerance storage : Nat) : Job :=
  { data := data, width := 4, budget := budget, e := tolerance,
    readCost := 4, install := 5, rent := storage, pointer := 2 }

def vector (d : Job) (z : Schedule) :=
  (List.range d.width).map (body d z)

def summary (d : Job) : String :=
  match run d with
  | .direct => s!"literal only | work={directWork d} bits={directBits d}"
  | .unknown => "no affordable direct execution or full search"
  | .impossible => "searched, no feasible plan"
  | .chosen z =>
    let f := body d z
    let ts := times z.use
    let curve := if ts.isEmpty then [] else vector d z
    s!"use={ts} keep={z.keep} body={curve} live=[{first ts},{stop ts})" ++
    s!" work={planning d}+{deployment d z f} bits={code d z f}"

def exhibit : List (String × Job) :=
  [("zero", demo 0 1 6),
   ("searched-no-plan", {demo 36 1 6 with rawCost := 20}),
   ("fallback", demo 8 1 6),
   ("budget40", demo 40 1 6),
   ("budget48", demo 48 1 6),
   ("budget52", demo 52 1 6),
   ("budget57", demo 57 1 6),
   ("rent16", demo 57 1 16),
   ("rent30", demo 57 1 30),
   ("exact", demo 57 0 6),
   ("permuted", {demo 57 1 6 with data := data.reverse}),
   ("empty", {demo 2 0 6 with data := [], readCost := 0}),
   ("no-fit", {demo 57 0 6 with data := [[80,1,90,2], [100,0,0,2]]})]

#eval do
  for (label,d) in exhibit do
    IO.println (label ++ " | " ++ summary d)

def winner : Schedule := ⟨[false,true,true,true],true⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 4000000 in
theorem demo_keep : run (demo 57 1 6) = .chosen winner := by decide

set_option maxRecDepth 8192 in
set_option maxHeartbeats 4000000 in
theorem demo_inline : run (demo 52 1 6) = .chosen {winner with keep := false} := by decide

set_option maxRecDepth 8192 in
set_option maxHeartbeats 4000000 in
theorem rent_tie : run (demo 57 1 16) = .chosen {winner with keep := false} := by decide

theorem new_body : vector (demo 57 1 6) winner = [0,2,1,4] := by decide

/-- The first-use time is 1. The pattern is new even up to translation. -/
theorem not_copied :
    vector (demo 57 1 6) winner ∉
      (data.map fun r => r.map fun v => v - base r) := by decide

theorem concrete_global :
    ∀ z f, allowed (demo 57 1 6) z f → 84 ≤ code (demo 57 1 6) z f := by
  have eq : code (demo 57 1 6) winner (body (demo 57 1 6) winner) = 84 := by decide
  rw [← eq]
  exact (run_chosen demo_keep).2.1

/- Force deployment without the dictionary, then allow every other
decision, including the template itself, to change. -/
set_option maxRecDepth 8192 in
set_option maxHeartbeats 4000000 in
theorem no_storage_floor :
    ∀ z f, allowed (demo 57 1 6) z f → z.keep = false →
    94 ≤ code (demo 57 1 6) z f := by
  apply (floor_iff (demo 57 1 6) Schedule.keep 94).mp
  have eq : without (demo 57 1 6) Schedule.keep =
      some {winner with keep := false} := by decide
  rw [eq]
  intro q h
  have heq := Option.some.inj h
  subst q
  decide

def ablations (d : Job) :=
  let cost := fun t => code d t (body d t)
  let excludeAt := fun i => (without d (fun z => z.use.getD i false)).map cost
  ((without d Schedule.keep).map cost, (List.range d.data.length).map excludeAt)

#eval ablations (demo 57 1 6)

/-- A separate graph to distinguish peak cost and final size. -/
inductive Mode where
  | raw | scratch | stored | inlined | staging | small
  deriving Repr, DecidableEq

open Mode

def g : System Mode String where
  next
    | raw => [⟨"derive",scratch,0⟩, ⟨"direct-setup",staging,2⟩]
    | scratch => [⟨"reuse",stored,0⟩, ⟨"undo",raw,0⟩]
    | stored => [⟨"compile",inlined,0⟩]
    | staging => [⟨"specialise",small,0⟩]
    | _ => []
  bits
    | raw => 100
    | scratch => 100
    | stored => 75
    | inlined => 68
    | staging => 125
    | small => 60
  error
    | raw => 3
    | _ => 0
  terminal
    | scratch | staging => false
    | _ => true

def route (mode : Bool) (budget cap : Nat) :=
  let rank := if mode then barrier g raw else mdl g raw
  let l : Limits := ⟨budget,0,0,cap⟩
  (solve g raw l rank).map fun p => (p.map Edge.action, mdl g raw p, barrier g raw p)

#eval [route false 1 125, route false 2 125, route false 3 125,
       route false 4 125, route true 4 125, route false 4 100]

theorem peak_and_final_differ :
    route false 4 125 = some (["direct-setup","specialise"],60,25) ∧
    route true 4 125 = some (["derive","reuse"],75,0) := by decide

/-- Even with a shared observed prefix, a later reuse can change the decision.
Inline costs 5 per use. Sharing costs 6 for a definition and 1 per use. -/
def futurePrice (uses : Nat) (keep : Bool) := if keep then 6 + uses else 5*uses

theorem no_future_oracle :
    ¬∃ rule : Unit → Bool, ∀ n : Nat, ∀ k : Bool,
      futurePrice n (rule ()) ≤ futurePrice n k := by
  apply indistinguishable (fun _ => ()) (fun n c => ∀ k, futurePrice n c ≤ futurePrice n k)
    1 2 rfl
  intro c hc hc'
  cases c with
  | false => have h := hc' true; simp [futurePrice] at h
  | true => have h := hc false; simp [futurePrice] at h

end Wormhole.Examples
