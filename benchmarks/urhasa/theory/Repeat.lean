import NoisePlan

/-! Mechanism check suggested by the Boolean pilot. Two unknown bits,
one global corruption left. Full identification is a stronger objective
than maximising translation coverage in general. -/
namespace UrHASA.Uncertain.Repeat

abbrev Bits := Bool × Bool

def lab : Lab Bits Bool Bool where
  experiments := [false, true]
  answers := fun _ => [false, true]
  price := fun _ => 1
  truth := fun w q => if q then w.2 else w.1
  positive := by decide
  honest := by
    intro w q
    cases q <;> simp <;> cases w.1 <;> cases w.2 <;> simp

def both : Workload Bits Unit Bits where
  tasks := [()]
  terms := fun _ => [(false,false), (false,true), (true,false), (true,true)]
  loss := fun w _ t => if w = t then 0 else 1
  cap := fun _ => 0

def start : State Bits := (both.terms ()).map fun w => (w,1)

-- Evaluate a fixed list against every feasible transcript.
def fixed : List Bool → State Bits → Nat
  | [], v => count both v
  | q::qs, v => low 1 (possible lab v q) fun y => fixed qs (update lab v q y)

def batches : Nat → List (List Bool)
  | 0 => [[]]
  | n+1 => [] :: ((batches n).map (false :: ·) ++ (batches n).map (true :: ·))

theorem batches_iff (n : Nat) (qs : List Bool) :
    qs ∈ batches n ↔ qs.length ≤ n := by
  induction n generalizing qs with
  | zero => simp [batches]
  | succ n ih =>
    cases qs with
    | nil => simp [batches]
    | cons q qs => cases q <;> simp [batches, ih]

set_option maxRecDepth 4096
set_option maxHeartbeats 2500000

theorem adaptive_five : Guarantees lab both 1 5 start := by
  apply sound (d := 5)
  decide

theorem four_insufficient : ¬ Guarantees lab both 1 4 start := by
  rw [optimal_iff (by decide)]
  decide

theorem fixed_five_fails (qs : List Bool) (h : qs.length ≤ 5) : fixed qs start = 0 := by
  have z : (batches 5).all (fun s => fixed s start == 0) = true := by decide
  exact of_decide_eq_true (by
    have he := List.all_eq_true.mp z qs ((batches_iff 5 qs).mpr h)
    simpa using he)

theorem fixed_six : fixed [false,false,false,true,true,true] start = 1 := by decide

end UrHASA.Uncertain.Repeat
