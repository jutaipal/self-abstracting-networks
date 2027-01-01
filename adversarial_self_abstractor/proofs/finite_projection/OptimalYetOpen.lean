/-
An exact conditional two-part code for two Boolean inputs. The design
and order of the input pairs are given to sender and receiver.
A and B read the first and second coordinate respectively.
The allowed combinations are OR and XOR. The list of models is fixed.
-/
namespace OptimalYetOpen

abbrev Input := Bool × Bool
inductive Model where
  | A | B | either | exclusive | raw
  deriving DecidableEq

open Model

def header (surcharge : Bool) : Model → List Bool
  | A => [false,false]
  | B => [false,true]
  | either => [true,false,false]
  | exclusive => if surcharge then [true,false,true,false] else [true,false,true]
  | raw => [true,true]

/-- Verify the header by comparing with the initial segment of the other word. -/
def different (flag : Bool) (a b : Model) : Bool :=
  (a == b) || (header flag a != (header flag b).take (header flag a).length)

theorem prefix_headers (flag : Bool) (a b : Model) : different flag a b = true := by
  cases flag <;> cases a <;> cases b <;> decide

/-- The raw data baseline has no prediction. -/
def predict (m : Model) (x : Input) : Option Bool :=
  match m with
  | A => some x.1
  | B => some x.2
  | either => some (x.1 || x.2)
  | exclusive => some (xor x.1 x.2)
  | raw => none

abbrev Batch := List (Input × Bool)

/-- Bit 0 means exact fit. Bit 1 precedes all labels in case of any
    error. The raw baseline always sends the labels without a flag. -/
def payload (m : Model) (d : Batch) : List Bool :=
  if m == raw then d.map Prod.snd
  else if d.all (fun r => predict m r.1 == some r.2) then [false]
  else true :: d.map Prod.snd

def cost (flag : Bool) (d : Batch) (m : Model) :=
  (header flag m).length + (payload m d).length

def least (flag : Bool) (d : Batch) (m : Model) :=
  ∀ t, cost flag d m ≤ cost flag d t

def best (flag : Bool) (d : Batch) (m : Model) :=
  ∀ t, t ≠ m → cost flag d m < cost flag d t

def seen : Batch :=
  [((false,false),false), ((true,false),true), ((false,true),true)]

def both : Input := (true,true)

theorem prices :
    cost false seen A = 6 ∧ cost false seen B = 6 ∧
    cost false seen either = 4 ∧ cost false seen exclusive = 4 ∧
    cost false seen raw = 5 ∧ cost true seen exclusive = 5 := by decide

theorem shortest_disagree :
    least false seen either ∧ least false seen exclusive ∧
    predict either both ≠ predict exclusive both := by
  refine ⟨?_, ?_, by decide⟩ <;> intro t <;> cases t <;> decide

theorem shortest_uses_both (m : Model) (h : least false seen m) :
    m = either ∨ m = exclusive := by
  have bound := h either
  cases m with
  | either => exact Or.inl rfl
  | exclusive => exact Or.inr rfl
  | A | B | raw =>
    exfalso
    revert bound
    decide

theorem unique_can_fail :
    best true seen either ∧ predict either both ≠ some false ∧
    best true ((both,false)::seen) exclusive ∧
    best true ((both,true)::seen) either := by
  refine ⟨?_, by decide, ?_, ?_⟩ <;> intro t <;> cases t <;> decide

/-- No deterministic next-outcome rule has a guarantee in both worlds.
    Both alternatives predict all the existing observations exactly. -/
theorem no_guarantee (rule : Batch → Bool) :
    (seen.all (fun r => predict either r.1 == some r.2)) = true ∧
    (seen.all (fun r => predict exclusive r.1 == some r.2)) = true ∧
    (predict either both ≠ some (rule seen) ∨
     predict exclusive both ≠ some (rule seen)) := by
  refine ⟨by decide, by decide, ?_⟩
  cases rule seen <;> decide

#print axioms prefix_headers
#print axioms prices
#print axioms shortest_disagree
#print axioms shortest_uses_both
#print axioms unique_can_fail
#print axioms no_guarantee
end OptimalYetOpen
