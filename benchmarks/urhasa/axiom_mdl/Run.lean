import UrHASAAxiomSelection
open UrHASAAxiomSelection UrHASAAxiomSelection.Tables

def bitstring (u : Model) := String.mk ((encode u).map (fun b => if b then '1' else '0'))

def report (name : String) (d : Data) (limit : Nat) : IO Unit := do
  match learn d limit with
  | none => IO.println s!"{name} {limit} none"
  | some u =>
    let bill := price d u
    IO.println s!"{name} {limit} {bitstring u} {bill.covered} {bill.bits} {charge (budget d limit) bill}"

def main : IO Unit := do
  for b in [417,418,427,435,436,444,445,447,448,454,672] do
    report "diamond" diamond b
  for b in [651,659,660,669,672] do
    report "chain" chain b
