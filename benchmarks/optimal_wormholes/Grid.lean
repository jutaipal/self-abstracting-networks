import Deployment

/-! Exhaustive three by two ternary inputs and three price regimes. -/
open Wormhole.Synthesis

def matrix (id : Nat) : List Row :=
  (List.range 3).map fun i =>
    (List.range 2).map fun j => id / (3^(2*i+j)) % 3

def job (id e regime : Nat) : Job :=
  { data := matrix id, width := 2, budget := if regime = 0 then 23 else 32,
    e := e, rent := if regime = 2 then 12 else 0, install := 2, pointer := 1 }

def entry (id e regime : Nat) : String :=
  let d := job id e regime
  match run d with
  | .chosen z =>
    let f := body d z
    let m := z.use.foldl (fun n b => 2*n + b.toNat) 0
    let bits := code d z f
    let ticks := planning d + deployment d z f
    s!"{id},{e},{regime},{m},{z.keep.toNat},{f 0},{f 1},{bits},{ticks}"
  | _ => "NO PLAN"

def main : IO Unit := do
  IO.println "matrix,e,regime,mask,retain,f0,f1,bits,work"
  for id in List.range 729 do
    for e in [0,1] do
      for regime in [0,1,2] do IO.println (entry id e regime)
