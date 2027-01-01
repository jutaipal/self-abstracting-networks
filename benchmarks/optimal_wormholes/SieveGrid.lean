import SieveOption
open Wormhole.Sieve

/-- A fixed price quote in work units, separate from benchmark clocks. -/
def replay (path : String) : IO Unit := do
  let mut rows := 0
  let mut cases := 0
  let mut pruned := 0
  let mut buys := 0
  let mut screen := 0
  let mut primary := 0
  let mut strict := 0
  let mut skipped := 0
  for line in (← IO.FS.lines path).toList.drop 1 do
    let fields := line.splitOn "\t"
    let [_,_,shift,code,split,_,old,new,_,_,_,count] := fields
      | throw (IO.userError "field count")
    let some b := old.toNat? | throw (IO.userError "old code")
    let some a := new.toNat? | throw (IO.userError "new code")
    let some n := count.toNat? | throw (IO.userError "observations")
    let expr := match code with
      | "mask" => 6
      | "macro" => 25
      | "expr" => 197
      | "weights" => 97
      | _ => 0
    if expr == 0 || a < expr + 4 + n then throw (IO.userError "lower bound")
    rows := rows+1
    if split == "test" && shift == "0" && code == "macro" then
      primary := primary+1
      if a < b then strict := strict+1
    -- One unit per ms, integer bit tariffs per 100 ms. These are scenarios.
    for rate in [0,1,10,100,1000] do
      for fee in [50,100,150,200] do
        for budget in [75,200] do
          let floor := 100*(expr+4+n)
          let stop := decide (budget < fee ∨ 100*b ≤ floor+rate*fee)
          let answer := takeFull (100*b) (100*a) rate fee budget 0 0
          if stop && answer then throw (IO.userError "false prune")
          cases := cases+1
          if answer then buys := buys+1
          if stop then pruned := pruned+1
          if split == "screen" && shift == "0" && code == "macro" then
            screen := screen+1
            if stop then skipped := skipped+1
          IO.println s!"{rows}\t{rate}\t{fee}\t{budget}\t{stop}\t{answer}"
  IO.eprintln s!"rows {rows} cases {cases} pruned {pruned} buys {buys}"
  IO.eprintln s!"macro screen (unshifted) {screen} pruned {skipped}"
  IO.eprintln s!"macro test (unshifted) {primary} strict pre-charge improvements {strict}"

/-- Validate the horizon criterion independently of the instrument rows. -/
def boundaries : IO Unit := do
  let mut count := 0
  let mut hits := 0
  for fee in [0,1,8,43] do
    for price in [0,1,3] do
      for use in [0,1,2] do
        for base in [0,5,11,23] do
          for limit in [0,1] do
            for n in List.range 32 do
              let q : Quote := ⟨1,fee,2,use,price,4,base,5,1,limit,32⟩
              let exactDecision := decide (q.error ≤ q.limit ∧ work q n ≤ q.remaining ∧
                bill q n < n*q.cheap)
              let test := decide (q.error ≤ q.limit ∧ work q n ≤ q.remaining ∧
                0 < margin q ∧ fixed q / margin q < n)
              if test != exactDecision then throw (IO.userError "boundary")
              count := count+1
              if test then hits := hits+1
  IO.eprintln s!"horizon checks {count} profitable {hits}"

def main (args : List String) : IO Unit := do
  let [path] := args | throw (IO.userError "supply peeling.tsv")
  IO.println "row\tbitsPer100ms\tquoteMs\tbudgetMs\tstop\ttake"
  replay path
  boundaries
