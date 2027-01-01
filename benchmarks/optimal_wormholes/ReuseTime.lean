import ReuseDeploy

open Wormhole.Nested Wormhole.Nested.Stop Wormhole.Nested.Single Wormhole.Nested.Entry
open Wormhole.Nested.Deep Wormhole.Nested.Reuse

-- Same fused local fit without forming any cross-row intersections.
def streamlined (d : Problem) (p : Price) : Meter :=
  if usePass d p then
    let rows := d.data.map (one d p)
    let s : Summary := ⟨[],rows.flatMap Summary.flags,(rows.map Summary.tailCost).sum,
                        (rows.map Summary.literalCount).sum⟩
    resident d p s
  else Entry.choose d p

def bench (tag : String) (xs : List Problem) (reps : Nat) : IO Unit := do
  for i in List.range 12 do
    for j in List.range 5 do
      let mode := (i+j)%5
      let t ← IO.monoNanosNow
      let mut check := 0
      for _ in List.range reps do
        for d in xs do
          if mode == 4 then
            check := check + outputCost d half
          else
            let m := match mode with
              | 0 => Entry.choose d half
              | 1 => runDeep d half
              | 2 => Reuse.solve d half
              | _ => streamlined d half
            check := check + total d half m.r
      let elapsed := (← IO.monoNanosNow) - t
      IO.println s!"{tag}\t{i}\t{mode}\t{reps*xs.length}\t{elapsed}\t{check}"

def main (args : List String) : IO Unit := do
  IO.println "set\tround\tmode\tjobs\tns\tchecksum"
  if let [path] := args then
    let mut blocks := []
    for line in (← IO.FS.lines path) do
      let name::err::rows := line.splitOn "\t" | throw (IO.userError "record")
      if name.endsWith "_sc" then
        let some data := rows.mapM (fun row => (row.splitOn ",").mapM String.toNat?)
          | throw (IO.userError "integer")
        let some e := err.toNat? | throw (IO.userError "error")
        let w := (data.headD []).length
        blocks := ({data:=data,width:=w,e:=e,budget:=2048,rent:=0,capacity:=8*w} : Problem)::blocks
    bench "wave" blocks 1
  else
    bench "original" ([0,1].flatMap fun e => (List.range 81).map fun i => job i e 2048) 5
    bench "additional" ([0,1,2].flatMap fun e => (List.range 64).map fun i => additional i e) 5
