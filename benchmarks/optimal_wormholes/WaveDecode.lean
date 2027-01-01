import ReuseDeploy

open Wormhole.Nested Wormhole.Nested.Stop Wormhole.Nested.Single
open Wormhole.Nested.Deep Wormhole.Nested.Reuse

/-- Held-out truth is unavailable here. Export decoded data for a separate
comparison after deciding on the whole chunk. Test both error allocations. -/
def main (args : List String) : IO Unit := do
  let [path] := args | throw (IO.userError "expected wave input")
  for line in (← IO.FS.lines path) do
    let name::"1"::rows := line.splitOn "\t" | throw (IO.userError "wave fields")
    if name.endsWith "_sc" then
      let some data := rows.mapM (fun row => (row.splitOn ",").mapM String.toNat?)
        | throw (IO.userError "integer")
      if data.length != 3 || data.any (fun row => row.length != 256 || row.any (· > 255)) then
        throw (IO.userError "block shape or range")
      for e in [1,0] do
        let d : Problem := {data:=data,width:=256,e:=e,budget:=2048,rent:=0,capacity:=2048}
        let (s,k) := outputOnly d Entry.half
        let z := payload d.width (fit d s) s
        let some vs := readProgram z.1 z.2 | throw (IO.userError "dangling reference")
        if vs.length != data.length || !(passes d k s) then throw (IO.userError "deployment")
        let ys := (vs.zip data).map fun (v,r) =>
          String.intercalate "," ((List.range d.width).map fun j => toString (output v r j))
        IO.println (String.intercalate "\t"
          ([name,toString e,toString (val d Entry.half s + k),toString k] ++ ys))
